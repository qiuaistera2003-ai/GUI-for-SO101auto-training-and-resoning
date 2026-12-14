"""推理中心接口：/inference/*。

推理本身在控制进程里以「策略推理」模式运行（见 mode.py），所以开始 / 暂停 / 急停都走 M1 的状态机；
这里只管：每个档案的推理设置、模型扫描、本机推理服务、SSH 隧道和云端服务、测延迟、等价命令。
这些接口都不碰 torch：模型只在控制进程（或推理服务进程）里加载。
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..control import profiles as _profiles
from ..control.manager import SessionError, session_manager
from ..control.state import Lifecycle
from . import checkpoints as _ckpts, servers
from .commands import describe
from .settings import (
    PRESETS,
    InferenceSettings,
    SSHSettings,
    apply_preset,
    checkpoints_dir,
    load_settings,
    save_settings,
)

router = APIRouter()


# ------------------------------------------------------------------ 工具
def _profile(name: str) -> _profiles.Profile:
    try:
        return _profiles.load_profile(name)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(404, str(e)) from e


def _settings(profile: str) -> tuple[_profiles.Profile, InferenceSettings]:
    prof = _profile(profile)
    return prof, load_settings(prof.name, prof.backend, prof.extensions)


def _active_profile() -> _profiles.Profile:
    prof = session_manager.profile
    if session_manager.lifecycle != Lifecycle.RUNNING or prof is None:
        raise HTTPException(409, "还没有连接：先点「连接」")
    return prof


def _session_err(e: SessionError) -> None:
    raise HTTPException(status_code=e.status_code, detail=str(e))


def _demo_cameras(s: InferenceSettings) -> dict[str, tuple[int, int]]:
    return {c.name: (c.height, c.width) for c in s.cameras}


def _ensure_demo(s: InferenceSettings) -> dict | None:
    """默认的演示检查点不存在就当场生成（几 KB，一秒内）。"""
    default = checkpoints_dir() / "lelab-demo"
    if Path(s.checkpoint).expanduser() != default or (default / "config.json").exists():
        return None
    from .demo.checkpoint import make_demo_checkpoint

    make_demo_checkpoint(default, cameras=_demo_cameras(s))
    return _ckpts.inspect(default)


def _wait_ready(proc: servers.ManagedProcess, timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    st = proc.status()
    while time.monotonic() < deadline and st["state"] == "starting":
        time.sleep(0.25)
        st = proc.status()
    return st


# ------------------------------------------------------------------ 设置
class PresetBody(BaseModel):
    preset: str


@router.get("/inference/settings/{profile}")
def get_settings(profile: str) -> dict:
    prof, s = _settings(profile)
    return {
        "profile": prof.name,
        "backend": prof.backend,
        "fps": prof.fps,
        "settings": s.model_dump(mode="json"),
        "presets": PRESETS,
    }


@router.put("/inference/settings/{profile}")
def put_settings(profile: str, body: dict) -> dict:
    prof = _profile(profile)
    try:
        s = InferenceSettings.model_validate(body)
    except Exception as e:
        raise HTTPException(422, f"推理设置格式不对：{e}") from e
    return {"settings": save_settings(prof.name, s).model_dump(mode="json")}


@router.post("/inference/settings/{profile}/preset")
def put_preset(profile: str, body: PresetBody) -> dict:
    prof, s = _settings(profile)
    try:
        s = apply_preset(s, body.preset)
    except ValueError as e:
        raise HTTPException(400, f"没有这个预设：{body.preset}") from e
    return {"settings": save_settings(prof.name, s).model_dump(mode="json")}


# ------------------------------------------------------------------ 模型
class PathBody(BaseModel):
    path: str


class DemoBody(BaseModel):
    profile: str
    latency_ms: float = Field(150, ge=0, le=5000)


@router.get("/inference/checkpoints")
def list_checkpoints(root: str = "") -> dict:
    roots = None
    if root.strip():
        roots = [Path(root).expanduser(), *_ckpts.default_roots()]
    return {"checkpoints": _ckpts.scan(roots), "roots": [str(r) for r in (roots or _ckpts.default_roots())]}


@router.post("/inference/checkpoints/inspect")
def inspect_checkpoint(body: PathBody) -> dict:
    return _ckpts.inspect(body.path)


@router.post("/inference/demo-checkpoint")
def make_demo(body: DemoBody) -> dict:
    """生成（或重建）演示检查点：没有 GPU、没有训练好的模型时，用它把整条推理链路跑通。"""
    _, s = _settings(body.profile)
    from .demo.checkpoint import make_demo_checkpoint

    out = checkpoints_dir() / "lelab-demo"
    make_demo_checkpoint(out, cameras=_demo_cameras(s), latency_ms=body.latency_ms)
    return _ckpts.inspect(out)


# ------------------------------------------------------------------ 开始 / 停止
class StartBody(BaseModel):
    profile: str | None = None
    settings: dict | None = None  # 不给就用保存的设置


class TaskBody(BaseModel):
    task: str


def prepare_start(prof: _profiles.Profile, settings: dict | None) -> tuple[InferenceSettings, list[str]]:
    """「开始推理」前的准备（M4 的接管会话也用）：保存 / 读取设置、生成演示检查点、拉起本机服务、查隧道。"""
    if settings is not None:
        try:
            s = InferenceSettings.model_validate(settings)
        except Exception as e:
            raise HTTPException(422, f"推理设置格式不对：{e}") from e
        save_settings(prof.name, s)
    else:
        s = load_settings(prof.name, prof.backend, prof.extensions)

    notes: list[str] = []
    if s.location in ("local", "local_server"):
        if not s.checkpoint.strip():
            raise HTTPException(400, "还没选模型")
        if _ensure_demo(s):
            notes.append("已生成演示检查点")
    if s.location == "local_server":
        st = servers.local_server.status()
        want = s.precision_plan().dtype
        if st["state"] in ("starting", "ready") and servers.local_server.dtype != want:
            # 服务是按别的精度启动的：精度只在加载模型时起作用，重启才生效
            servers.local_server.stop()
            st = servers.local_server.status()
            notes.append("精度改了，已重启本机推理服务")
        if st["state"] not in ("starting", "ready"):
            try:
                servers.start_local_server(s, fps=prof.fps)
            except ValueError as e:
                raise HTTPException(409, str(e)) from e
            notes.append("已自动启动本机推理服务")
        st = _wait_ready(servers.local_server, 90.0)
        if st["state"] != "ready":
            tail = " / ".join(st["logs"][-3:])
            raise HTTPException(502, f"本机推理服务没有就绪（{st['state']}）：{tail}")
    elif s.location == "cloud":
        if servers.tunnel.status()["state"] != "ready":
            raise HTTPException(409, "SSH 隧道还没连上：先在「云端」里点「连接隧道」")
    return s, notes


@router.post("/inference/start")
def start(body: StartBody) -> dict:
    prof = _active_profile()
    if body.profile and body.profile != prof.name:
        raise HTTPException(409, f"当前连接的是档案「{prof.name}」，不是「{body.profile}」")
    s, notes = prepare_start(prof, body.settings)
    try:
        r = session_manager.command(
            "set_mode", {"mode": "policy", "args": {"settings": s.model_dump(mode="json")}}
        )
    except SessionError as e:
        _session_err(e)
    return {**r, "notes": notes}


@router.post("/inference/stop")
def stop() -> dict:
    """停止推理 = 切回「保持」模式：从臂停在当前位置，模型卸载。"""
    try:
        return session_manager.command("set_mode", {"mode": "hold", "args": {}})
    except SessionError as e:
        _session_err(e)


def _mode_cmd(name: str, args: dict) -> dict:
    try:
        return session_manager._send_cmd("mode_cmd", {"mode": "policy", "name": name, "args": args})
    except SessionError as e:
        _session_err(e)


@router.post("/inference/task")
def set_task(body: TaskBody) -> dict:
    return _mode_cmd("set_task", {"task": body.task})


@router.post("/inference/reset")
def reset_chunks() -> dict:
    return _mode_cmd("reset", {})


@router.get("/inference/command/{profile}")
def command(profile: str) -> dict:
    prof, s = _settings(profile)
    f = prof.follower
    fid = os.path.splitext(f.calibration)[0] if f.calibration else ""
    return describe(s, fps=prof.fps, follower_port=f.port, follower_id=fid)


# ------------------------------------------------------------------ 服务器与隧道
class ProfileBody(BaseModel):
    profile: str


class SSHParseBody(BaseModel):
    command: str


@router.get("/inference/servers")
def servers_status() -> dict:
    return {"local_server": servers.local_server.status(), "tunnel": servers.tunnel.status()}


@router.post("/inference/local-server/start")
def local_server_start(body: ProfileBody) -> dict:
    prof, s = _settings(body.profile)
    _ensure_demo(s)
    try:
        return servers.start_local_server(s, fps=prof.fps)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


@router.post("/inference/local-server/stop")
def local_server_stop() -> dict:
    servers.local_server.stop()
    return servers.local_server.status()


@router.post("/inference/ssh/parse")
def ssh_parse(body: SSHParseBody) -> dict:
    try:
        return SSHSettings.parse_command(body.command)
    except Exception as e:
        raise HTTPException(400, f"看不懂这条登录命令：{e}") from e


@router.post("/inference/ssh/check")
def ssh_check(body: ProfileBody) -> dict:
    _, s = _settings(body.profile)
    if not s.ssh.host:
        raise HTTPException(400, "还没填云端地址")
    return servers.ssh_check(s.ssh)


@router.post("/inference/tunnel/start")
def tunnel_start(body: ProfileBody) -> dict:
    _, s = _settings(body.profile)
    if not s.ssh.host:
        raise HTTPException(400, "还没填云端地址")
    try:
        servers.start_tunnel(s)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    return _wait_ready(servers.tunnel, 20.0)


@router.post("/inference/tunnel/stop")
def tunnel_stop() -> dict:
    servers.tunnel.stop()
    return servers.tunnel.status()


@router.post("/inference/remote/start")
def remote_start(body: ProfileBody) -> dict:
    prof, s = _settings(body.profile)
    try:
        return servers.remote_start(s, fps=prof.fps)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/inference/remote/status")
def remote_status(body: ProfileBody) -> dict:
    _, s = _settings(body.profile)
    return servers.remote_status(s)


@router.post("/inference/remote/stop")
def remote_stop(body: ProfileBody) -> dict:
    _, s = _settings(body.profile)
    return servers.remote_stop(s)


@router.post("/inference/remote/upload-demo")
def remote_upload_demo(body: ProfileBody) -> dict:
    """把演示模型传到云端并把「云端检查点路径」设好：先用它验证云端链路，再换 π0.5。"""
    prof, s = _settings(body.profile)
    local = checkpoints_dir() / "lelab-demo"
    if not (local / "config.json").exists():
        from .demo.checkpoint import make_demo_checkpoint

        make_demo_checkpoint(local, cameras=_demo_cameras(s))
    r = servers.remote_upload_demo(s, str(local))
    if r.get("code") == 0:
        s.server.checkpoint = r["remote_checkpoint"]
        save_settings(prof.name, s)
        r["settings"] = s.model_dump(mode="json")
    return r


@router.post("/inference/probe")
def probe(body: ProfileBody) -> dict:
    _, s = _settings(body.profile)
    if not s.is_remote:
        return {"ok": False, "error": "本机直接推理不经过网络，不用测；延迟看下面的推理耗时"}
    return servers.probe(s)
