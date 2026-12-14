"""M4 接口：/hil/*（接管续训）。

会话（要先连接机械臂，控制进程里跑）：
- GET/PUT /hil/settings/{profile}       录制设置
- POST /hil/start {profile, hil?}       开始接管会话（= 推理设置 + 录制设置 → 控制进程切到 "hil" 模式）
- POST /hil/event {name, args}          暂停/继续(pause_resume)、开始/结束纠正(correction)、放弃(discard)、
                                        保存本条(save_episode)、结束会话(finish)、取某段轨迹(trace)
- POST /hil/stop                        退出接管（切回保持；数据集收尾）
- GET /hil/command/{profile}            等价命令（lerobot-rollout --strategy.type=dagger …）
记录与流水线（不用连机械臂）：
- GET /hil/sessions?profile=            会话列表；GET /hil/sessions/{id} 带每段关节轨迹
- GET /hil/loop/{profile}               闭环：每一轮的模型、会话、合并、微调、新模型，以及每轮统计
- POST /hil/loop/{profile}/base         设原示教集
- GET /hil/datasets                     本机数据集（标出哪些带 intervention 列）
- POST /hil/merge / GET /hil/merge      合并（后台）与进度
- POST /hil/train                       从当前模型微调（LeLab 训练任务）
- POST /hil/deploy                      部署微调出来的模型，开下一轮
- POST /hil/demo-dataset                （模拟臂）生成演示用的原示教集
- POST /hil/demo-flawed                 （模拟臂）生成"有缺陷"的演示模型并设为当前模型
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..control import profiles as _profiles
from ..control.manager import SessionError, session_manager
from ..control.state import Lifecycle
from . import pipeline, store
from .commands import dagger_argv_for, merge_argv, remove_feature_argv, shell
from .store import HilSettings

router = APIRouter()


def _profile(name: str) -> _profiles.Profile:
    try:
        return _profiles.load_profile(name)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(404, str(e)) from e


def _active_profile() -> _profiles.Profile:
    prof = session_manager.profile
    if session_manager.lifecycle != Lifecycle.RUNNING or prof is None:
        raise HTTPException(409, "还没有连接机械臂：先点「连接」")
    return prof


def _err(e: Exception, code: int = 400):
    if isinstance(e, SessionError):
        raise HTTPException(e.status_code, str(e))
    raise HTTPException(code, str(e))


# ================================================================== 设置
@router.get("/hil/settings/{profile}")
def get_settings(profile: str) -> dict:
    _profile(profile)
    return store.load_settings(profile).model_dump(mode="json")


@router.put("/hil/settings/{profile}")
def put_settings(profile: str, body: dict) -> dict:
    _profile(profile)
    try:
        s = HilSettings.model_validate(body)
    except Exception as e:
        raise HTTPException(422, f"设置格式不对：{e}") from e
    return store.save_settings(profile, s).model_dump(mode="json")


# ================================================================== 会话
class StartBody(BaseModel):
    profile: str | None = None
    hil: dict | None = None


@router.post("/hil/start")
def start(body: StartBody) -> dict:
    from ..episode_media import lerobot_cache_root
    from ..inference.api import prepare_start

    prof = _active_profile()
    if body.profile and body.profile != prof.name:
        raise HTTPException(409, f"当前连接的是档案「{prof.name}」，不是「{body.profile}」")
    if prof.leader is None:
        raise HTTPException(400, "这个档案没有主臂：接管需要主臂")
    hil = store.load_settings(prof.name)
    if body.hil is not None:
        try:
            hil = store.save_settings(prof.name, HilSettings.model_validate(body.hil))
        except Exception as e:
            raise HTTPException(422, f"录制设置格式不对：{e}") from e
    s, notes = prepare_start(prof, None)
    if not s.cameras:
        raise HTTPException(400, "推理设置里没有相机：接管数据要录画面，先在推理中心配好相机")

    checkpoint = s.server.checkpoint if s.is_remote and s.server.checkpoint else s.checkpoint
    loop = store.load_loop(prof.name)
    rnd = store.current_round(loop, checkpoint or "(远程服务上的模型)")
    store.save_loop(prof.name, loop)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{hil.dataset_prefix}_{store.slug(prof.name)}_r{rnd['index']}_{stamp}"
    repo_id = f"local/{name}"
    root = lerobot_cache_root() / repo_id
    session_id = f"{store.slug(prof.name)}-{stamp}"
    args = {
        "settings": s.model_dump(mode="json"),
        "hil": hil.model_dump(mode="json"),
        "session_id": session_id,
        "round": rnd["index"],
        "checkpoint": checkpoint,
        "dataset_repo_id": repo_id,
        "dataset_root": str(root),
    }
    try:
        r = session_manager.command("set_mode", {"mode": "hil", "args": args})
    except SessionError as e:
        _err(e)
    return {**r, "notes": notes, "session_id": session_id, "dataset": repo_id, "round": rnd["index"]}


class EventBody(BaseModel):
    name: str
    args: dict = Field(default_factory=dict)


@router.post("/hil/event")
def event(body: EventBody) -> dict:
    try:
        return session_manager._send_cmd("mode_cmd", {"mode": "hil", "name": body.name, "args": body.args})
    except SessionError as e:
        _err(e)


@router.post("/hil/stop")
def stop() -> dict:
    try:
        return session_manager.command("set_mode", {"mode": "hold", "args": {}})
    except SessionError as e:
        _err(e)


@router.get("/hil/command/{profile}")
def command(profile: str) -> dict:
    from ..inference.settings import load_settings as load_inf

    prof = _profile(profile)
    inf = load_inf(prof.name, prof.backend, prof.extensions)
    hil = store.load_settings(prof.name)
    dagger = dagger_argv_for(prof, inf, hil)
    loop = store.load_loop(prof.name)
    out = {"dagger": {"argv": dagger, "shell": shell(dagger)}}
    last = loop["rounds"][-1] if loop["rounds"] else None
    if last and last.get("merged"):
        m = last["merged"]
        hil_srcs = [r for r in m["sources"] if r != loop.get("base_dataset")]
        steps = [
            shell(remove_feature_argv(r, f"<{r} 的目录>", f"{r}_clean", f"<{r}_clean 的目录>"))
            for r in hil_srcs
        ]
        steps.append(
            shell(
                merge_argv(
                    [
                        *([loop["base_dataset"]] if loop.get("base_dataset") else []),
                        *(f"{r}_clean" for r in hil_srcs),
                    ],
                    ["…"],
                    m["repo_id"],
                    m["root"],
                )
            )
        )
        out["merge"] = steps
        req = pipeline.build_finetune_request(
            checkpoint=last["checkpoint"],
            dataset_repo_id=m["repo_id"],
            dataset_root=m["root"],
            steps=(last.get("train") or {}).get("steps") or 2000,
            batch_size=8,
            num_workers=2,
            device=None,
            lr=None,
            precision=(last.get("train") or {}).get("precision") or "auto",
        )
        from ..train import build_training_command

        argv = ["lerobot-train", *build_training_command(req, "<输出目录>")[3:]]
        out["train"] = shell(argv)
    return out


# ================================================================== 记录
@router.get("/hil/sessions")
def sessions(profile: str | None = None) -> dict:
    return {"sessions": store.list_sessions(profile)}


@router.get("/hil/sessions/{session_id}")
def session_detail(session_id: str) -> dict:
    rec = store.load_session(session_id)
    if rec is None:
        raise HTTPException(404, f"没有会话 {session_id}")
    return rec


@router.get("/hil/loop/{profile}")
def loop(profile: str) -> dict:
    _profile(profile)
    view = pipeline.loop_view(profile)
    view["merge_job"] = pipeline.merge_status()
    return view


class BaseBody(BaseModel):
    repo_id: str | None


@router.post("/hil/loop/{profile}/base")
def set_base(profile: str, body: BaseBody) -> dict:
    _profile(profile)
    if body.repo_id:
        try:
            info = pipeline.dataset_info(body.repo_id)
        except Exception as e:
            raise HTTPException(404, f"读不到数据集 {body.repo_id}：{e}") from e
        if info["has_intervention"]:
            raise HTTPException(400, "这是接管录的数据集（带 intervention 列），原示教集应当是普通录制的")
    lp = store.load_loop(profile)
    lp["base_dataset"] = body.repo_id or None
    store.save_loop(profile, lp)
    return {"base_dataset": lp["base_dataset"]}


@router.get("/hil/datasets")
def datasets() -> dict:
    from ..datasets import list_local_datasets_with_source

    out = []
    for d in list_local_datasets_with_source():
        rid = d.get("repo_id")
        try:
            info = pipeline.dataset_info(rid)
        except Exception:
            continue
        out.append({k: v for k, v in info.items() if k != "features"})
    out.sort(key=lambda x: x["repo_id"])
    return {"datasets": out}


# ================================================================== 合并 / 微调 / 部署
class MergeBody(BaseModel):
    profile: str
    round: int
    sources: list[str]
    output_name: str | None = None


@router.post("/hil/merge")
def merge(body: MergeBody) -> dict:
    _profile(body.profile)
    if len(body.sources) < 2:
        raise HTTPException(400, "至少选两个数据集（原示教集 + 至少一个接管数据集）")
    name = store.slug(
        body.output_name or f"{store.slug(body.profile)}_r{body.round}_merged_{datetime.now():%Y%m%d_%H%M%S}"
    )
    try:
        job = pipeline.start_merge(body.profile, body.round, body.sources, name)
    except (ValueError, RuntimeError) as e:
        _err(e, 409 if isinstance(e, RuntimeError) else 400)
    return job.status()


@router.get("/hil/merge")
def merge_status() -> dict:
    return {"job": pipeline.merge_status()}


class TrainBody(BaseModel):
    profile: str
    round: int
    steps: int = Field(2000, ge=1, le=1_000_000)
    batch_size: int = Field(8, ge=1, le=512)
    num_workers: int = Field(2, ge=0, le=32)
    device: str | None = None
    lr: float | None = None
    # 模型精度：auto / fp32 / half（16 位），见 lelab/precision.py
    precision: Literal["auto", "fp32", "half"] = "auto"
    # local：本机；cloud：这个档案推理中心「云端」那台机器（SSH）
    where: Literal["local", "cloud"] = "local"
    # 云端微调训练完是否自动取回最后一个检查点；不填 = 推理位置是云端就不取回，否则取回
    fetch_final: bool | None = None


@router.post("/hil/train")
def train(body: TrainBody) -> dict:
    from ..jobs import JobAlreadyRunningError

    _profile(body.profile)
    try:
        return pipeline.start_finetune(
            body.profile,
            body.round,
            steps=body.steps,
            batch_size=body.batch_size,
            num_workers=body.num_workers,
            device=body.device,
            lr=body.lr,
            precision=body.precision,
            where=body.where,
            fetch_final=body.fetch_final,
        )
    except JobAlreadyRunningError as e:
        raise HTTPException(409, f"已经有训练任务在跑：{e}") from e
    except (ValueError, RuntimeError) as e:
        _err(e)


class DeployBody(BaseModel):
    profile: str
    round: int
    checkpoint: str | None = None


@router.post("/hil/deploy")
def deploy(body: DeployBody) -> dict:
    _profile(body.profile)
    if session_manager.lifecycle == Lifecycle.RUNNING:
        ctl = session_manager.status().get("control") or {}
        if ctl.get("mode") in ("hil", "policy"):
            raise HTTPException(409, "推理 / 接管还在运行：先退出，再部署新模型")
    try:
        return pipeline.deploy(body.profile, body.round, body.checkpoint)
    except ValueError as e:
        _err(e)


# ================================================================== 模拟臂演示
class DemoBody(BaseModel):
    profile: str
    episodes: int = Field(6, ge=1, le=50)


@router.post("/hil/demo-dataset")
def demo_dataset(body: DemoBody) -> dict:
    from ..inference.settings import load_settings as load_inf

    prof = _profile(body.profile)
    if prof.backend == "real":
        raise HTTPException(400, "真机档案请用自己录的示教集")
    inf = load_inf(prof.name, prof.backend, prof.extensions)
    cams = {c.name: (c.height, c.width) for c in inf.cameras}
    repo_id = f"local/demo_base_{store.slug(prof.name)}_{datetime.now():%Y%m%d_%H%M%S}"
    t0 = time.monotonic()
    try:
        res = pipeline.make_demo_dataset(
            repo_id, cams, episodes=body.episodes, fps=prof.fps, task=inf.task or "把方块搬到右边"
        )
    except ValueError as e:
        _err(e)
    lp = store.load_loop(prof.name)
    lp["base_dataset"] = repo_id
    store.save_loop(prof.name, lp)
    return {**res, "seconds": round(time.monotonic() - t0, 1)}


class FlawBody(BaseModel):
    profile: str
    flaw_deg: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 12.0, 0.0, 0.0])
    latency_ms: float = 120.0


@router.post("/hil/demo-flawed")
def demo_flawed(body: FlawBody) -> dict:
    """生成一个"腕俯仰偏 12°"的演示模型，并设为当前推理模型（新开一轮），用来在模拟臂上走一遍闭环。"""
    from ..inference.checkpoints import inspect
    from ..inference.demo.checkpoint import make_demo_checkpoint
    from ..inference.settings import checkpoints_dir, load_settings as load_inf, save_settings as save_inf

    prof = _profile(body.profile)
    if prof.backend == "real":
        raise HTTPException(400, "演示模型只在模拟臂 / 假总线档案上用")
    if len(body.flaw_deg) != 6:
        raise HTTPException(422, "flaw_deg 要 6 个数")
    if session_manager.lifecycle == Lifecycle.RUNNING:
        ctl = session_manager.status().get("control") or {}
        if ctl.get("mode") in ("hil", "policy"):
            raise HTTPException(409, "推理 / 接管还在运行：先退出")
    inf = load_inf(prof.name, prof.backend, prof.extensions)
    out = checkpoints_dir() / f"lelab-demo-flawed-{datetime.now():%Y%m%d_%H%M%S}"
    make_demo_checkpoint(
        out,
        cameras={c.name: (c.height, c.width) for c in inf.cameras},
        latency_ms=body.latency_ms,
        flaw_deg=body.flaw_deg,
        fps=float(prof.fps),
    )
    inf.checkpoint = str(out)
    if inf.location not in ("local", "local_server"):
        inf.location = "local"
    save_inf(prof.name, inf)
    lp = store.load_loop(prof.name)
    store.current_round(lp, str(out))
    store.save_loop(prof.name, lp)
    return {"checkpoint": str(out), "info": inspect(out)}
