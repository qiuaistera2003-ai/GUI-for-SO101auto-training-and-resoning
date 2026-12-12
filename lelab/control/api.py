"""平台接口：/platform/*（REST，按钮命令）和 /ws/platform（WebSocket，遥测 + 心跳）。

浏览器心跳的做法：服务器每约 33 ms 在 WebSocket 上发 ping，页面收到立即回 pong。
用"服务器发、页面回"而不是页面自己定时发，是因为浏览器会把后台标签页的定时器降到 1 Hz，
但收到网络消息的回调不受这个限制，所以切到别的标签页不会误触发看门狗（真机待测清单里要验证）。
只有带 role=operator 的连接（控制台页面）算"有人在看"。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from . import profiles as _profiles
from .commands import equivalent_command
from .manager import SessionError, session_manager
from .modes import list_modes
from .state import Lifecycle

router = APIRouter()


def _raise(e: SessionError) -> None:
    raise HTTPException(status_code=e.status_code, detail=str(e))


class StartBody(BaseModel):
    profile: str


class ModeBody(BaseModel):
    mode: str
    args: dict = Field(default_factory=dict)


class EstopBody(BaseModel):
    reason: str = "user"


class SimBody(BaseModel):
    kind: str
    duration_s: float = 2.0
    args: dict = Field(default_factory=dict)


# ------------------------------------------------------------------ 状态
@router.get("/platform/status")
def platform_status() -> dict:
    st = session_manager.status()
    st["telemetry"] = session_manager.telemetry
    return st


@router.get("/platform/modes")
def platform_modes() -> dict:
    return {"modes": list_modes()}


@router.get("/platform/events")
def platform_events(since: int = 0) -> dict:
    return {"events": [e for e in session_manager.events if e["seq"] > since]}


# ------------------------------------------------------------------ 档案
@router.get("/platform/profiles")
def get_profiles() -> dict:
    return {"profiles": [p.model_dump(mode="json") for p in _profiles.list_profiles()]}


@router.get("/platform/profiles/{name}")
def get_profile(name: str) -> dict:
    try:
        return _profiles.load_profile(name).model_dump(mode="json")
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(404, str(e)) from e


@router.put("/platform/profiles/{name}")
def put_profile(name: str, body: dict) -> dict:
    body = {**body, "name": name}
    try:
        prof = _profiles.Profile.model_validate(body)
    except Exception as e:
        raise HTTPException(422, f"档案格式不对：{e}") from e
    cur = session_manager.profile
    if session_manager.owns_hardware() and cur is not None and cur.name == name:
        raise HTTPException(409, "这个档案正在使用，断开后再改")
    return _profiles.save_profile(prof).model_dump(mode="json")


@router.delete("/platform/profiles/{name}")
def delete_profile(name: str) -> dict:
    cur = session_manager.profile
    if session_manager.owns_hardware() and cur is not None and cur.name == name:
        raise HTTPException(409, "这个档案正在使用，断开后再删")
    try:
        return {"deleted": _profiles.delete_profile(name)}
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/platform/command")
def get_equivalent_command(profile: str, mode: str = "teleop_mirror") -> dict:
    try:
        prof = _profiles.load_profile(profile)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(404, str(e)) from e
    return equivalent_command(prof, mode)


# ------------------------------------------------------------------ 会话与按钮
@router.post("/platform/session/start")
def start_session(body: StartBody) -> dict:
    try:
        return session_manager.start(body.profile)
    except SessionError as e:
        _raise(e)


@router.post("/platform/session/stop")
def stop_session() -> dict:
    return session_manager.stop()


@router.post("/platform/fault/reset")
def reset_fault() -> dict:
    try:
        return session_manager.reset_fault()
    except SessionError as e:
        _raise(e)


@router.post("/platform/mode")
def set_mode(body: ModeBody) -> dict:
    try:
        return session_manager.command("set_mode", {"mode": body.mode, "args": body.args})
    except SessionError as e:
        _raise(e)


@router.post("/platform/pause")
def pause() -> dict:
    try:
        return session_manager.command("pause")
    except SessionError as e:
        _raise(e)


@router.post("/platform/resume")
def resume() -> dict:
    try:
        return session_manager.command("resume")
    except SessionError as e:
        _raise(e)


@router.post("/platform/estop")
def estop(body: EstopBody | None = None) -> dict:
    """急停：永远返回 200，能停的都停（控制进程 + LeLab 原有功能）。"""
    return session_manager.estop((body.reason if body else "user") or "user")


@router.post("/platform/estop/reset")
def estop_reset() -> dict:
    try:
        return session_manager.command("reset_estop")
    except SessionError as e:
        _raise(e)


@router.post("/platform/sim")
def sim_command(body: SimBody) -> dict:
    try:
        return session_manager.command("sim", {"kind": body.kind, "duration_s": body.duration_s, **body.args})
    except SessionError as e:
        _raise(e)


# ------------------------------------------------------------------ WebSocket
TELEMETRY_MIN_PERIOD_S = 1.0 / 30.0
STATUS_PERIOD_S = 0.5


async def platform_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    client_id = uuid.uuid4().hex[:8]
    role = websocket.query_params.get("role", "viewer")
    is_operator = role == "operator"
    sent_tel = -1
    sent_status = -1
    # 新连上的页面只补最近 50 条事件
    sent_event = max((e["seq"] for e in session_manager.events), default=0) - 50
    last_status_t = 0.0
    last_tel_t = 0.0
    pings: dict[int, float] = {}
    seq = 0
    closed = asyncio.Event()

    async def receiver() -> None:
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == "pong" and is_operator:
                    sent_at = pings.pop(int(msg.get("seq", -1)), None)
                    rtt = (time.monotonic() - sent_at) * 1000.0 if sent_at else None
                    session_manager.note_operator(client_id, rtt)
                    # 只保留最近的几个 ping，避免堆积
                    for k in [k for k in pings if k < int(msg.get("seq", 0)) - 20]:
                        pings.pop(k, None)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            closed.set()

    recv_task = asyncio.create_task(receiver())
    try:
        while not closed.is_set():
            now = time.monotonic()
            out: list[dict[str, Any]] = []
            if is_operator:
                seq += 1
                pings[seq] = now
                out.append({"type": "ping", "seq": seq})
            if session_manager.status_seq != sent_status or now - last_status_t > STATUS_PERIOD_S:
                sent_status = session_manager.status_seq
                last_status_t = now
                out.append({"type": "status", "status": session_manager.status()})
            if (
                session_manager.lifecycle == Lifecycle.RUNNING
                and session_manager.telemetry_seq != sent_tel
                and now - last_tel_t >= TELEMETRY_MIN_PERIOD_S
            ):
                sent_tel = session_manager.telemetry_seq
                last_tel_t = now
                out.append({"type": "telemetry", "telemetry": session_manager.telemetry})
            for ev in list(session_manager.events):
                if ev["seq"] > sent_event:
                    out.append({"type": "event", "event": ev})
                    sent_event = ev["seq"]
            for m in out:
                await websocket.send_json(m)
            # 每轮约 33 ms：遥测 30 Hz，ping 也是 30 Hz（消息很小），看门狗 500 ms 内有十几次机会
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(closed.wait(), timeout=TELEMETRY_MIN_PERIOD_S)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        recv_task.cancel()
        session_manager.drop_operator(client_id)


# M2：主从臂分别操控的接口挂在同一个 router 上（server.py 不用改）
from .api_m2 import router as _m2_router  # noqa: E402

router.routes.extend(_m2_router.routes)

# MuJoCo 仿真：/platform/sim/*（场景重置、仿真画面）
from .api_sim import router as _sim_router  # noqa: E402

router.routes.extend(_sim_router.routes)
