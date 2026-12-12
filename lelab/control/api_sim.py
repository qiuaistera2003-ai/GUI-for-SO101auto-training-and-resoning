"""MuJoCo 仿真接口：/platform/sim/*（只对 backend = "mujoco" 的档案有意义）。

- GET  /platform/sim/info         装没装 mujoco、版本、有哪些场景
- POST /platform/sim/reset        重置场景（只重置方块，臂不瞬移），开始新一回合；给 x、y 就放在那里
- POST /platform/sim/place_cube   把方块放到某处（{"where":"target"} = 放进目标区，用来验证成功判定）
- GET  /platform/sim/frame.jpg    一帧仿真画面（camera = overview / front / top / wrist）
- GET  /platform/sim/stream.mjpg  连续画面（MJPEG，<img src> 直接能用，经 Tailscale 远程也能看）

画面在控制进程里渲染（MuJoCo 和物理状态都在那边），经本地 TCP 传过来。
挂在 api.py 的 router 上，所以 server.py 不用改。
"""

from __future__ import annotations

import base64
import time

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from .manager import SessionError, session_manager
from .state import Lifecycle

router = APIRouter()

MAX_STREAM_FPS = 15.0


def _require_mujoco_session() -> None:
    prof = session_manager.profile
    if session_manager.lifecycle != Lifecycle.RUNNING or prof is None:
        raise HTTPException(409, "没有正在运行的会话，先连接 MuJoCo 仿真档案")
    if prof.backend != "mujoco":
        raise HTTPException(409, f"当前档案「{prof.name}」不是 MuJoCo 仿真（backend = {prof.backend}）")


@router.get("/platform/sim/info")
def sim_info() -> dict:
    from ..sim import mujoco_version
    from ..sim.scenes import list_scenes

    return {"mujoco": mujoco_version(), "scenes": list_scenes()}


class ResetBody(BaseModel):
    seed: int | None = None
    randomize: bool | None = None
    # 给了 x、y（米）：方块放在这里开始新回合（泛化热力图上"点哪放哪"）
    x: float | None = None
    y: float | None = None


@router.post("/platform/sim/reset")
def sim_reset(body: ResetBody | None = None) -> dict:
    _require_mujoco_session()
    body = body or ResetBody()
    args: dict = {"kind": "scene_reset"}
    if body.seed is not None:
        args["seed"] = body.seed
    if body.randomize is not None:
        args["randomize"] = body.randomize
    if body.x is not None and body.y is not None:
        args.update(x=body.x, y=body.y)
    try:
        return session_manager.request("sim", args)
    except SessionError as e:
        raise HTTPException(e.status_code, str(e)) from e


class PlaceBody(BaseModel):
    where: str | None = None
    x: float | None = None
    y: float | None = None


@router.post("/platform/sim/place_cube")
def sim_place_cube(body: PlaceBody) -> dict:
    _require_mujoco_session()
    args: dict = {"kind": "place_cube"}
    if body.where:
        args["where"] = body.where
    elif body.x is not None and body.y is not None:
        args.update(x=body.x, y=body.y)
    else:
        raise HTTPException(422, "要么给 where=target，要么给 x、y（米）")
    try:
        return session_manager.request("sim", args)
    except SessionError as e:
        raise HTTPException(e.status_code, str(e)) from e


def _frame(camera: str, width: int, height: int, quality: int) -> bytes:
    res = session_manager.request(
        "sim_frame",
        {"camera": camera, "width": width, "height": height, "quality": quality},
        timeout_s=5.0,
    )
    return base64.b64decode(res["jpeg_b64"])


@router.get("/platform/sim/frame.jpg")
def sim_frame(
    camera: str = "overview",
    width: int = Query(640, ge=16, le=1280),
    height: int = Query(480, ge=16, le=960),
    quality: int = Query(75, ge=10, le=95),
) -> Response:
    _require_mujoco_session()
    try:
        jpg = _frame(camera, width, height, quality)
    except SessionError as e:
        raise HTTPException(e.status_code, str(e)) from e
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/platform/sim/stream.mjpg")
def sim_stream(
    camera: str = "overview",
    width: int = Query(640, ge=16, le=1280),
    height: int = Query(480, ge=16, le=960),
    fps: float = Query(10.0, gt=0, le=60),
    quality: int = Query(70, ge=10, le=95),
) -> StreamingResponse:
    _require_mujoco_session()
    period = 1.0 / min(fps, MAX_STREAM_FPS)
    profile_name = session_manager.profile.name if session_manager.profile else None

    def gen():
        fails = 0
        while True:
            t0 = time.monotonic()
            prof = session_manager.profile
            if session_manager.lifecycle != Lifecycle.RUNNING or prof is None or prof.name != profile_name:
                return  # 会话断开 / 换了档案：结束这条流，页面会重新连
            try:
                jpg = _frame(camera, width, height, quality)
                fails = 0
            except SessionError:
                fails += 1
                if fails >= 5:
                    return
                time.sleep(0.5)
                continue
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpg)).encode()
                + b"\r\n\r\n"
                + jpg
                + b"\r\n"
            )
            left = period - (time.monotonic() - t0)
            if left > 0:
                time.sleep(left)

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )
