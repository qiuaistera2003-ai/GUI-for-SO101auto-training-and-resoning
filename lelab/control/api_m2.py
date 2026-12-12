"""M2 接口：/platform/m2/*（主从臂分别操控的按钮、滑块、命名位姿）。

- POST /platform/m2/cmd           模式运行中的按钮 / 滑块（goal、nudge、cartesian、speed、stop、align）
- POST /platform/m2/leader_torque 手动切主臂力矩
- GET  /platform/m2/poses         列出当前（或指定）档案的命名位姿
- POST /platform/m2/poses         把某条臂"此刻的实测位置"存成命名位姿
- DELETE /platform/m2/poses/{name}
- POST /platform/m2/go_home       慢速回到某个命名位姿

挂在 api.py 的 router 上，所以 server.py 不用改。
"""

from __future__ import annotations

import time
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import poses as _poses
from .commands import register_command_builder
from .manager import SessionError, session_manager
from .profiles import Profile
from .state import Lifecycle

router = APIRouter()

# 存位姿时遥测最多可以旧多少（秒）
POSE_MAX_AGE_S = 1.0


def _raise(e: SessionError):
    raise HTTPException(status_code=e.status_code, detail=str(e))


def _running_profile() -> Profile:
    if session_manager.lifecycle != Lifecycle.RUNNING or session_manager.profile is None:
        raise HTTPException(409, "没有正在运行的会话，先连接")
    return session_manager.profile


class CmdBody(BaseModel):
    mode: str  # 发给哪个模式（必须是当前模式，防止页面状态过期时误操作）
    name: str
    args: dict = Field(default_factory=dict)


class TorqueBody(BaseModel):
    enabled: bool


class SavePoseBody(BaseModel):
    name: str
    arm: Literal["follower", "leader"] = "follower"


class GoHomeBody(BaseModel):
    name: str
    speed: float = Field(0.25, ge=0.05, le=1.0)


@router.post("/platform/m2/cmd")
def m2_cmd(body: CmdBody) -> dict:
    try:
        res = session_manager._send_cmd(
            "mode_cmd", {"mode": body.mode, "name": body.name, "args": body.args}, timeout_s=2.0
        )
    except SessionError as e:
        _raise(e)
    return {"ok": True, **(res or {})}


@router.post("/platform/m2/leader_torque")
def m2_leader_torque(body: TorqueBody) -> dict:
    try:
        return session_manager.command("leader_torque", {"enabled": body.enabled})
    except SessionError as e:
        _raise(e)


@router.get("/platform/m2/poses")
def m2_list_poses(profile: str | None = None) -> dict:
    name = profile or (session_manager.profile.name if session_manager.profile else None)
    if not name:
        return {"profile": None, "poses": {}}
    try:
        return {"profile": name, "poses": _poses.list_poses(name)}
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/platform/m2/poses")
def m2_save_pose(body: SavePoseBody) -> dict:
    prof = _running_profile()
    tel = session_manager.telemetry
    if not tel or time.time() - float(tel.get("t", 0)) > POSE_MAX_AGE_S:
        raise HTTPException(409, "没有最新的实测读数，稍等再存")
    if tel.get("loop", {}).get("read_fail"):
        raise HTTPException(409, "从臂读数失败中，不能存位姿")
    joints = tel.get(body.arm)
    if not joints:
        raise HTTPException(409, "这条臂没有读数（档案里没有主臂？）")
    try:
        entry = _poses.save_pose(prof.name, body.name, joints, arm=body.arm, backend=prof.backend)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    arm_label = "从臂" if body.arm == "follower" else "主臂"
    session_manager.add_event("info", f"已把{arm_label}当前位姿存为「{body.name.strip()}」")
    return {"profile": prof.name, "name": body.name.strip(), "pose": entry}


@router.delete("/platform/m2/poses/{name}")
def m2_delete_pose(name: str, profile: str | None = None) -> dict:
    pname = profile or (session_manager.profile.name if session_manager.profile else None)
    if not pname:
        raise HTTPException(400, "要指定档案")
    try:
        return {"deleted": _poses.delete_pose(pname, name)}
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/platform/m2/go_home")
def m2_go_home(body: GoHomeBody) -> dict:
    prof = _running_profile()
    try:
        pose = _poses.get_pose(prof.name, body.name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if pose is None:
        raise HTTPException(404, f"档案「{prof.name}」里没有叫「{body.name}」的位姿，先存一个")
    args = {"pose": pose["joints"], "name": body.name.strip(), "speed": body.speed}
    try:
        return session_manager.command("set_mode", {"mode": "go_home", "args": args})
    except SessionError as e:
        _raise(e)


# ------------------------------------------------------------------ 等价命令（说明为主）
def _no_cli(text: str):
    def build(profile: Profile) -> dict:
        return {"argv": None, "notes": [text]}

    return build


register_command_builder("follower_jog")(
    _no_cli(
        "“只动从臂”是平台自己的功能，LeRobot 没有对应命令行。"
        "等价的 Python：robot.send_action({'shoulder_pan.pos': 10.0, ...})，"
        "但平台额外做了平滑限速（梯形速度）和末端点动（逆运动学）。"
    )
)
register_command_builder("leader_jog")(
    _no_cli(
        "“只动主臂”没有对应命令行。等价的 Python：leader.enable_torque(); "
        "leader.send_feedback({...})（LeRobot DAgger 暂停时对齐主臂就是这么做的）。"
    )
)
register_command_builder("reverse_mirror")(
    _no_cli("“反向镜像”没有对应命令行：从臂按滑块走，每帧把从臂实测发给主臂 send_feedback。")
)
register_command_builder("freeze")(_no_cli("“冻结”没有对应命令行：两条臂都上力矩停在原地。"))
register_command_builder("go_home")(
    _no_cli("“回安全位”没有对应命令行。LeRobot 的 rollout 结束时也会回到初始位姿，但不是按你保存的实测位姿。")
)
