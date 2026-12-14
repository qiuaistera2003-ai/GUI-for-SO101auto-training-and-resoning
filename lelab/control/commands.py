"""“等价命令”：每个按钮背后对应哪条 LeRobot 命令行。

用处：对照学习；平台出问题时能脱离平台在命令行复现。
后续模块用 register_command_builder() 给自己的模式登记（M3 会登记 policy → lerobot-rollout ...）。
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Callable

from .profiles import Profile

CommandBuilder = Callable[[Profile], dict]
_BUILDERS: dict[str, CommandBuilder] = {}


def register_command_builder(mode: str) -> Callable[[CommandBuilder], CommandBuilder]:
    def deco(fn: CommandBuilder) -> CommandBuilder:
        _BUILDERS[mode] = fn
        return fn

    return deco


def _id(calibration: str, placeholder: str) -> str:
    return os.path.splitext(calibration)[0] if calibration else placeholder


def _port(port: str, placeholder: str) -> str:
    return port or placeholder


@register_command_builder("teleop_mirror")
def _teleop(profile: Profile) -> dict:
    f, ld = profile.follower, profile.leader
    if ld is None:
        return {"argv": None, "notes": ["这个档案没有主臂，镜像遥操作不可用"]}
    argv = [
        "lerobot-teleoperate",
        "--robot.type=so101_follower",
        f"--robot.port={_port(f.port, '<从臂端口>')}",
        f"--robot.id={_id(f.calibration, '<从臂标定名>')}",
        "--teleop.type=so101_leader",
        f"--teleop.port={_port(ld.port, '<主臂端口>')}",
        f"--teleop.id={_id(ld.calibration, '<主臂标定名>')}",
        f"--fps={profile.fps}",
    ]
    return {
        "argv": argv,
        "notes": [
            "平台在下发前多了一层安全守卫（关节限位 + 每帧限速），命令行里没有完全对应的参数；"
            "最接近的是 --robot.max_relative_target（它限制的是目标和当前实测位置的差）。",
            "平台的看门狗（浏览器心跳、服务器心跳）和急停按钮在命令行里也没有，命令行只能 Ctrl+C。",
        ],
    }


@register_command_builder("hold")
def _hold(profile: Profile) -> dict:
    return {
        "argv": None,
        "notes": [
            "“保持”是平台自己的状态，命令行里没有对应命令（LeRobot 的 rollout 在暂停时会做同样的事）。"
        ],
    }


def equivalent_command(profile: Profile, mode: str) -> dict:
    builder = _BUILDERS.get(mode)
    if builder is None:
        return {"mode": mode, "argv": None, "shell": None, "notes": ["这个模式还没有登记等价命令"]}
    out = builder(profile)
    notes = list(out.get("notes") or [])
    if profile.backend == "sim":
        notes.insert(
            0, "当前是模拟臂档案：下面是换成真机后的等价命令（端口、标定名取自档案，没填的是占位符）。"
        )
    elif profile.backend == "fakebus":
        notes.insert(0, "当前是假总线档案：命令行没有假总线，下面是接真机时的等价命令。")
    elif profile.backend == "mujoco":
        notes.insert(
            0,
            "当前是 MuJoCo 仿真档案：LeRobot 命令行不能直接驱动这个仿真从臂，下面是换成真机后的等价命令；"
            "不开平台看仿真场景可以用  python -m lelab.sim.view。",
        )
    argv = out.get("argv")
    return {
        "mode": mode,
        "argv": argv,
        "shell": " ".join(shlex.quote(a) for a in argv) if argv else None,
        "notes": notes,
    }
