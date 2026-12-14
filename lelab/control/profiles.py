"""配置档案：每个按钮背后的一份 JSON（机器人、端口、标定、安全参数……）。

存放位置：~/.cache/huggingface/lerobot/lelab_platform/profiles/<name>.json
第一次用时自动生成一份 "sim-default"（模拟主从臂），不接硬件就能点。

M3（推理中心）以后往 Profile.extensions["inference"] 里放推理位置和 RTC 参数，
M2 / M4 同理用自己的键，骨架不需要改字段。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .safety import DEFAULT_JOINT_LIMITS, DEFAULT_MAX_STEP


def profiles_dir() -> Path:
    """每次现读环境变量，测试里可以改 LELAB_PLATFORM_PROFILES_DIR 指到临时目录。"""
    return Path(
        os.environ.get(
            "LELAB_PLATFORM_PROFILES_DIR",
            os.path.expanduser("~/.cache/huggingface/lerobot/lelab_platform/profiles"),
        )
    )


_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class ArmSettings(BaseModel):
    port: str = ""
    # LeLab 标定文件名（如 "white_follower.json"）；模拟臂可以留空
    calibration: str = ""


class SafetySettings(BaseModel):
    joint_limits: dict[str, tuple[float, float]] = Field(default_factory=lambda: dict(DEFAULT_JOINT_LIMITS))
    max_step: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_MAX_STEP))
    # 浏览器心跳断开多久算"人不在"（方案定的是 0.5 s）
    operator_timeout_ms: int = Field(500, ge=100, le=10_000)
    # 为 False 时没有浏览器也能动（只给脚本 / 测试用，界面上会标红）
    require_operator: bool = True
    # 服务器 → 控制进程心跳超时
    server_timeout_ms: int = Field(500, ge=100, le=10_000)
    # 从臂读数连续失败多少帧 → 暂停（30 Hz 下 3 帧 = 0.1 s）；
    # 再多 → 故障（300 帧 = 10 s）。故障退出时不卸力，舵机停在最后的目标上
    read_fail_pause: int = Field(3, ge=1)
    read_fail_fault: int = Field(300, ge=2)
    # 单帧读数耗时超过这个值算"观测过期"
    obs_stale_ms: int = Field(200, ge=10)
    # 急停动作："hold" 原地保持（默认）；"torque_off" 卸力（臂会掉！）
    estop_action: Literal["hold", "torque_off"] = "hold"
    # 断开连接时从臂是否卸力（LeRobot 默认 True：会掉）
    disconnect_torque_off: bool = True
    # 服务器失联后，控制进程保持多久再自行断开
    orphan_timeout_s: float = Field(30.0, ge=1.0)


class SimSettings(BaseModel):
    # 模拟主臂（sim 后端；mujoco 后端没填主臂端口时）在没人拉的时候按脚本自己动
    leader_script: bool = True
    # ---- 下面只给 mujoco 后端用（lelab/sim/）----
    # 场景：cube_pick（抓方块放进目标区）/ empty（空桌面）
    scene: str = "cube_pick"
    # 重置时方块位置随机（False = 每次放在出生区中心）
    randomize: bool = True
    # 随机种子（None = 每次连接都不一样；填数字 = 每次连接后的方块位置序列一样，方便对比）
    seed: int | None = None


class Profile(BaseModel):
    name: str
    # sim：纯模拟臂；fakebus：真 LeRobot 类 + 假总线（检查真机代码路径）；real：真机；
    # mujoco：从臂在 MuJoCo 物理仿真里（可选依赖 mujoco，见 lelab/sim/）
    backend: Literal["sim", "fakebus", "real", "mujoco"] = "sim"
    description: str = ""
    follower: ArmSettings = Field(default_factory=ArmSettings)
    # None = 只有从臂（推理时可以不接主臂）
    leader: ArmSettings | None = Field(default_factory=ArmSettings)
    fps: int = Field(30, ge=5, le=200)
    telemetry_hz: int = Field(30, ge=1, le=60)
    safety: SafetySettings = Field(default_factory=SafetySettings)
    sim: SimSettings = Field(default_factory=SimSettings)
    # 后续模块的扩展区（M2 / M3 / M4 各自一个键）
    extensions: dict = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        if not _NAME_RE.match(v):
            raise ValueError("档案名只能用英文字母、数字、下划线、点和连字符，最长 64 个字符")
        return v


def default_sim_profile() -> Profile:
    return Profile(
        name="sim-default",
        backend="sim",
        description="模拟主从臂：不接硬件，用来熟悉按钮和测试急停、看门狗",
        follower=ArmSettings(calibration="sim_follower"),
        leader=ArmSettings(calibration="sim_leader"),
    )


def default_real_profile_template() -> Profile:
    """真机档案模板：端口和标定名要在设备页确认后再填。"""
    return Profile(
        name="real-so101",
        backend="real",
        description="真机：从臂 + 主臂（端口、标定名待填）",
        # M0 约定：0.7 重新标定后用 _v07 后缀的新名字，不沿用 JoyandAI 0.4.3 的旧标定
        follower=ArmSettings(port="", calibration="white_follower_v07.json"),
        leader=ArmSettings(port="", calibration="black_leader_v07.json"),
    )


def default_fakebus_profile() -> Profile:
    return Profile(
        name="fakebus-default",
        backend="fakebus",
        description="真 LeRobot SO101 类 + 内存假总线：不接臂检查真机那条代码路径",
        follower=ArmSettings(calibration="fakebus_follower"),
        leader=ArmSettings(calibration="fakebus_leader"),
    )


def default_mujoco_profile() -> Profile:
    return Profile(
        name="mujoco-cube",
        backend="mujoco",
        description="MuJoCo 物理仿真：桌上有方块和相机，遥操作 / 推理 / 接管都能在仿真里测（需要 pip install mujoco）",
        follower=ArmSettings(calibration="mujoco_follower"),
        # 主臂端口留空 = 模拟主臂；填上真主臂的端口和标定 = 用真主臂遥操作仿真里的从臂
        leader=ArmSettings(calibration="sim_leader"),
        sim=SimSettings(scene="cube_pick"),
    )


def _path(name: str) -> Path:
    if not _NAME_RE.match(name):
        raise ValueError(f"非法档案名 {name!r}")
    return profiles_dir() / f"{name}.json"


def ensure_defaults() -> None:
    profiles_dir().mkdir(parents=True, exist_ok=True)
    for make in (
        default_sim_profile,
        default_fakebus_profile,
        default_real_profile_template,
        default_mujoco_profile,
    ):
        prof = make()
        if not _path(prof.name).exists():
            save_profile(prof)


def list_profiles() -> list[Profile]:
    ensure_defaults()
    out = []
    for f in sorted(profiles_dir().glob("*.json")):
        try:
            out.append(Profile.model_validate_json(f.read_text(encoding="utf-8")))
        except Exception:  # 坏文件跳过，不让整页打不开
            continue
    return out


def load_profile(name: str) -> Profile:
    ensure_defaults()
    p = _path(name)
    if not p.exists():
        raise FileNotFoundError(f"没有名为 {name!r} 的档案")
    return Profile.model_validate_json(p.read_text(encoding="utf-8"))


def save_profile(profile: Profile) -> Profile:
    profiles_dir().mkdir(parents=True, exist_ok=True)
    p = _path(profile.name)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(profile.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp, p)
    return profile


def delete_profile(name: str) -> bool:
    p = _path(name)
    if p.exists():
        p.unlink()
        return True
    return False
