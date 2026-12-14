"""控制模式注册表 —— 后续模块往这里加模式，骨架不用改。

一个模式就是一个类：进入时做准备，每帧给出从臂目标（或返回 None 表示保持），退出时收尾。
模式只"提议"目标，真正下发前一定经过 SafetyGuard；暂停 / 急停时根本不会调用 step()。

M1 自带两个模式：
- hold：原地保持（连接后的默认状态）；
- teleop_mirror：镜像遥操作（从臂跟随主臂，主臂卸力由人拉）。

M2 新增（m2_modes.py）：follower_jog、leader_jog、reverse_mirror、freeze、go_home。
M3 预计新增：policy（sync / rtc / remote 推理引擎在 step() 里出动作）。
M4 预计新增：dagger 的 correction（纠正段 = 主臂驱动从臂并录 intervention 列）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, ClassVar


@dataclass
class ControlContext:
    """每帧传给模式的上下文。模式只读硬件读数，只通过返回值或 request_* 影响外界。"""

    profile: Any
    hardware: Any
    follower_q: dict[str, float] = field(default_factory=dict)  # 从臂实测
    leader_q: dict[str, float] | None = None  # 主臂实测（没有主臂时为 None）
    last_sent: dict[str, float] | None = None  # 上一帧实际下发给从臂的目标
    leader_last_sent: dict[str, float] | None = None  # 上一帧实际下发给主臂的目标（M2）
    leader_torque_on: bool = False  # 主臂当前是否上力矩（M2）
    now: float = 0.0
    dt: float = 0.0
    tick: int = 0
    # 模式可以往这里放任意可 JSON 序列化的东西，会原样出现在遥测的 "extra" 里
    # （M3：推理延迟、队列深度、预测动作块；M4：干预计数……）
    telemetry_extra: dict[str, Any] = field(default_factory=dict)
    # 模式请求暂停（例如 M4 检测到需要人接管）；控制循环读完后清空
    pause_request: str | None = None
    # M4：模式请求切主臂力矩（接管续训在 自主 / 暂停对齐 / 纠正 之间切换时用）；控制循环执行后清空。
    # 走控制器而不是模式自己调硬件，是为了让控制器记的力矩状态、主臂守卫参考点和硬件保持一致。
    leader_torque_request: bool | None = None
    # 急停时控制进程先设这个再调 on_exit，模式据此区分「急停退出」和「正常切换」（M4：急停时丢掉进行中的纠正）
    estop_reason: str | None = None
    events: list[tuple[str, str]] = field(default_factory=list)

    def emit(self, level: str, msg: str) -> None:
        self.events.append((level, msg))


class ControlMode:
    name: ClassVar[str] = ""
    label: ClassVar[str] = ""  # 界面上的中文名
    description: ClassVar[str] = ""
    needs_leader: ClassVar[bool] = False
    # 人不在（浏览器心跳断）时是否必须暂停。只有"完全不会自己动"的模式才可以设 False。
    requires_operator: ClassVar[bool] = True
    # 进入模式时主臂要不要上力矩：True 上、False 卸、None 不管
    leader_torque: ClassVar[bool | None] = None
    # 属于哪个模块（界面按模块分组；未实现的模块不显示）
    module: ClassVar[str] = "M1"
    # M4：模式自己按阶段管主臂力矩（通过 ctx.leader_torque_request），这时不许手动切
    manages_leader_torque: ClassVar[bool] = False

    def __init__(self, args: dict | None = None):
        self.args = args or {}

    def on_enter(self, ctx: ControlContext) -> None:  # noqa: B027 - 默认什么也不做
        pass

    def step(self, ctx: ControlContext) -> dict[str, float] | None:
        return None

    def on_pause(self, ctx: ControlContext) -> None:  # noqa: B027
        """暂停时模式对象保留（M3 的策略不用重新加载），只是不再调用 step()。"""

    def on_resume(self, ctx: ControlContext) -> None:  # noqa: B027
        """从暂停恢复时调用（M3 在这里清空过期的动作队列）。"""

    def leader_target(self, ctx: ControlContext) -> dict[str, float] | None:
        """需要驱动主臂的模式（M2 反向镜像、M4 暂停对齐）覆盖这个。"""
        return None

    def on_exit(self, ctx: ControlContext) -> None:  # noqa: B027
        pass

    def drive_info(self) -> tuple[str, str | None] | None:
        """这一帧从臂是谁在开：("human", None) 人（遥操作 / 纠正）、("policy", 模型名) 策略、None 都不算。

        泛化热力图在仿真里按这个把回合分成"示教"和"测试"（lelab/genmap）。
        """
        return None

    @classmethod
    def check(cls, args: dict, ctx: ControlContext) -> None:  # noqa: B027
        """切换到这个模式之前检查参数（M2 起）。不合格就抛 ValueError，状态机不会变。"""

    def command(self, name: str, args: dict, ctx: ControlContext) -> dict | None:
        """模式运行中的按钮 / 滑块（M2 起，经 /platform/m2/cmd → 控制进程的 mode_cmd）。"""
        raise ValueError(f"「{self.label or self.name}」没有可调的参数")

    @classmethod
    def describe(cls) -> dict:
        return {
            "name": cls.name,
            "label": cls.label,
            "description": cls.description,
            "needs_leader": cls.needs_leader,
            "requires_operator": cls.requires_operator,
            "module": cls.module,
        }


_REGISTRY: dict[str, type[ControlMode]] = {}


def register_mode(cls: type[ControlMode]) -> type[ControlMode]:
    if not cls.name:
        raise ValueError("模式必须有 name")
    _REGISTRY[cls.name] = cls
    return cls


def get_mode(name: str) -> type[ControlMode]:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"没有名为 {name!r} 的控制模式") from None


def list_modes() -> list[dict]:
    return [cls.describe() for cls in _REGISTRY.values()]


# ---------------------------------------------------------------- M1 自带模式


@register_mode
class HoldMode(ControlMode):
    name = "hold"
    label = "保持"
    description = "从臂停在当前位置不动"
    requires_operator = False

    def step(self, ctx: ControlContext) -> dict[str, float] | None:
        return None


@register_mode
class TeleopMirrorMode(ControlMode):
    name = "teleop_mirror"
    label = "镜像遥操作"
    description = "主臂卸力由人拉，从臂跟随；进入时主从差得多会先慢速对齐再跟随"
    needs_leader = True
    leader_torque = False

    # M2：软启动。主从误差超过 ALIGN_START_DEG 时，先按平滑轨迹（约 30°/s）追上主臂，
    # 误差小于 ALIGN_DONE_DEG 后才切成直接跟随，避免进入镜像时从臂按守卫上限（180°/s）猛冲。
    ALIGN_START_DEG: ClassVar[float] = 2.0
    ALIGN_DONE_DEG: ClassVar[float] = 1.0

    def on_enter(self, ctx: ControlContext) -> None:
        self._entered = time.monotonic()
        self._start_align(ctx, announce=True)

    def on_resume(self, ctx: ControlContext) -> None:
        # 暂停期间人可能拉过主臂：继续时同样先对齐
        self._start_align(ctx, announce=True)

    def _start_align(self, ctx: ControlContext, *, announce: bool) -> None:
        from .motion import SmoothTracker

        self._tracker = None
        if not ctx.leader_q:
            return
        ref = ctx.last_sent or ctx.follower_q
        worst = max(
            (abs(ctx.leader_q[k] - ref.get(k, ctx.follower_q.get(k, 0.0))), k.removesuffix(".pos"))
            for k in ctx.leader_q
        )
        if worst[0] > self.ALIGN_START_DEG:
            self._tracker = SmoothTracker(ref, speed_scale=float(self.args.get("align_speed", 0.5)))
            if announce:
                unit = "" if worst[1] == "gripper" else "°"  # 夹爪是 0–100，不是角度
                ctx.emit("warn", f"主从误差较大（{worst[1]} 差 {worst[0]:.0f}{unit}），从臂先慢速对齐再跟随")

    def step(self, ctx: ControlContext) -> dict[str, float] | None:
        if ctx.leader_q is None:
            return None
        tr = getattr(self, "_tracker", None)
        if tr is None:
            return dict(ctx.leader_q)
        tr.set_goal(ctx.leader_q)
        out = tr.step(ctx.dt)
        if max(abs(out[k] - ctx.leader_q[k]) for k in ctx.leader_q) < self.ALIGN_DONE_DEG:
            # 这一帧仍发平滑值，下一帧起直接跟随：交接处的跳变 < ALIGN_DONE_DEG
            self._tracker = None
            ctx.emit("info", "已对齐，开始跟随主臂")
        return out

    def drive_info(self) -> tuple[str, str | None] | None:
        return ("human", None)

    def on_exit(self, ctx: ControlContext) -> None:
        self._tracker = None
