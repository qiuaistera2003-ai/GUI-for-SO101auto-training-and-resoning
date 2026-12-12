"""M2：主从臂分别操控。

方案 4.3 的模式表，一行一个模式（镜像遥操作在 modes.py，M1 已有，M2 给它加了软启动）：

| 模式            | 主臂                         | 从臂                              |
|-----------------|------------------------------|-----------------------------------|
| follower_jog    | 卸力                         | 滑块 / 关节点动 / 末端点动（IK）  |
| leader_jog      | 上力矩，滑块 / 对齐到从臂    | 保持                              |
| reverse_mirror  | 上力矩，跟随从臂实测         | 滑块 / 关节点动 / 末端点动        |
| freeze          | 上力矩保持                   | 保持                              |
| go_home         | 不管                         | 慢速回到实测保存的安全位          |

所有会动的目标都先过 SmoothTracker（限速 + 限加速度），再过 process.py 里的安全守卫
（从臂、主臂各一个），所以拖滑块、点按钮、切模式都不会让臂猛冲。
运行中的按钮走 ControlMode.command()（/platform/m2/cmd → 控制进程的 mode_cmd）。
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np

from . import kinematics as kin
from .modes import ControlContext, ControlMode, register_mode
from .motion import SmoothTracker
from .safety import MOTORS

# 末端点动单次最大位移（米）：防止输错单位一下子走很远
MAX_CART_STEP_M = 0.05
# 关节点动单次最大角度（度）
MAX_JOINT_NUDGE_DEG = 30.0
# 末端点动的"桌面"：目标末端高度（base_link 坐标，米）不能低于它。base_link 原点在底座底面，
# 所以 0 大约就是桌面。档案 extensions["m2"]["min_ee_z_m"] 可改。没有碰撞检测，只防"往下点到桌子里"。
DEFAULT_MIN_EE_Z_M = 0.015


def _strip(d: dict[str, float] | None) -> dict[str, float] | None:
    if d is None:
        return None
    return {k.removesuffix(".pos"): round(float(v), 2) for k, v in d.items()}


def _limits(ctx: ControlContext) -> dict[str, tuple[float, float]]:
    lim = ctx.profile.safety.joint_limits
    return {m: (float(v[0]), float(v[1])) for m, v in lim.items()}


def _speed(args: dict, default: float) -> float:
    try:
        v = float(args.get("speed", default))
    except (TypeError, ValueError):
        raise ValueError("速度必须是 0.05–1 之间的数") from None
    if not math.isfinite(v):
        raise ValueError("速度必须是 0.05–1 之间的数")
    return min(max(v, 0.05), 1.0)


class _JogBase(ControlMode):
    """一条臂按"目标 → 平滑设定值"走。子类决定驱动哪条臂。"""

    module = "M2"
    arm: ClassVar[str] = "follower"  # "follower" | "leader"
    default_speed: ClassVar[float] = 0.4

    def _start(self, ctx: ControlContext) -> dict[str, float]:
        if self.arm == "follower":
            return dict(ctx.last_sent or ctx.follower_q)
        return dict(ctx.leader_q or ctx.leader_last_sent or {})

    def _measured(self, ctx: ControlContext) -> dict[str, float] | None:
        return ctx.follower_q if self.arm == "follower" else ctx.leader_q

    def on_enter(self, ctx: ControlContext) -> None:
        start = self._start(ctx)
        if not start:
            raise ValueError("没有读到这条臂的位置")
        self.tracker = SmoothTracker(start, speed_scale=_speed(self.args, self.default_speed))
        self.last_ik: dict | None = None
        self.limit_hits: list[str] = []
        goal = self.args.get("goal")
        if isinstance(goal, dict):
            self.tracker.set_goal(goal)
        self.limit_hits = self.tracker.clamp_goal(_limits(ctx))
        self._publish(ctx)

    def on_resume(self, ctx: ControlContext) -> None:
        # 暂停时臂停在实测位置：从那里重新开始，目标也清掉，继续后不会自己走
        self.tracker.reset(self._start(ctx))
        self._publish(ctx)

    def on_exit(self, ctx: ControlContext) -> None:
        ctx.telemetry_extra.pop("m2", None)

    # ---------------- 按钮 ----------------
    def command(self, name: str, args: dict, ctx: ControlContext) -> dict | None:
        tr = self.tracker
        if name == "goal":
            joints = args.get("joints") or {}
            if not isinstance(joints, dict) or not joints:
                raise ValueError("goal 需要 joints")
            for k, v in joints.items():
                if k.removesuffix(".pos") not in MOTORS:
                    raise ValueError(f"没有关节 {k}")
                if not isinstance(v, int | float) or not math.isfinite(v):
                    raise ValueError(f"{k} 的目标不是有限数字")
            tr.set_goal(joints)
        elif name == "nudge":
            m = str(args.get("joint", ""))
            if m not in MOTORS:
                raise ValueError(f"没有关节 {m!r}")
            d = float(args.get("delta", 0.0))
            if not math.isfinite(d) or abs(d) > MAX_JOINT_NUDGE_DEG:
                raise ValueError(f"单次点动最多 {MAX_JOINT_NUDGE_DEG:.0f}°")
            tr.nudge(m, d)
        elif name == "cartesian":
            self._cartesian(args, ctx)
        elif name == "speed":
            tr.set_speed(_speed(args, tr.speed_scale))
        elif name == "stop":
            tr.stop()
        elif name == "align":
            self._align(ctx)
        else:
            raise ValueError(f"「{self.label}」不支持 {name!r}")
        self.limit_hits = tr.clamp_goal(_limits(ctx))
        self._publish(ctx)
        return {"goal": _strip(tr.goal), "limit_hits": self.limit_hits, "ik": self.last_ik}

    def _cartesian(self, args: dict, ctx: ControlContext) -> None:
        try:
            d = np.array([float(args.get(k, 0.0)) for k in ("dx", "dy", "dz")])
        except (TypeError, ValueError):
            raise ValueError("dx / dy / dz 必须是数字（米）") from None
        if not np.all(np.isfinite(d)) or float(np.linalg.norm(d)) > MAX_CART_STEP_M + 1e-9:
            raise ValueError(f"末端单次点动最多 {MAX_CART_STEP_M * 100:.0f} cm")
        # 从"当前目标"出发累加：连点三次 +1 cm 就是 +3 cm，不受臂还在路上的影响
        base_q = dict(self.tracker.goal)
        t0 = kin.fk(base_q)
        keep = kin.approach_axis(t0) if args.get("keep_orientation", True) else None
        target = t0[:3, 3] + d
        min_z = float((ctx.profile.extensions.get("m2") or {}).get("min_ee_z_m", DEFAULT_MIN_EE_Z_M))
        if d[2] < 0 and target[2] < min_z:
            raise ValueError(f"末端会低于桌面保护高度（{min_z * 1000:.0f} mm），没有执行")
        res = kin.solve_ik(base_q, target, keep_axis=keep, limits=_limits(ctx))
        self.last_ik = {**res.as_dict(), "delta_mm": [round(float(x) * 1000, 1) for x in d]}
        if not res.ok:
            raise ValueError(res.reason or "逆运动学没有解")
        self.tracker.set_goal({m: res.q[m] for m in kin.ARM_JOINTS})

    def _align(self, ctx: ControlContext) -> None:
        other = ctx.leader_q if self.arm == "follower" else ctx.follower_q
        if not other:
            raise ValueError("没有另一条臂的读数，不能对齐")
        self.tracker.set_goal(other)

    # ---------------- 每帧 ----------------
    def _advance(self, ctx: ControlContext) -> dict[str, float]:
        return self.tracker.step(ctx.dt)

    def _publish(self, ctx: ControlContext) -> None:
        tr = self.tracker
        ee_goal = kin.ee_position(tr.goal)
        ctx.telemetry_extra["m2"] = {
            "mode": self.name,
            "arm": self.arm,
            "goal": _strip(tr.goal),
            "setpoint": _strip(tr.pos),
            "moving": tr.moving,
            "remaining_deg": round(tr.max_remaining(), 2),
            "speed": round(tr.speed_scale, 2),
            "ee_goal": ee_goal,
            "ik": self.last_ik,
            "limit_hits": self.limit_hits,
        }


@register_mode
class FollowerJogMode(_JogBase):
    name = "follower_jog"
    label = "只动从臂"
    description = "主臂卸力；从臂用滑块、关节点动或末端点动（前后左右上下）控制，平滑限速"
    leader_torque = False
    arm = "follower"

    def step(self, ctx: ControlContext) -> dict[str, float] | None:
        out = self._advance(ctx)
        if ctx.tick % 3 == 0:
            self._publish(ctx)
        return out


@register_mode
class LeaderJogMode(_JogBase):
    name = "leader_jog"
    label = "只动主臂"
    description = "主臂上力矩，用滑块调或一键对齐到从臂（接管前用）；从臂保持不动"
    needs_leader = True
    leader_torque = True
    arm = "leader"
    default_speed = 0.3  # 主臂减速比低、保持力小，默认更慢

    def step(self, ctx: ControlContext) -> dict[str, float] | None:
        self._out = self._advance(ctx)
        if ctx.tick % 3 == 0:
            self._publish(ctx)
        return None  # 从臂保持

    def leader_target(self, ctx: ControlContext) -> dict[str, float] | None:
        return getattr(self, "_out", None)


@register_mode
class ReverseMirrorMode(_JogBase):
    name = "reverse_mirror"
    label = "反向镜像"
    description = "从臂由滑块 / 点动驱动，主臂上力矩跟随从臂实测（主臂会发热、占总线，别长时间开）"
    needs_leader = True
    leader_torque = True
    arm = "follower"

    def on_enter(self, ctx: ControlContext) -> None:
        super().on_enter(ctx)
        self.leader_tracker = SmoothTracker(ctx.leader_q or self._start(ctx), speed_scale=1.0)

    def on_resume(self, ctx: ControlContext) -> None:
        super().on_resume(ctx)
        self.leader_tracker.reset(ctx.leader_q or self._start(ctx))

    def step(self, ctx: ControlContext) -> dict[str, float] | None:
        out = self._advance(ctx)
        if ctx.tick % 3 == 0:
            self._publish(ctx)
        return out

    def leader_target(self, ctx: ControlContext) -> dict[str, float] | None:
        # 主臂跟从臂"实测"（不是目标），所以主臂看到的就是从臂真实到了哪；
        # 也过一层平滑：刚进入时主从差得多，主臂慢慢开过去
        self.leader_tracker.set_goal(ctx.follower_q)
        return self.leader_tracker.step(ctx.dt)

    def _publish(self, ctx: ControlContext) -> None:
        super()._publish(ctx)
        lt = getattr(self, "leader_tracker", None)
        if lt is not None:
            ctx.telemetry_extra["m2"]["leader_setpoint"] = _strip(lt.pos)


@register_mode
class FreezeMode(ControlMode):
    name = "freeze"
    label = "冻结"
    description = "主臂上力矩保持、从臂保持：调整场景时用"
    leader_torque = True
    requires_operator = False  # 两条臂都不会自己动
    module = "M2"

    def step(self, ctx: ControlContext) -> dict[str, float] | None:
        return None


@register_mode
class GoHomeMode(ControlMode):
    name = "go_home"
    label = "回安全位"
    description = "从臂慢速回到实测保存的安全位（先用“存当前位姿”保存一个）"
    module = "M2"

    @classmethod
    def check(cls, args: dict, ctx: ControlContext) -> None:
        pose = args.get("pose")
        if not isinstance(pose, dict) or not pose:
            raise ValueError("还没有保存安全位：先把从臂摆好，点“存当前位姿”")
        missing = [m for m in MOTORS if m not in pose]
        if missing:
            raise ValueError(f"安全位缺少关节：{', '.join(missing)}")
        lim = _limits(ctx)
        for m in MOTORS:
            v = pose[m]
            if not isinstance(v, int | float) or not math.isfinite(v):
                raise ValueError(f"安全位的 {m} 不是有限数字")
            lo, hi = lim.get(m, (-math.inf, math.inf))
            if not lo <= v <= hi:
                raise ValueError(f"安全位的 {m}={v:.1f} 超出限位 [{lo:.0f}, {hi:.0f}]，请重新保存")
        _speed(args, 0.25)

    def on_enter(self, ctx: ControlContext) -> None:
        self.pose = {m: float(self.args["pose"][m]) for m in MOTORS}
        self.pose_name = str(self.args.get("name", "安全位"))
        self.tracker = SmoothTracker(
            dict(ctx.last_sent or ctx.follower_q), speed_scale=_speed(self.args, 0.25)
        )
        self.tracker.set_goal(self.pose)
        self.arrived = False
        dist = self.tracker.max_remaining()
        ctx.emit("info", f"回到「{self.pose_name}」：最大关节距离 {dist:.0f}°")
        self._publish(ctx)

    def on_resume(self, ctx: ControlContext) -> None:
        self.tracker.reset(dict(ctx.last_sent or ctx.follower_q))
        self.tracker.set_goal(self.pose)
        self.arrived = False

    def command(self, name: str, args: dict, ctx: ControlContext) -> dict | None:
        if name == "speed":
            self.tracker.set_speed(_speed(args, self.tracker.speed_scale))
        elif name == "stop":
            self.tracker.stop()
        else:
            raise ValueError(f"「{self.label}」不支持 {name!r}")
        self._publish(ctx)
        return {"speed": self.tracker.speed_scale}

    def step(self, ctx: ControlContext) -> dict[str, float] | None:
        out = self.tracker.step(ctx.dt)
        if not self.arrived and not self.tracker.moving:
            err = max(abs(ctx.follower_q.get(f"{m}.pos", 0.0) - self.pose[m]) for m in MOTORS)
            if err < 3.0:
                self.arrived = True
                ctx.emit("info", f"已到达「{self.pose_name}」（最大误差 {err:.1f}°），原地保持")
        if ctx.tick % 3 == 0:
            self._publish(ctx)
        return out

    def _publish(self, ctx: ControlContext) -> None:
        ctx.telemetry_extra["m2"] = {
            "mode": self.name,
            "arm": "follower",
            "goal": _strip(self.tracker.goal),
            "setpoint": _strip(self.tracker.pos),
            "moving": self.tracker.moving,
            "remaining_deg": round(self.tracker.max_remaining(), 2),
            "speed": round(self.tracker.speed_scale, 2),
            "ee_goal": kin.ee_position(self.tracker.goal),
            "pose_name": self.pose_name,
            "arrived": self.arrived,
        }

    def on_exit(self, ctx: ControlContext) -> None:
        ctx.telemetry_extra.pop("m2", None)
