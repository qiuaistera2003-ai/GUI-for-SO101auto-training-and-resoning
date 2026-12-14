"""平滑轨迹：把"目标突然变了"变成"关节以有限速度、有限加速度过去"。

M2 的所有"会自己动"的模式（只动从臂、只动主臂、反向镜像里主臂的跟随、回安全位、镜像的软启动）
都用它生成每帧的设定值，所以切模式、拖滑块、点按钮都不会让臂猛冲。
安全守卫（safety.py）仍然在最后兜底；这里的速度上限比守卫的每帧限速低得多。

每个关节独立做梯形速度规划（加速 → 匀速 → 减速），每帧根据剩余距离算"刚好能停住"的速度。
"""

from __future__ import annotations

import math

from .safety import MOTORS

# 默认速度上限（度/秒；夹爪按 0–100/秒），对应界面上"速度 100%"
DEFAULT_MAX_VEL: dict[str, float] = {
    "shoulder_pan": 60.0,
    "shoulder_lift": 60.0,
    "elbow_flex": 60.0,
    "wrist_flex": 90.0,
    "wrist_roll": 120.0,
    "gripper": 100.0,
}
# 加速度（度/秒²）：约 0.3 s 加到全速
DEFAULT_MAX_ACC: dict[str, float] = {k: v * 3.0 for k, v in DEFAULT_MAX_VEL.items()}


class SmoothTracker:
    def __init__(
        self,
        start: dict[str, float],
        *,
        motors: tuple[str, ...] = MOTORS,
        max_vel: dict[str, float] | None = None,
        max_acc: dict[str, float] | None = None,
        speed_scale: float = 0.5,
    ):
        self.motors = motors
        self.pos = {m: float(_get(start, m)) for m in motors}
        self.vel = dict.fromkeys(motors, 0.0)
        self.goal = dict(self.pos)
        self.max_vel = dict(max_vel or DEFAULT_MAX_VEL)
        self.max_acc = dict(max_acc or DEFAULT_MAX_ACC)
        self.speed_scale = speed_scale

    # ---------- 设定 ----------
    def set_speed(self, scale: float) -> float:
        self.speed_scale = min(max(float(scale), 0.05), 1.0)
        return self.speed_scale

    def set_goal(self, goal: dict[str, float]) -> None:
        for k, v in goal.items():
            m = k.removesuffix(".pos")
            if m in self.goal and v is not None and math.isfinite(float(v)):
                self.goal[m] = float(v)

    def nudge(self, motor: str, delta: float) -> None:
        if motor in self.goal:
            self.goal[motor] += float(delta)

    def stop(self) -> None:
        """尽快平稳停下：目标改成"按当前速度减速到 0 时停下的位置"。"""
        for m in self.motors:
            v, a = self.vel[m], self._acc(m)
            self.goal[m] = self.pos[m] + math.copysign(v * v / (2 * a), v) if a > 0 else self.pos[m]

    def reset(self, pos: dict[str, float]) -> None:
        """从实测位置重新开始（暂停恢复、切模式时用），速度清零。"""
        for m in self.motors:
            self.pos[m] = float(_get(pos, m, self.pos[m]))
            self.vel[m] = 0.0
        self.goal = dict(self.pos)

    def clamp_goal(self, limits: dict[str, tuple[float, float]]) -> list[str]:
        hit = []
        for m in self.motors:
            lo, hi = limits.get(m, (-math.inf, math.inf))
            g = min(max(self.goal[m], lo), hi)
            if g != self.goal[m]:
                hit.append(m)
                self.goal[m] = g
        return hit

    # ---------- 每帧 ----------
    def _vmax(self, m: str) -> float:
        return self.max_vel.get(m, 60.0) * self.speed_scale

    def _acc(self, m: str) -> float:
        return self.max_acc.get(m, 180.0) * max(self.speed_scale, 0.3)

    def step(self, dt: float) -> dict[str, float]:
        dt = min(max(dt, 1e-4), 0.1)
        for m in self.motors:
            x, v, g = self.pos[m], self.vel[m], self.goal[m]
            d = g - x
            a, vmax = self._acc(m), self._vmax(m)
            # 剩余距离下"还能停住"的最大速度（离散时间版的 v² = 2·a·|d|，按帧减速刚好停在目标上）
            h = a * dt / 2.0
            v_stop = -h + math.sqrt(h * h + 2.0 * a * abs(d))
            v_des = math.copysign(min(vmax, v_stop), d)
            dv = max(-a * dt, min(a * dt, v_des - v))
            v += dv
            step = v * dt
            if abs(step) >= abs(d) or (abs(d) < 1e-3 and abs(v) < a * dt):
                x, v = g, 0.0
            else:
                x += step
            self.pos[m], self.vel[m] = x, v
        return {f"{m}.pos": self.pos[m] for m in self.motors}

    @property
    def moving(self) -> bool:
        return any(abs(self.vel[m]) > 1e-3 or abs(self.goal[m] - self.pos[m]) > 1e-3 for m in self.motors)

    def max_remaining(self) -> float:
        return max(abs(self.goal[m] - self.pos[m]) for m in self.motors)


def _get(d: dict[str, float], m: str, default: float = 0.0) -> float:
    v = d.get(m, d.get(f"{m}.pos"))
    return default if v is None else float(v)
