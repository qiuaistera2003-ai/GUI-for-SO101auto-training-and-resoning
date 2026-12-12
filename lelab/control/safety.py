"""下发前安全守卫（照搬港大仓库 before_send() 的思路）。

每一帧目标在发给从臂之前都过一遍 SafetyGuard.filter()：
1. 非有限值（NaN / inf）→ 整帧丢弃，保持；
2. 关节限位 → 夹到 [lo, hi]；
3. 单步变化上限（相对上一帧实际下发值）→ 限速，大跳变被摊成多帧慢慢走；
4. 漏掉的关节 → 用上一帧下发值补齐（保持不动）。
观测新鲜度（读数失败、过期）在 process.py 里判断，因为它要触发暂停而不是改目标。

所有角度单位和 LeRobot 一致：五个关节是"度"，夹爪是 0–100。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

MOTORS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# 默认限位故意放得比较宽，只防"明显离谱"的目标；真机上要按标定后的实际行程收紧（见真机待测清单）。
DEFAULT_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-120.0, 120.0),
    "shoulder_lift": (-110.0, 110.0),
    "elbow_flex": (-110.0, 110.0),
    "wrist_flex": (-110.0, 110.0),
    "wrist_roll": (-170.0, 170.0),
    # 夹爪下限留 2：从臂夹爪如果扣到物理合拢位以下会一直顶着、发热
    "gripper": (2.0, 100.0),
}

# 30 Hz 下每帧最多 6° ≈ 180°/s；夹爪 0–100 量纲，每帧最多 8。
DEFAULT_MAX_STEP: dict[str, float] = {
    "shoulder_pan": 6.0,
    "shoulder_lift": 6.0,
    "elbow_flex": 6.0,
    "wrist_flex": 8.0,
    "wrist_roll": 10.0,
    "gripper": 8.0,
}


@dataclass
class SafetyConfig:
    joint_limits: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_JOINT_LIMITS))
    max_step: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MAX_STEP))

    @classmethod
    def from_dict(cls, d: dict | None) -> SafetyConfig:
        d = d or {}
        limits = dict(DEFAULT_JOINT_LIMITS)
        for k, v in (d.get("joint_limits") or {}).items():
            limits[k] = (float(v[0]), float(v[1]))
        steps = dict(DEFAULT_MAX_STEP)
        for k, v in (d.get("max_step") or {}).items():
            steps[k] = float(v)
        return cls(joint_limits=limits, max_step=steps)


@dataclass
class GuardResult:
    action: dict[str, float] | None  # None = 整帧作废，调用方应保持
    clamped_limit: list[str] = field(default_factory=list)
    clamped_step: list[str] = field(default_factory=list)
    rejected: str | None = None

    @property
    def flags(self) -> dict:
        return {
            "limit": self.clamped_limit,
            "step": self.clamped_step,
            "rejected": self.rejected,
        }


class SafetyGuard:
    def __init__(self, config: SafetyConfig, motors: tuple[str, ...] = MOTORS):
        self.config = config
        self.motors = motors

    def filter(
        self,
        target: dict[str, float],
        reference: dict[str, float],
    ) -> GuardResult:
        """target：模式想去的位置（键是 "<motor>.pos"）。
        reference：上一帧实际下发值；还没下发过就传当前实测值。
        """
        out: dict[str, float] = {}
        res = GuardResult(action=None)
        for m in self.motors:
            key = f"{m}.pos"
            ref = reference.get(key)
            if ref is None or not math.isfinite(ref):
                res.rejected = f"{m} 缺少参考位置"
                return res
            val = target.get(key, ref)
            try:
                val = float(val)
            except (TypeError, ValueError):
                res.rejected = f"{m} 目标不是数字"
                return res
            if not math.isfinite(val):
                res.rejected = f"{m} 目标是 NaN/inf"
                return res

            lo, hi = self.config.joint_limits.get(m, (-math.inf, math.inf))
            if val < lo or val > hi:
                val = min(max(val, lo), hi)
                res.clamped_limit.append(m)

            step = self.config.max_step.get(m)
            if step is not None and abs(val - ref) > step:
                val = ref + math.copysign(step, val - ref)
                res.clamped_step.append(m)
            out[key] = val
        res.action = out
        return res
