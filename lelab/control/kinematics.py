"""SO-101 正向 / 逆运动学（纯 numpy，不依赖 placo）。

为什么自己写：LeRobot 的 RobotKinematics 用 placo，而 placo 没有 Windows 的安装包（PyPI 上只有
macOS / Linux），机械臂又接在 Windows 上。SO-101 只有 5 个转动关节，几十行 numpy 就够用。
测试里会在装了 placo 的机器上逐点和 placo 对比（tests/test_platform_m2_kinematics.py）。

运动链直接抄自官方 URDF（frontend/public/so-101-urdf/urdf/so101_new_calib.urdf），
测试会检查这里的常数和 URDF 文件一致，URDF 改了测试会报错。

角度约定和 LeLab 三维视图一致（见 lelab/teleoperate.py 的 get_joint_positions_from_robot）：
LeRobot 读数（度，标定中点为 0）直接换成弧度就是 URDF 关节值；夹爪的 0–100 也按"度"换算，
正好落在 URDF 夹爪限位 [-10°, 100°] 内。方向是否和真机一致要在真机上确认（真机待测清单 B 节）。
"""

from __future__ import annotations

import math

import numpy as np

ARM_JOINTS: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")

# (关节名, xyz, rpy)：父连杆 → 子连杆的固定变换；之后绕本地 z 轴转 q（所有关节 axis 都是 0 0 1）
CHAIN: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("shoulder_pan", (0.0388353, -8.97657e-09, 0.0624), (3.14159, 4.18253e-17, -3.14159)),
    ("shoulder_lift", (-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),
    ("elbow_flex", (-0.11257, -0.028, 1.73763e-16), (-3.63608e-16, 8.74301e-16, 1.5708)),
    ("wrist_flex", (-0.1349, 0.0052, 3.62355e-17), (4.02456e-15, 8.67362e-16, -1.5708)),
    ("wrist_roll", (5.55112e-17, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159)),
)
# 末端坐标系 gripper_frame_link（LeRobot RobotKinematics 默认也用它），挂在 gripper_link 上
TOOL: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (-0.0079, -0.000218121, -0.0981274),
    (0.0, 3.14159, 0.0),
)
# URDF 限位（度），IK 用它和守卫限位取交集
URDF_LIMITS_DEG: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex": (-96.8, 96.8),
    "wrist_flex": (-95.0, 95.0),
    "wrist_roll": (-157.2, 162.8),
}


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    # URDF：R = Rz(yaw) · Ry(pitch) · Rx(roll)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _tf(xyz, rpy) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = _rpy(*rpy)
    t[:3, 3] = xyz
    return t


def _rz(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    t = np.eye(4)
    t[0, 0], t[0, 1], t[1, 0], t[1, 1] = c, -s, s, c
    return t


_FIXED = [_tf(xyz, rpy) for _, xyz, rpy in CHAIN]
_TOOL_TF = _tf(*TOOL)


def fk(q_deg: dict[str, float] | None) -> np.ndarray | None:
    """关节角（度，键可带或不带 .pos）→ 末端 gripper_frame_link 在 base_link 下的 4×4 位姿。"""
    if not q_deg:
        return None
    t = np.eye(4)
    for (name, _, _), fixed in zip(CHAIN, _FIXED, strict=True):
        v = q_deg.get(name, q_deg.get(f"{name}.pos"))
        if v is None or not math.isfinite(v):
            return None
        t = t @ fixed @ _rz(math.radians(float(v)))
    return t @ _TOOL_TF


def ee_position(q_deg: dict[str, float] | None) -> list[float] | None:
    """末端位置（米，base_link 坐标），给遥测用。"""
    t = fk(q_deg)
    if t is None:
        return None
    return [round(float(x), 4) for x in t[:3, 3]]


def approach_axis(t: np.ndarray) -> np.ndarray:
    """夹爪指向（gripper_frame_link 的 z 轴，在 base_link 下）。"""
    return t[:3, 2]


class IKResult:
    def __init__(self, q: dict[str, float], ok: bool, pos_err_mm: float, iters: int, reason: str = ""):
        self.q = q
        self.ok = ok
        self.pos_err_mm = pos_err_mm
        self.iters = iters
        self.reason = reason

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "pos_err_mm": round(self.pos_err_mm, 2),
            "iters": self.iters,
            "reason": self.reason,
        }


def solve_ik(
    q_start: dict[str, float],
    target_pos: np.ndarray,
    *,
    keep_axis: np.ndarray | None = None,
    limits: dict[str, tuple[float, float]] | None = None,
    joints: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"),
    tol_mm: float = 1.0,
    max_iters: int = 60,
    axis_weight: float = 0.05,
    max_joint_jump_deg: float = 25.0,
) -> IKResult:
    """阻尼最小二乘（Levenberg–Marquardt）数值逆运动学。

    目标：末端到达 target_pos（米）；给了 keep_axis 时尽量保持夹爪指向不变（权重较小，位置优先）。
    只动 joints 里的关节（默认不动手腕旋转），从 q_start 出发，结果夹在限位内。
    """
    lims = dict(URDF_LIMITS_DEG)
    if limits:
        for k, (lo, hi) in limits.items():
            if k in lims:
                lims[k] = (max(lims[k][0], lo), min(lims[k][1], hi))
    q = {m: float(q_start.get(m, q_start.get(f"{m}.pos", 0.0))) for m in ARM_JOINTS}
    q0 = dict(q)
    target = np.asarray(target_pos, dtype=float)

    def residual(qd: dict[str, float]) -> np.ndarray:
        t = fk(qd)
        e = (t[:3, 3] - target) * 1000.0  # 毫米
        if keep_axis is not None:
            # 指向偏差（无量纲，×100 后和毫米同一量级，再乘权重）
            e = np.concatenate([e, (approach_axis(t) - keep_axis) * 100.0 * axis_weight * 10.0])
        return e

    lam = 1e-2
    err = residual(q)
    it = 0
    for it in range(1, max_iters + 1):  # noqa: B007 - 循环结束后要用 it
        pos_err = float(np.linalg.norm(err[:3]))
        if pos_err < tol_mm:
            break
        jac = np.zeros((len(err), len(joints)))
        h = 1e-3  # 度
        for i, m in enumerate(joints):
            qp = dict(q)
            qp[m] += h
            jac[:, i] = (residual(qp) - err) / h
        jt = jac.T
        step = -np.linalg.solve(jt @ jac + lam * np.eye(len(joints)), jt @ err)
        # 每次迭代最多转 10°，避免一步跨到别的解
        scale = min(1.0, 10.0 / max(1e-9, float(np.max(np.abs(step)))))
        trial = dict(q)
        for i, m in enumerate(joints):
            lo, hi = lims.get(m, (-180.0, 180.0))
            trial[m] = float(min(max(trial[m] + float(step[i]) * scale, lo), hi))
        trial_err = residual(trial)
        if np.linalg.norm(trial_err) < np.linalg.norm(err):
            q, err = trial, trial_err
            lam = max(lam / 3.0, 1e-6)
        else:
            lam = min(lam * 5.0, 1e3)
    pos_err = float(np.linalg.norm(err[:3]))
    ok = pos_err < max(tol_mm * 2.0, 2.0)
    reason = "" if ok else "目标点够不到（超出工作空间或碰到关节限位）"
    # 小位移却要大幅转关节 = 靠近奇异位形（例如臂完全伸直），宁可拒绝也不要甩臂
    jump = max(abs(q[m] - q0[m]) for m in ARM_JOINTS)
    if ok and jump > max_joint_jump_deg:
        ok, reason = False, f"这一步要转 {jump:.0f}°，接近奇异位形，已拒绝（换个方向或先用关节滑块调整）"
    return IKResult(q, ok, pos_err, it, reason)
