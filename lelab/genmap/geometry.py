"""坐标换算：画面（归一化 u, v ∈ [0, 1]，u 朝右、v 朝下）↔ 桌面（米）。

- 真机：用户在画面上点一个已知尺寸矩形（例如 A4 纸）的四个角 → 单应矩阵 H（画面 → 桌面）。
  桌面坐标系：第 1 个角是原点，1→2 是 x 轴，1→4 是 y 轴（单位米）。
- 仿真：俯视相机的位置、朝向、视场角都已知，直接算出精确的 H（桌面 z = 0 平面 → 画面），不用标定。
"""

from __future__ import annotations

import math

import numpy as np


def homography(src: list[list[float]], dst: list[list[float]]) -> np.ndarray:
    """最小二乘 DLT（带归一化），至少 4 对点。返回 3x3，dst ~ H @ src。"""
    s = np.asarray(src, dtype=float)
    d = np.asarray(dst, dtype=float)
    if s.shape != d.shape or s.ndim != 2 or s.shape[1] != 2 or len(s) < 4:
        raise ValueError("单应需要至少 4 对点")

    def norm_t(p: np.ndarray) -> np.ndarray:
        c = p.mean(axis=0)
        scale = math.sqrt(2) / max(np.sqrt(((p - c) ** 2).sum(axis=1)).mean(), 1e-12)
        return np.array([[scale, 0, -scale * c[0]], [0, scale, -scale * c[1]], [0, 0, 1]])

    ts, td = norm_t(s), norm_t(d)
    sh = (ts @ np.c_[s, np.ones(len(s))].T).T
    dh = (td @ np.c_[d, np.ones(len(d))].T).T
    rows = []
    for (x, y, _), (u, v, _) in zip(sh, dh, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, sv, vt = np.linalg.svd(np.asarray(rows))
    if sv[-2] < 1e-9:
        raise ValueError("四个点几乎在一条线上，算不出单应：请点矩形的四个角")
    h = vt[-1].reshape(3, 3)
    h = np.linalg.inv(td) @ h @ ts
    return h / h[2, 2]


def apply_h(h: np.ndarray | list, pts: list[list[float]] | np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    p = np.asarray(pts, dtype=float).reshape(-1, 2)
    q = (h @ np.c_[p, np.ones(len(p))].T).T
    return q[:, :2] / q[:, 2:3]


def rect_calibration(img_pts: list[list[float]], width_m: float, height_m: float) -> dict:
    """四点标定：img_pts 是矩形四个角在画面上的位置（归一化，顺序：原点 → 沿宽边 → 对角 → 沿高边）。"""
    if len(img_pts) != 4:
        raise ValueError("要点 4 个角")
    if width_m <= 0 or height_m <= 0:
        raise ValueError("矩形的宽、高要大于 0")
    table = [[0.0, 0.0], [width_m, 0.0], [width_m, height_m], [0.0, height_m]]
    h = homography(img_pts, table)
    hinv = np.linalg.inv(h)
    hinv /= hinv[2, 2]
    # 自检：四个角换过去再换回来
    back = apply_h(hinv, table)
    err = float(np.abs(back - np.asarray(img_pts)).max())
    if not math.isfinite(err) or err > 1e-3:
        raise ValueError("标定结果不稳定，请重新点四个角")
    return {
        "img_pts": [[round(float(u), 5), round(float(v), 5)] for u, v in img_pts],
        "rect_m": [width_m, height_m],
        "H": h.round(9).tolist(),
        "Hinv": hinv.round(9).tolist(),
    }


# ---------------------------------------------------------------- 仿真俯视相机
def camera_axes(pos, target) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """和 lelab/sim/scenes.look_at_xyaxes 一样的朝向：x 朝画面右，y 朝画面上，相机沿 -z 看。"""
    from ..sim.scenes import look_at_xyaxes

    ax = look_at_xyaxes(pos, target)
    x = np.asarray(ax[:3], dtype=float)
    y = np.asarray(ax[3:], dtype=float)
    z = np.cross(x, y)
    return x, y, z


def project_points(cam, pts_xyz, aspect: float) -> np.ndarray:
    """世界坐标（米）→ 归一化画面坐标。aspect = 宽 / 高（MuJoCo 的 fovy 是竖直视场角）。"""
    x, y, z = camera_axes(cam.pos, cam.target)
    p = np.asarray(pts_xyz, dtype=float).reshape(-1, 3) - np.asarray(cam.pos, dtype=float)
    xc, yc, zc = p @ x, p @ y, p @ z
    depth = -zc
    t = math.tan(math.radians(cam.fovy) / 2)
    u = 0.5 + (xc / depth) / (2 * t * aspect)
    v = 0.5 - (yc / depth) / (2 * t)
    return np.c_[u, v]


def sim_camera_calibration(camera: str = "top", aspect: float = 4 / 3, scene: str = "cube_pick") -> dict:
    """仿真相机的精确"标定"：桌面四个点投影到画面，反算单应（结果和 rect_calibration 同格式）。"""
    from ..sim.scenes import get_scene

    cam = next((c for c in get_scene(scene).cameras if c.name == camera), None)
    if cam is None:
        raise ValueError(f"仿真里没有固定相机 {camera!r}")
    table = [[0.05, -0.25], [0.45, -0.25], [0.45, 0.25], [0.05, 0.25]]
    img = project_points(cam, [[a, b, 0.0] for a, b in table], aspect)
    h = homography(img.tolist(), table)
    hinv = np.linalg.inv(h)
    hinv /= hinv[2, 2]
    return {
        "img_pts": None,
        "rect_m": None,
        "H": h.round(9).tolist(),
        "Hinv": hinv.round(9).tolist(),
        "exact": True,
        "camera": camera,
    }
