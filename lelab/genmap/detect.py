"""按颜色在画面里找物体（方块），给人工标注当"建议"。

做法很朴素：用户在一张图上点一下方块 → 取那一小块的颜色（HSV）→ 别的帧里找颜色接近的像素 →
去掉零碎噪点 → 取最大一团的中心。适合"纯色方块 + 颜色和桌面差别大"的场景；
光照变化大、桌上有同色物体、方块被夹爪挡住时会找错，所以页面上一律显示成"建议"，人确认后才算数。

只用 numpy + OpenCV（LeRobot 环境里本来就有 opencv-python），不加新依赖。
"""

from __future__ import annotations

import numpy as np


def decode_image(data: bytes) -> np.ndarray:
    """PNG / JPEG 字节 → RGB uint8。"""
    import cv2

    arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("图片解码失败")
    return arr[:, :, ::-1].copy()


def _hsv(img_rgb: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)  # H 0–179, S 0–255, V 0–255


def sample_color(img_rgb: np.ndarray, u: float, v: float, radius_frac: float = 0.012) -> list[float]:
    """取 (u, v) 周围一小块的 HSV 中位数。色相取环形平均（红色跨 0/180）。"""
    h, w = img_rgb.shape[:2]
    r = max(2, int(round(radius_frac * max(w, h))))
    cx, cy = int(round(u * (w - 1))), int(round(v * (h - 1)))
    patch = (
        _hsv(img_rgb[max(0, cy - r) : cy + r + 1, max(0, cx - r) : cx + r + 1]).reshape(-1, 3).astype(float)
    )
    if not len(patch):
        raise ValueError("取色位置在画面外")
    ang = patch[:, 0] / 180.0 * 2 * np.pi
    hue = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360) / 2.0
    return [round(float(hue), 1), float(np.median(patch[:, 1])), float(np.median(patch[:, 2]))]


def color_mask(
    img_rgb: np.ndarray, hsv_ref: list[float], tol_h: float = 12, min_s: float = 60, min_v: float = 40
):
    hsv = _hsv(img_rgb).astype(np.int16)
    dh = np.abs(hsv[:, :, 0] - int(round(hsv_ref[0])))
    dh = np.minimum(dh, 180 - dh)
    s_floor = max(min_s, 0.45 * hsv_ref[1])
    v_floor = max(min_v, 0.35 * hsv_ref[2])
    return ((dh <= tol_h) & (hsv[:, :, 1] >= s_floor) & (hsv[:, :, 2] >= v_floor)).astype(np.uint8)


def find_blob(
    img_rgb: np.ndarray,
    hsv_ref: list[float],
    *,
    tol_h: float = 12,
    min_area_frac: float = 0.0002,
    max_area_frac: float = 0.08,
    roi: list[float] | None = None,
) -> dict | None:
    """返回 {"u", "v", "area_frac", "score"}；没找到返回 None。roi = [u0, v0, u1, v1]（只在这块里找）。"""
    import cv2

    h, w = img_rgb.shape[:2]
    mask = color_mask(img_rgb, hsv_ref, tol_h=tol_h)
    if roi:
        u0, v0, u1, v1 = roi
        keep = np.zeros_like(mask)
        keep[int(v0 * h) : int(np.ceil(v1 * h)), int(u0 * w) : int(np.ceil(u1 * w))] = 1
        mask &= keep
    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    i = int(np.argmax(areas))
    frac = areas[i] / (w * h)
    if frac < min_area_frac or frac > max_area_frac:
        return None
    # 置信度：最大一团占全部同色像素的比例（桌上还有别的同色东西时会变低）
    score = float(areas[i] / areas.sum())
    cx, cy = cents[1 + i]
    return {
        "u": round(float(cx) / (w - 1), 5),
        "v": round(float(cy) / (h - 1), 5),
        "area_frac": round(float(frac), 5),
        "score": round(score, 3),
    }
