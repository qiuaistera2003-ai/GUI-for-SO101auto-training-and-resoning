"""推理用的相机：真相机走 LeRobot 的 OpenCVCamera；模拟臂档案用"模拟画面"。

相机只在推理模式里打开（进入推理时连接，退出时断开），不和别的功能抢。
每帧调用 read() 拿最新一帧（RGB，HxWx3 uint8），不阻塞控制循环。
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

from .settings import CameraSpec

logger = logging.getLogger(__name__)


class SimCamera:
    """按关节角画一个侧视的简笔机械臂（再加一个方块），让策略的"画面输入"有内容可看。"""

    def __init__(self, spec: CameraSpec):
        self.spec = spec
        self._q: dict[str, float] = {}
        self._bg = self._background(spec.height, spec.width, spec.name)

    @staticmethod
    def _background(h: int, w: int, name: str) -> np.ndarray:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        grad = np.linspace(40, 90, h, dtype=np.float32)[:, None]
        tint = (1.0, 1.1, 1.3) if name != "wrist" else (1.2, 1.0, 0.9)
        for c in range(3):
            img[:, :, c] = np.clip(grad * tint[c], 0, 255).astype(np.uint8)
        img[int(h * 0.8) :, :, :] = (70, 60, 50)  # 桌面
        return img

    def connect(self) -> None:
        pass

    def set_joints(self, q: dict[str, float]) -> None:
        self._q = q

    def read(self) -> np.ndarray:
        import cv2

        h, w = self.spec.height, self.spec.width
        img = self._bg.copy()
        q = self._q
        deg = math.radians
        base = (int(w * 0.35 + q.get("shoulder_pan.pos", 0.0) / 120.0 * w * 0.25), int(h * 0.8))
        seg = [h * 0.32, h * 0.28, h * 0.14]
        a1 = deg(90.0 - q.get("shoulder_lift.pos", 0.0))
        a2 = a1 - deg(90.0 - q.get("elbow_flex.pos", 0.0))
        a3 = a2 - deg(q.get("wrist_flex.pos", 0.0) - 40.0)
        pts = [base]
        for length, ang in zip(seg, (a1, a2, a3), strict=True):
            x, y = pts[-1]
            pts.append((int(x + length * math.cos(ang)), int(y - length * math.sin(ang))))
        for p0, p1 in zip(pts[:-1], pts[1:], strict=True):
            cv2.line(img, p0, p1, (230, 200, 60), max(2, w // 80))
        tip = pts[-1]
        g = q.get("gripper.pos", 0.0) / 100.0 * h * 0.08 + 2
        cv2.line(img, (tip[0] - int(g), tip[1]), (tip[0] + int(g), tip[1]), (240, 240, 240), 2)
        cv2.rectangle(img, (int(w * 0.62), int(h * 0.72)), (int(w * 0.7), int(h * 0.8)), (200, 60, 60), -1)
        cv2.putText(img, self.spec.name, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        return img

    def disconnect(self) -> None:
        pass


class OpenCVCameraWrapper:
    def __init__(self, spec: CameraSpec):
        from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

        idx: int | str = spec.index_or_path
        if isinstance(idx, str) and idx.strip().isdigit():
            idx = int(idx)
        kwargs = {"index_or_path": idx, "fps": spec.fps, "width": spec.width, "height": spec.height}
        if spec.fourcc:
            kwargs["fourcc"] = spec.fourcc
        self.spec = spec
        self.cam = OpenCVCamera(OpenCVCameraConfig(**kwargs))
        self._last: np.ndarray | None = None
        self._last_t = 0.0

    def connect(self) -> None:
        self.cam.connect()

    def set_joints(self, q: dict[str, float]) -> None:
        pass

    def read(self) -> np.ndarray:
        try:
            frame = self.cam.read_latest(max_age_ms=500)
            self._last = frame
            self._last_t = time.monotonic()
            return frame
        except Exception:
            # 偶发读不到：最多用 0.5 s 内的上一帧，再久就报错（让上层暂停，而不是拿旧画面推理）
            if self._last is not None and time.monotonic() - self._last_t < 0.5:
                return self._last
            raise

    def disconnect(self) -> None:
        try:
            self.cam.disconnect()
        except Exception as e:  # pragma: no cover
            logger.warning("相机 %s 断开出错：%s", self.spec.name, e)


def make_camera(spec: CameraSpec, backend: str):
    """模拟臂 / 假总线档案一律用模拟画面（即使设置里写了 opencv），真机档案按设置来。"""
    if spec.source == "sim" or backend in ("sim", "fakebus"):
        return SimCamera(spec)
    return OpenCVCameraWrapper(spec)
