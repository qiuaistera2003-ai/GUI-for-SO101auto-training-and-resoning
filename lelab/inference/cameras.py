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


class MujocoCamera:
    """MuJoCo 仿真里的相机（mujoco 档案）。相机名对场景里的相机：front / top / overview / wrist。

    和真相机的 async_read 一样：后台线程按相机帧率渲染，read() 只拿最新一帧，不卡控制线程；
    最新一帧超过 1.5 s 没更新就报错（让上层暂停，而不是拿旧画面推理）。
    场景里没有这个名字的相机时用 front（并在日志里说一声），这样旧设置里的相机名也能跑。
    """

    # 比真相机宽一点：没有显卡的电脑上软件渲染一帧要 0.1–0.3 s
    MAX_AGE_S = 1.5

    def __init__(self, spec: CameraSpec):
        self.spec = spec
        self._last: np.ndarray | None = None
        self._last_t = 0.0
        self._error: str | None = None
        self._stop = None
        self._thread = None
        self.camera = spec.name

    def connect(self) -> None:
        import threading

        from ..sim.world import current_world

        world = current_world()
        if world is None:
            raise RuntimeError("没有正在运行的 MuJoCo 仿真（档案的 backend 不是 mujoco？）")
        try:
            world.resolve_camera(self.spec.name)
        except ValueError:
            logger.warning("仿真场景里没有相机 %s，改用 front", self.spec.name)
            self.camera = "front"
        self._world = world
        # 第一帧同步拿：渲染不了就在这里报错。也顺便按相机的分辨率建好渲染器
        # （只有比连接时预热的 640x480 还大才会新建，新建会让控制循环卡零点几秒）
        self._grab()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"mujoco-cam-{self.spec.name}")
        self._thread.start()

    def _grab(self) -> None:
        img = self._world.render(self.camera, self.spec.width, self.spec.height)
        if img.shape[0] != self.spec.height or img.shape[1] != self.spec.width:
            import cv2

            img = cv2.resize(img, (self.spec.width, self.spec.height), interpolation=cv2.INTER_AREA)
        self._last = img
        self._last_t = time.monotonic()

    def _loop(self) -> None:
        period = 1.0 / max(1, self.spec.fps)
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self._grab()
                self._error = None
            except Exception as e:
                self._error = str(e)
            self._stop.wait(max(0.0, period - (time.monotonic() - t0)))

    def set_joints(self, q: dict[str, float]) -> None:
        pass  # 画面来自物理仿真本身

    def read(self) -> np.ndarray:
        if self._last is None or time.monotonic() - self._last_t > self.MAX_AGE_S:
            raise RuntimeError(f"仿真相机 {self.spec.name} 没有新画面：{self._error or '渲染太慢'}")
        return self._last

    def disconnect(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def make_camera(spec: CameraSpec, backend: str):
    """模拟臂 / 假总线档案一律用模拟画面（即使设置里写了 opencv）；mujoco 档案用仿真相机；真机按设置来。"""
    if backend == "mujoco":
        return MujocoCamera(spec)
    if spec.source == "sim" or backend in ("sim", "fakebus"):
        return SimCamera(spec)
    return OpenCVCameraWrapper(spec)
