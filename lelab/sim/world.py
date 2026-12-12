"""MuJoCo 仿真世界：一个场景、一份物理状态、一个渲染线程。

谁在用它（都在控制进程里，同一个进程）：
- 控制线程：MujocoSO101Follower 每帧读关节、写目标（lelab/control/mujoco_arm.py），顺便把物理追到当前时间；
- 推理线程：推理相机（lelab/inference/cameras.py 的 MujocoCamera）要画面；
- 服务器转来的"给我一帧"命令（控制台的仿真画面）。

物理按墙上时钟"惰性"推进：每次读写时补算到现在（timestep 5 ms，30 Hz 下每帧约 7 步），
不需要单独的物理线程；控制进程卡住时物理也停（不会在没人看着的时候自己跑）。
所有对 MjData 的读写都在 self.lock 里。

OpenGL 上下文和线程绑定，所以渲染统一交给一个专门的线程（_RenderWorker），别的线程排队要图。

单位约定和平台其它部分一致：LeRobot 读数是"度，标定中点为 0"，直接换成弧度就是 MJCF 关节角；
夹爪 0–100 也按度换算（和 M2 三维视图、运动学一致），超出关节行程的部分夹到行程里。
"""

from __future__ import annotations

import contextlib
import logging
import math
import queue
import random
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from . import require_mujoco
from .scenes import (
    CAMERA_ALIASES,
    CUBE_HALF,
    CUBE_SPAWN_X,
    CUBE_SPAWN_Y,
    TARGET_CENTER,
    TARGET_RADIUS,
    get_scene,
    load_assets,
    scene_xml,
)

logger = logging.getLogger(__name__)

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# 起始姿态（和模拟臂 sim_arm.HOME_POSE 一样：立着、略前倾）
HOME_POSE = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -20.0,
    "elbow_flex": 30.0,
    "wrist_flex": 40.0,
    "wrist_roll": 0.0,
    "gripper": 10.0,
}
MAX_CATCHUP_S = 0.25  # 落后墙上时钟超过这么多就不补了（比如电脑休眠后），直接对齐
LIFT_HEIGHT = 0.03  # 方块底面离桌面 > 3 cm 算"抓起来了"

_CURRENT: MujocoWorld | None = None
_CURRENT_LOCK = threading.Lock()


def current_world() -> MujocoWorld | None:
    """当前控制进程里的仿真世界（没有连接 mujoco 档案时是 None）。"""
    return _CURRENT


def set_current_world(world: MujocoWorld | None) -> None:
    global _CURRENT
    with _CURRENT_LOCK:
        _CURRENT = world


class SimRenderError(RuntimeError):
    pass


def _fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """从大一点的渲染结果裁成目标宽高比（居中），再缩放到 w x h。"""
    import cv2

    ih, iw = img.shape[:2]
    if iw * h > ih * w:  # 原图更宽：裁左右
        cw = int(round(ih * w / h))
        x0 = (iw - cw) // 2
        img = img[:, x0 : x0 + cw]
    elif iw * h < ih * w:  # 原图更高：裁上下
        ch = int(round(iw * h / w))
        y0 = (ih - ch) // 2
        img = img[y0 : y0 + ch]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


class _RenderWorker:
    """专门的渲染线程：持有 OpenGL 上下文和各尺寸的 mujoco.Renderer。"""

    def __init__(self, world: MujocoWorld):
        self.world = world
        self.q: queue.Queue = queue.Queue()
        self.thread: threading.Thread | None = None
        self.init_error: str | None = None

    def _ensure(self) -> None:
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self._run, daemon=True, name="mujoco-render")
            self.thread.start()

    def render(
        self,
        camera: str,
        width: int,
        height: int,
        timeout_s: float = 5.0,
        exact: bool = False,
        hide_cube: bool = False,
    ) -> np.ndarray:
        if self.init_error:
            raise SimRenderError(self.init_error)
        self._ensure()
        slot: dict[str, Any] = {"ev": threading.Event(), "hide_cube": hide_cube}
        self.q.put((camera, width, height, exact, slot))
        if not slot["ev"].wait(timeout_s):
            raise SimRenderError(f"渲染超时（{timeout_s:.0f} s）")
        if "error" in slot:
            raise SimRenderError(slot["error"])
        return slot["img"]

    def _run(self) -> None:
        mujoco = require_mujoco()
        renderers: dict[tuple[int, int], Any] = {}
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                camera, w, h, exact, slot = item
                try:
                    r, size = self._pick(renderers, w, h, exact)
                    if r is None:
                        # 新建渲染器（OpenGL 上下文）时会占住 Python 的 GIL 约 0.1–0.3 s，控制循环会卡一下；
                        # 所以连接时先建好 640x480（warmup），小于它的尺寸都从它缩放，不再新建
                        r = mujoco.Renderer(self.world.model, h, w)
                        renderers[(w, h)] = r
                        size = (w, h)
                    with self.world.lock:
                        hidden = self.world._hide_cube_rgba() if slot.get("hide_cube") else None
                        try:
                            r.update_scene(self.world.data, camera=camera)
                        finally:
                            if hidden is not None:
                                self.world.model.geom_rgba[hidden[0]] = hidden[1]
                    img = r.render()
                    slot["img"] = _fit(img, w, h) if size != (w, h) else img.copy()
                except Exception as e:
                    msg = f"MuJoCo 渲染失败：{type(e).__name__}: {e}"
                    if not renderers:
                        # 连第一个渲染器都建不起来：多半是没有 OpenGL（远程桌面、无显卡驱动的服务器）
                        self.init_error = msg + "（物理仿真不受影响，只是没有画面）"
                        msg = self.init_error
                    slot["error"] = msg
                finally:
                    slot["ev"].set()
        finally:
            for r in renderers.values():
                with contextlib.suppress(Exception):
                    r.close()

    @staticmethod
    def _pick(renderers: dict, w: int, h: int, exact: bool = False):
        if (w, h) in renderers:
            return renderers[(w, h)], (w, h)
        if exact:
            return None, None
        for (rw, rh), r in sorted(renderers.items(), key=lambda kv: kv[0][0] * kv[0][1]):
            if rw >= w and rh >= h:
                return r, (rw, rh)
        return None, None

    def close(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            self.q.put(None)
            self.thread.join(timeout=2.0)


class MujocoWorld:
    def __init__(
        self,
        scene: str = "cube_pick",
        *,
        seed: int | None = None,
        randomize: bool = True,
        start_pose: dict[str, float] | None = None,
        realtime: bool = True,
    ):
        mujoco = require_mujoco()
        self.mj = mujoco
        self.scene = get_scene(scene)
        self.model = mujoco.MjModel.from_xml_string(scene_xml(self.scene), load_assets())
        self.data = mujoco.MjData(self.model)
        self.lock = threading.RLock()
        self.realtime = realtime
        self.randomize = randomize
        self._rng = random.Random(seed)

        m = self.model
        self._qadr = {j: int(m.jnt_qposadr[m.joint(j).id]) for j in MOTORS}
        self._dadr = {j: int(m.jnt_dofadr[m.joint(j).id]) for j in MOTORS}
        self._act = {j: m.actuator(j).id for j in MOTORS}
        self._range = {j: tuple(float(v) for v in m.jnt_range[m.joint(j).id]) for j in MOTORS}
        self._ctrlrange = {j: tuple(float(v) for v in m.actuator_ctrlrange[self._act[j]]) for j in MOTORS}
        self._gain0 = m.actuator_gainprm.copy()
        self._bias0 = m.actuator_biasprm.copy()
        self.torque = True

        self._cube_qadr = None
        self._cube_dadr = None
        if self.scene.cube:
            jid = m.joint("cube_free").id
            self._cube_qadr = int(m.jnt_qposadr[jid])
            self._cube_dadr = int(m.jnt_dofadr[jid])
        self.cameras = [m.camera(i).name for i in range(m.ncam)]

        pose = dict(HOME_POSE)
        pose.update(start_pose or {})
        for j in MOTORS:
            q = self._deg_to_q(j, pose[j])
            self.data.qpos[self._qadr[j]] = q
            self.data.ctrl[self._act[j]] = q

        self.episode = 0
        self.successes = 0
        self._episode_t0 = 0.0
        self._success = False
        self._max_lift = 0.0
        self.last_reset: dict = {}
        # 泛化热力图（lelab/genmap）：每回合记下方块起始位置、谁在开（人 / 策略）、成没成功。
        # 回合结束（下一次重置 / 断开）时交给 on_episode_end（控制进程里写进 JSONL）。
        self.uid = f"{int(time.time())}-{random.randrange(16**4):04x}"
        self.on_episode_end: Callable[[dict], None] | None = None
        self.finished_episodes: list[dict] = []
        self._ep_start: dict | None = None
        self._drive: dict[str, float] = {}
        self._drive_label: str | None = None
        self._last_driver: str | None = None
        self._success_by: str | None = None
        self.reset_objects(seed=seed)

        self._wall0: float | None = None
        self._sim0 = 0.0
        self.steps = 0
        self._render = _RenderWorker(self)

    # ------------------------------------------------------------ 单位换算
    def _deg_to_q(self, joint: str, deg: float) -> float:
        lo, hi = self._range[joint]
        return min(hi, max(lo, math.radians(float(deg))))

    # ------------------------------------------------------------ 物理推进
    def advance(self) -> None:
        """把物理补算到当前墙上时间（realtime=False 时什么都不做，测试里用 step_n 手动推进）。"""
        if not self.realtime:
            return
        now = time.monotonic()
        with self.lock:
            if self._wall0 is None:
                self._wall0, self._sim0 = now, float(self.data.time)
                return
            target = self._sim0 + (now - self._wall0)
            if target - self.data.time > MAX_CATCHUP_S:
                # 落后太多（卡顿 / 休眠）：只补一小段，然后重新对齐，不"快进"
                self._step_until(self.data.time + 1.0 / 30.0)
                self._wall0, self._sim0 = now, float(self.data.time)
                return
            self._step_until(target)

    def _step_until(self, t: float) -> None:
        dt = self.model.opt.timestep
        while self.data.time + 0.5 * dt < t:
            self.mj.mj_step(self.model, self.data)
            self.steps += 1
        self._update_task()

    def step_n(self, n: int) -> None:
        with self.lock:
            for _ in range(n):
                self.mj.mj_step(self.model, self.data)
            self.steps += n
            self._update_task()

    def step_seconds(self, seconds: float) -> None:
        self.step_n(max(1, int(round(seconds / self.model.opt.timestep))))

    # ------------------------------------------------------------ 机械臂
    def read_arm(self) -> dict[str, float]:
        """关节角（度），键名 "<motor>.pos"，和 LeRobot get_observation() 一样。"""
        self.advance()
        with self.lock:
            return {f"{j}.pos": math.degrees(float(self.data.qpos[self._qadr[j]])) for j in MOTORS}

    def set_arm_goal(self, action: dict[str, float]) -> dict[str, float]:
        self.advance()
        sent: dict[str, float] = {}
        with self.lock:
            for k, v in action.items():
                j = k.removesuffix(".pos")
                if j not in self._act:
                    continue
                lo, hi = self._ctrlrange[j]
                self.data.ctrl[self._act[j]] = min(hi, max(lo, math.radians(float(v))))
                sent[k] = float(v)
        return sent

    def set_torque(self, enabled: bool) -> None:
        """卸力 = 把位置伺服的增益清零（臂会在重力下掉，和真机一样）；上力矩前先把目标写成当前位置。"""
        self.advance()
        with self.lock:
            for j in MOTORS:
                a = self._act[j]
                if enabled:
                    self.model.actuator_gainprm[a] = self._gain0[a]
                    self.model.actuator_biasprm[a] = self._bias0[a]
                    self.data.ctrl[a] = self.data.qpos[self._qadr[j]]
                else:
                    self.model.actuator_gainprm[a, 0] = 0.0
                    self.model.actuator_biasprm[a, 1] = 0.0
                    self.model.actuator_biasprm[a, 2] = 0.0
            self.torque = enabled

    # ------------------------------------------------------------ 场景 / 任务
    def reset_objects(
        self,
        *,
        seed: int | None = None,
        randomize: bool | None = None,
        at: tuple[float, float] | None = None,
    ) -> dict:
        """只重置物体（方块），不动机械臂：和现实一样，臂要靠"回安全位"自己走回去，不会瞬移。

        at = (x, y)：方块放在指定位置（米，泛化热力图上"点哪放哪"），不随机。
        """
        rnd = self.randomize if randomize is None else randomize
        if seed is not None:
            self._rng = random.Random(seed)
        with self.lock:
            self._finish_episode()
            info: dict[str, Any] = {"episode": self.episode + 1}
            yaw = 0.0
            if self._cube_qadr is not None:
                if at is not None:
                    x, y = float(at[0]), float(at[1])
                    if not (abs(x) <= 0.6 and abs(y) <= 0.6):
                        raise ValueError(f"方块位置 ({x:.2f}, {y:.2f}) m 超出桌面")
                elif rnd:
                    x = self._rng.uniform(*CUBE_SPAWN_X)
                    y = self._rng.uniform(*CUBE_SPAWN_Y)
                    yaw = self._rng.uniform(-math.pi / 4, math.pi / 4)
                else:
                    x, y, yaw = sum(CUBE_SPAWN_X) / 2, sum(CUBE_SPAWN_Y) / 2, 0.0
                self.place_cube(x, y, yaw=yaw)
                info["cube"] = [round(x, 4), round(y, 4)]
            self.episode += 1
            self._episode_t0 = float(self.data.time)
            self._success = False
            self._max_lift = 0.0
            self.mj.mj_forward(self.model, self.data)
            self.last_reset = info
            self._ep_start = {
                "episode": self.episode,
                "cube": info.get("cube"),
                "yaw_deg": round(math.degrees(yaw), 1),
                "t0": time.time(),
                "sim_t0": float(self.data.time),
            }
            self._drive = {}
            self._drive_label = None
            self._last_driver = None
            self._success_by = None
            return info

    # ------------------------------------------------------------ 回合记录（泛化热力图）
    def note_driver(self, driver: str, dt: float, label: str | None = None) -> None:
        """控制线程每帧调用：这一帧从臂是谁在开（"human" 遥操作 / 纠正，"policy" 策略）。"""
        with self.lock:
            self._drive[driver] = self._drive.get(driver, 0.0) + max(0.0, float(dt))
            self._last_driver = driver
            if label and driver == "policy":
                self._drive_label = label

    def _finish_episode(self) -> dict | None:
        """当前回合收尾：只有真的有人 / 策略开过（> 0.5 s）才记，光点"新回合"不算。"""
        st = self._ep_start
        self._ep_start = None
        if st is None or st.get("cube") is None:
            return None
        if sum(self._drive.values()) < 0.5:
            return None
        rec = {
            "uid": f"{self.uid}-{st['episode']}",
            "scene": self.scene.name,
            "episode": st["episode"],
            "cube": st["cube"],
            "yaw_deg": st["yaw_deg"],
            "success": self._success,
            "success_by": self._success_by,
            "max_lift_mm": round(self._max_lift * 1000.0, 1),
            "duration_s": round(float(self.data.time) - st["sim_t0"], 2),
            "drive_s": {k: round(v, 2) for k, v in self._drive.items()},
            "policy": self._drive_label,
            "t0": st["t0"],
            "t1": time.time(),
        }
        self.finished_episodes.append(rec)
        del self.finished_episodes[:-200]
        if self.on_episode_end is not None:
            try:
                self.on_episode_end(rec)
            except Exception as e:  # 记不下来不影响仿真
                logger.warning("回合记录写入失败：%s", e)
        return rec

    def place_cube(self, x: float, y: float, z: float | None = None, yaw: float = 0.0) -> None:
        if self._cube_qadr is None:
            raise ValueError("这个场景没有方块")
        with self.lock:
            a = self._cube_qadr
            self.data.qpos[a : a + 3] = (x, y, CUBE_HALF if z is None else z)
            self.data.qpos[a + 3 : a + 7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
            d = self._cube_dadr
            self.data.qvel[d : d + 6] = 0.0
            self.mj.mj_forward(self.model, self.data)

    def cube_pos(self) -> tuple[float, float, float] | None:
        if self._cube_qadr is None:
            return None
        a = self._cube_qadr
        return tuple(float(v) for v in self.data.qpos[a : a + 3])  # type: ignore[return-value]

    def _update_task(self) -> None:
        p = self.cube_pos()
        if p is None:
            return
        self._max_lift = max(self._max_lift, p[2] - CUBE_HALF)
        d = self._cube_dadr
        speed = float(np.linalg.norm(self.data.qvel[d : d + 3]))
        in_zone = math.hypot(p[0] - TARGET_CENTER[0], p[1] - TARGET_CENTER[1]) < TARGET_RADIUS
        resting = p[2] < CUBE_HALF + 0.004 and speed < 0.02
        if in_zone and resting and not self._success:
            self._success = True
            self.successes += 1
            self._success_by = self._last_driver

    def status(self) -> dict:
        with self.lock:
            st: dict[str, Any] = {
                "scene": self.scene.name,
                "title": self.scene.title,
                "task": self.scene.task,
                "t": round(float(self.data.time), 3),
                "episode": self.episode,
                "episode_t": round(float(self.data.time) - self._episode_t0, 2),
                "successes": self.successes,
                "torque": self.torque,
                "drive_s": {k: round(v, 1) for k, v in self._drive.items()},
                "cameras": [*self.cameras],
            }
            p = self.cube_pos()
            if p is not None:
                st["cube"] = [round(v, 4) for v in p]
                st["in_zone"] = math.hypot(p[0] - TARGET_CENTER[0], p[1] - TARGET_CENTER[1]) < TARGET_RADIUS
                st["lifted"] = p[2] - CUBE_HALF > LIFT_HEIGHT
                st["max_lift_mm"] = round(self._max_lift * 1000.0, 1)
                st["success"] = self._success
            return st

    # ------------------------------------------------------------ 渲染
    def resolve_camera(self, name: str) -> str:
        cam = CAMERA_ALIASES.get(name, name)
        if cam not in self.cameras:
            raise ValueError(f"场景里没有相机 {name!r}（有：{', '.join(self.cameras)}，wrist = wrist_cam）")
        return cam

    def _hide_cube_rgba(self):
        """只在"拍这一帧"时把方块画成透明（不动物理）；返回 (geom id, 原颜色) 用来恢复。"""
        if self._cube_qadr is None:
            return None
        gid = self.model.geom("cube").id
        old = self.model.geom_rgba[gid].copy()
        self.model.geom_rgba[gid, 3] = 0.0
        return gid, old

    def render(
        self, camera: str = "overview", width: int = 640, height: int = 480, hide_cube: bool = False
    ) -> np.ndarray:
        """RGB，HxWx3 uint8。任何线程都能调（实际渲染在渲染线程里）。

        hide_cube=True：这一帧不画方块（泛化热力图的底图用，免得底图里留着一个旧位置的方块）。
        """
        cam = self.resolve_camera(camera)
        g = self.model.vis.global_
        width = max(16, min(int(width), int(g.offwidth)))
        height = max(16, min(int(height), int(g.offheight)))
        return self._render.render(cam, width, height, hide_cube=hide_cube)

    def warmup(self, width: int = 640, height: int = 480) -> str | None:
        """连接时（控制循环开始前）先建好这个尺寸的渲染器。返回错误信息（渲染不了时），None = 正常。"""
        try:
            cam = self.resolve_camera(self.cameras[0] if self.cameras else "front")
            self._render.render(cam, width, height, exact=True)
            return None
        except SimRenderError as e:
            return str(e)

    def render_jpeg(
        self,
        camera: str = "overview",
        width: int = 640,
        height: int = 480,
        quality: int = 80,
        hide_cube: bool = False,
    ) -> bytes:
        img = self.render(camera, width, height, hide_cube=hide_cube)
        try:
            import cv2

            ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            if not ok:
                raise SimRenderError("JPEG 编码失败")
            return buf.tobytes()
        except ImportError:  # pragma: no cover - LeRobot 环境里总有 cv2
            import io

            from PIL import Image

            b = io.BytesIO()
            Image.fromarray(img).save(b, format="JPEG", quality=int(quality))
            return b.getvalue()

    def close(self) -> None:
        with self.lock:
            self._finish_episode()
        self._render.close()
        if current_world() is self:
            set_current_world(None)
