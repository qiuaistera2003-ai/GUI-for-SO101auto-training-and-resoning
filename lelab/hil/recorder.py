"""接管数据录制：在控制进程里把帧写成 LeRobotDataset v3，带 intervention 列。

格式和 `lerobot-rollout --strategy.type=dagger` 录出来的一致：
- observation.state / action：六个关节（度，夹爪 0–100），名字和 so101_follower 相同；
- observation.images.<相机名>：视频；
- intervention：bool (1,)，人工纠正的帧为 True（LeRobot DAggerStrategyConfig.extra_dataset_features）。
所以录完的数据集可以直接用 lerobot-edit-dataset 去掉 intervention 后和原示教集合并，再 lerobot-train。

写盘在后台线程里做（save_episode 要编码视频，可能好几秒），控制线程只往队列里放帧，
保证 30 Hz 控制循环不被卡住。队列里的操作严格按顺序执行：帧 → 保存 / 丢弃 → 帧 → … → 收尾。
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
STATE_NAMES = [f"{j}.pos" for j in JOINTS]
ROBOT_TYPE = "so101_follower"  # 和 LeLab 录制、lerobot-record 的 robot_type 一致，合并时才不冲突
INTERVENTION_FEATURE = {"intervention": {"dtype": "bool", "shape": (1,), "names": None}}
# 帧队列上限：两路 640×480 相机约 1.8 MB/帧，300 帧 ≈ 10 s 的积压。满了就丢帧并计数（宁可少录，不卡控制）
MAX_QUEUE = 300


def build_features(camera_shapes: dict[str, tuple[int, int]], *, use_video: bool = True) -> dict[str, dict]:
    from lerobot.utils.feature_utils import hw_to_dataset_features

    obs_hw: dict[str, Any] = dict.fromkeys(STATE_NAMES, float)
    for name, (h, w) in camera_shapes.items():
        obs_hw[name] = (int(h), int(w), 3)
    feats = {
        **hw_to_dataset_features(dict.fromkeys(STATE_NAMES, float), "action", use_video),
        **hw_to_dataset_features(obs_hw, "observation", use_video),
    }
    feats.update(INTERVENTION_FEATURE)
    return feats


class EpisodeRecorder:
    """一个接管会话对应一个数据集。线程：控制线程调 add/save/discard/close，写盘线程执行。"""

    def __init__(
        self,
        repo_id: str,
        root: Path,
        *,
        fps: int,
        camera_shapes: dict[str, tuple[int, int]],
        emit: Callable[[str, str], None],
        on_saved: Callable[[dict], None] | None = None,
        use_video: bool = True,
    ):
        self.repo_id = repo_id
        self.root = Path(root)
        self.fps = int(fps)
        self.camera_shapes = dict(camera_shapes)
        self.emit = emit
        self.on_saved = on_saved
        self.use_video = use_video
        # 特征表在写盘线程里第一次建数据集时才算（要 import LeRobot，首次可能要好几秒，不能卡控制线程）
        self.features: dict | None = None

        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True, name="hil-recorder")
        self._dataset = None
        self.error: str | None = None
        # 计数（控制线程读，写盘线程写；都是简单整数，读到旧值无妨）
        self.frames_in_buffer = 0  # 控制线程已放入、还没保存的帧
        self.frames_total = 0
        self.episodes_saved = 0
        self.dropped = 0
        self.saving = False
        self.closed = False
        self.finalized = False
        self._started = False

    # ------------------------------------------------------------ 控制线程
    def start(self) -> None:
        if not self._started:
            self._started = True
            self._thread.start()

    def add(
        self,
        state: dict[str, float],
        action: dict[str, float],
        images: dict[str, np.ndarray],
        *,
        intervention: bool,
        task: str,
    ) -> None:
        if self.closed or self.error:
            return
        if self._q.qsize() > MAX_QUEUE:
            self.dropped += 1
            return
        frame: dict[str, Any] = {
            "observation.state": np.array([float(state.get(k, 0.0)) for k in STATE_NAMES], dtype=np.float32),
            "action": np.array([float(action.get(k, 0.0)) for k in STATE_NAMES], dtype=np.float32),
            "intervention": np.array([bool(intervention)], dtype=bool),
            "task": task or "hil",
        }
        for name in self.camera_shapes:
            img = images.get(name)
            if img is None:
                h, w = self.camera_shapes[name]
                img = np.zeros((h, w, 3), dtype=np.uint8)
            frame[f"observation.images.{name}"] = img
        self.frames_in_buffer += 1
        self._q.put(("frame", frame))

    def save(self, meta: dict | None = None) -> bool:
        """把当前缓冲存成一条 episode。缓冲为空就什么也不做（返回 False）。"""
        if self.closed or self.frames_in_buffer == 0:
            return False
        n = self.frames_in_buffer
        self.frames_in_buffer = 0
        self._q.put(("save", {"frames": n, **(meta or {})}))
        return True

    def discard(self) -> int:
        n = self.frames_in_buffer
        self.frames_in_buffer = 0
        if n and not self.closed:
            self._q.put(("discard", n))
        return n

    def close(self, *, save_pending: bool) -> None:
        """结束会话：可选保存未完成的一段，然后 finalize（不 finalize 数据集就是坏的）。"""
        if self.closed:
            return
        if save_pending:
            self.save({"reason": "session_end"})
        else:
            self.discard()
        self.closed = True
        self._q.put(("finalize", None))

    def join(self, timeout: float | None = None) -> None:
        if self._started:
            self._thread.join(timeout)

    @property
    def backlog(self) -> int:
        return self._q.qsize()

    # ------------------------------------------------------------ 写盘线程
    def _ensure_dataset(self):
        if self._dataset is None:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            self.root.parent.mkdir(parents=True, exist_ok=True)
            self.features = build_features(self.camera_shapes, use_video=self.use_video)
            n_cam = max(1, len(self.camera_shapes))
            self._dataset = LeRobotDataset.create(
                self.repo_id,
                self.fps,
                root=self.root,
                robot_type=ROBOT_TYPE,
                features=self.features,
                use_videos=self.use_video,
                image_writer_threads=4 * n_cam,
            )
        return self._dataset

    def _run(self) -> None:
        while True:
            op, arg = self._q.get()
            try:
                if op == "frame":
                    if self.error is None:
                        self._ensure_dataset().add_frame(arg)
                elif op == "save":
                    if self.error is None:
                        self.saving = True
                        t0 = time.monotonic()
                        ds = self._ensure_dataset()
                        ds.save_episode(parallel_encoding=False)
                        self.episodes_saved = ds.num_episodes
                        self.frames_total = ds.num_frames
                        info = {
                            **arg,
                            "episode_index": ds.num_episodes - 1,
                            "save_s": round(time.monotonic() - t0, 2),
                        }
                        if self.on_saved:
                            self.on_saved(info)
                elif op == "discard":
                    if self._dataset is not None and self.error is None:
                        self._dataset.clear_episode_buffer(delete_images=True)
                elif op == "finalize":
                    if self._dataset is not None:
                        self._dataset.finalize()
                        self.finalized = True
                        self.emit(
                            "info",
                            f"数据集已收尾：{self.repo_id}（{self.episodes_saved} 条，{self.frames_total} 帧）",
                        )
                    else:
                        self.finalized = True
                    return
            except Exception as e:  # 写盘出错：停止录制，但不影响控制
                logger.exception("接管数据写盘出错")
                self.error = f"{type(e).__name__}: {e}"
                self.emit("error", f"录制写盘出错，后面的帧不再录：{self.error}")
                if op == "finalize":
                    return
            finally:
                self.saving = False

    def status(self) -> dict:
        return {
            "repo_id": self.repo_id,
            "root": str(self.root),
            "episodes": self.episodes_saved,
            "frames": self.frames_total,
            "buffer": self.frames_in_buffer,
            "backlog": self.backlog,
            "dropped": self.dropped,
            "saving": self.saving,
            "finalized": self.finalized,
            "error": self.error,
        }
