"""把平台的控制循环"伪装"成一个 LeRobot Robot，好让 LeRobot 自己的 build_rollout_context
原样建出推理上下文（检查点加载、特征对齐、处理器、sync / rtc / remote 引擎、远程准入校验）。

- 观测：控制循环每帧把从臂实测关节角和相机画面写进 FeedSlot，LeRobot 读到的就是它；
- 动作：LeRobot 调 send_action 时不直接下发，而是写回 FeedSlot 交给控制循环，
  由平台的安全守卫过滤后再发给真正的从臂。
名字用 "so101_follower"：和真机 SO101 一致，策略按 robot_type 取条件时不会错。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot

from .settings import STATE_NAMES


class FeedSlot:
    """控制线程和 LeRobot 之间交换观测 / 动作的格子。会话先建好它，代理机器人按 feed_key 找到它。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.obs: dict[str, Any] | None = None
        self.sent: dict[str, float] | None = None


SLOTS: dict[str, FeedSlot] = {}


@RobotConfig.register_subclass("lelab_platform_proxy")
@dataclass
class PlatformProxyRobotConfig(RobotConfig):
    # 相机名 → (高, 宽)
    camera_shapes: dict[str, list[int]] = field(default_factory=dict)
    # 对应 SLOTS 里的哪个格子
    feed_key: str = ""


class PlatformProxyRobot(Robot):
    config_class = PlatformProxyRobotConfig
    name = "so101_follower"
    supports_position_hold = True

    def __init__(self, config: PlatformProxyRobotConfig):
        super().__init__(config)
        self.config = config
        self.slot = SLOTS.get(config.feed_key) or FeedSlot()
        self._connected = False

    # ---- LeRobot 这一侧 ----
    @property
    def observation_features(self) -> dict:
        feats: dict[str, Any] = dict.fromkeys(STATE_NAMES, float)
        for name, (h, w) in self.config.camera_shapes.items():
            feats[name] = (int(h), int(w), 3)
        return feats

    @property
    def action_features(self) -> dict:
        return dict.fromkeys(STATE_NAMES, float)

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = True) -> None:
        self._connected = True

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_observation(self) -> dict[str, Any]:
        with self.slot.lock:
            if self.slot.obs is None:
                raise ConnectionError("平台还没有喂入观测")
            return dict(self.slot.obs)

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        applied = {k: float(v) for k, v in action.items() if k in STATE_NAMES}
        with self.slot.lock:
            self.slot.sent = applied
        return applied

    def disconnect(self) -> None:
        self._connected = False
