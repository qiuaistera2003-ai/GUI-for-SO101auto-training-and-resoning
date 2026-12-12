"""lelab_demo 策略的配置（LeRobot PreTrainedConfig 插件，命名遵循 LeRobot 约定：
configuration_xxx.py 里的 XxxConfig ↔ 同目录 modeling_xxx.py 里的 XxxPolicy）。"""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim.optimizers import AdamWConfig
from lerobot.policies.rtc.configuration_rtc import RTCConfig


@PreTrainedConfig.register_subclass("lelab_demo")
@dataclass
class LelabDemoConfig(PreTrainedConfig):
    n_obs_steps: int = 1
    # H：一次预测多少步
    chunk_size: int = 50
    # 同步执行（select_action）时每块用多少步
    n_action_steps: int = 25
    # 流匹配去噪步数（和 SmolVLA / π0 一样默认 10）
    num_steps: int = 10
    # 模拟推理耗时（毫秒）：均值 + 均匀抖动。用来体会延迟 d 对 RTC 的影响
    latency_ms: float = 150.0
    latency_jitter_ms: float = 40.0
    # 两种绕法的幅度（度）。0 = 单峰，接缝不会因为"换绕法"而跳
    detour_deg: float = 30.0
    # 每种绕法内部的随机抖动（归一化单位）
    mode_std: float = 0.03
    # 一整圈搬运（回零 → 抓 → 搬 → 放 → 回零）用多少秒
    cycle_s: float = 10.0
    # 动作频率（和录制 / 控制的 fps 一致）
    fps: float = 30.0
    # M4：人为注入的"缺陷"（度，六个关节各一个）：每个动作都偏这么多，用来在模拟臂上演示
    # "策略出错 → 人接管纠正 → 合并数据微调 → 偏差被学掉"的整个闭环。0 = 没有缺陷（M3 的行为）
    flaw_deg: list[float] = field(default_factory=lambda: [0.0] * 6)
    # M4：微调时的学习率（演示策略只有 6 个可训练的数：每个关节一个"偏置修正"，单位度）
    train_lr: float = 0.3
    # RTC 配置：由推理引擎在运行时写入（--inference.rtc.*），训练时不用
    rtc_config: RTCConfig | None = None

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    def __post_init__(self):
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError("n_action_steps 不能大于 chunk_size")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(lr=self.train_lr, weight_decay=0.0)

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        if self.robot_state_feature is None or self.action_feature is None:
            raise ValueError("lelab_demo 需要 observation.state 和 action 两个特征")

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
