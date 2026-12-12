"""lelab_demo 策略本体：一个"解析式"的流匹配动作块策略，支持 LeRobot 的 RTC 引导。

动作块分布 = 两个窄峰的混合（同一条搬运路线，中段"抬高绕过"或"压低绕过"）。
对这种分布，流匹配的最优速度场有精确解（高斯条件期望），这里直接写出来当"网络"用：

    x_t = t·ε + (1−t)·a            （LeRobot / openpi 约定：t=1 是噪声，t=0 是动作）
    v*(x_t, t) = E[ε − a | x_t]

于是：
- 不开 RTC：每块从新噪声出发，随机落到某一个峰 → 中段重新规划时可能换绕法，接缝跳变；
- 开 RTC：LeRobot 的 RTCProcessor 在每步去噪时把前缀往旧块拉（对 v 求梯度，所以这里全用 torch 写），
  新块沿用旧块的绕法，接缝平顺。

策略是"闭环"的：每次推理按当前关节角在路线上找最近的位置，从那里往后排 H 步。
推理耗时用 sleep 模拟（config.latency_ms ± latency_jitter_ms）。
"""

from __future__ import annotations

import math
import random
import time
from collections import deque

import torch
from torch import Tensor, nn

from lerobot.policies.common.flow_matching import euler_integrate
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.utils.constants import OBS_STATE

from .configuration_lelab_demo import LelabDemoConfig

# 关节顺序和 LeRobot SO101 一致；单位：五个关节是度，夹爪 0–100
# 一圈搬运的路点：(名字, 位姿, 到达这个路点用掉整圈的比例)
WAYPOINTS: list[tuple[str, tuple[float, ...], float]] = [
    ("home", (0.0, -20.0, 30.0, 40.0, 0.0, 10.0), 0.10),
    ("above", (-30.0, 5.0, 15.0, 60.0, 0.0, 70.0), 0.14),
    ("down", (-30.0, 25.0, 0.0, 70.0, 0.0, 70.0), 0.10),
    ("grasp", (-30.0, 25.0, 0.0, 70.0, 0.0, 8.0), 0.08),
    ("lift", (-30.0, 0.0, 20.0, 50.0, 0.0, 8.0), 0.08),
    ("place", (35.0, 10.0, 10.0, 60.0, 30.0, 8.0), 0.22),  # 这一段有两种绕法
    ("release", (35.0, 10.0, 10.0, 60.0, 30.0, 70.0), 0.08),
    ("back", (0.0, -20.0, 30.0, 40.0, 0.0, 70.0), 0.20),
]
DETOUR_SEGMENT = "place"
# 绕法 +1 = 抬高（大臂往后、小臂收），−1 = 压低
DETOUR_PATTERN = (0.0, -1.0, 0.7, -0.3, 0.0, 0.0)
TABLE_N = 720


def _smooth(x: float) -> float:
    return x * x * (3.0 - 2.0 * x)


def _build_tables(detour_deg: float) -> tuple[Tensor, Tensor]:
    """把一整圈离散成 TABLE_N 个点。返回 (base, offset)：pose_k(u) = base(u) + k·offset(u)。"""
    durations = [w[2] for w in WAYPOINTS]
    total = sum(durations)
    bounds = []
    acc = 0.0
    for d in durations:
        bounds.append((acc / total, (acc + d) / total))
        acc += d
    base = torch.zeros(TABLE_N, 6)
    offset = torch.zeros(TABLE_N, 6)
    for i in range(TABLE_N):
        u = i / TABLE_N
        for j, (a, b) in enumerate(bounds):
            if a <= u < b or j == len(bounds) - 1:
                s = (u - a) / (b - a)
                s = min(max(s, 0.0), 1.0)
                prev = WAYPOINTS[j - 1][1]
                cur = WAYPOINTS[j][1]
                e = _smooth(s)
                base[i] = torch.tensor([p + (c - p) * e for p, c in zip(prev, cur, strict=True)])
                if WAYPOINTS[j][0] == DETOUR_SEGMENT and detour_deg:
                    bump = math.sin(math.pi * s) * detour_deg
                    offset[i] = torch.tensor([bump * k for k in DETOUR_PATTERN])
                break
    return base, offset


class LelabDemoPolicy(PreTrainedPolicy):
    config_class = LelabDemoConfig
    name = "lelab_demo"

    def __init__(self, config: LelabDemoConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config
        # 归一化统计量随权重一起存（和处理器里的一致），用来把"度"换成模型空间
        self.register_buffer("action_mean", torch.zeros(6))
        self.register_buffer("action_std", torch.ones(6))
        # 一个不参与计算的参数：让 .to(device)、保存 / 加载都和普通模型一样
        self.dummy = nn.Parameter(torch.zeros(1))
        base, offset = _build_tables(config.detour_deg)
        self._base_deg = base
        self._offset_deg = offset
        self._phase: float | None = None
        self.rtc_processor: RTCProcessor | None = None
        self.init_rtc_processor()
        self.reset()

    # ------------------------------------------------------------ LeRobot 接口
    def supports_rtc(self) -> bool:
        return True

    def init_rtc_processor(self) -> None:
        self.rtc_processor = None
        if self.config.rtc_config is not None:
            self.rtc_processor = RTCProcessor(self.config.rtc_config)

    def _rtc_enabled(self) -> bool:
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def get_optim_params(self) -> dict:
        return self.parameters()

    def reset(self) -> None:
        self._action_queue: deque[Tensor] = deque(maxlen=self.config.n_action_steps)
        self._phase = None

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        # 演示策略不训练：返回一个恒为 0 的损失，避免误用时崩溃
        return self.dummy.sum() * 0.0, {"note": "lelab_demo 不可训练"}

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        if len(self._action_queue) == 0:
            chunk = self.predict_action_chunk(batch)
            self._action_queue.extend(chunk.transpose(0, 1)[: self.config.n_action_steps])
        return self._action_queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        inference_delay: int | None = None,
        prev_chunk_left_over: Tensor | None = None,
        execution_horizon: int | None = None,
        **kwargs,
    ) -> Tensor:
        self._simulate_latency()
        state_n = batch[OBS_STATE]
        if state_n.ndim == 1:
            state_n = state_n.unsqueeze(0)
        device = state_n.device
        bsize = state_n.shape[0]
        mean = self.action_mean.to(device)
        std = self.action_std.to(device)
        state_deg = state_n[:, :6].float() * std + mean
        mus = torch.stack([self._modes(state_deg[b].cpu()) for b in range(bsize)]).to(device)  # (B,2,H,6) 度
        mus = (mus - mean) / std

        shape = (bsize, self.config.chunk_size, 6)
        x1 = (
            noise.to(device=device, dtype=torch.float32)
            if noise is not None
            else torch.randn(shape, device=device)
        )
        sigma2 = float(self.config.mode_std) ** 2

        def velocity(x_t: Tensor, t: Tensor) -> Tensor:
            tb = t.view(-1, 1, 1, 1).to(x_t.dtype)
            diff = x_t[:, None] - (1.0 - tb) * mus  # (B,K,H,A)
            var = (1.0 - tb) ** 2 * sigma2 + tb**2
            logp = -(diff**2).sum(dim=(2, 3)) / (2.0 * var.view(-1, 1))
            w = torch.softmax(logp, dim=1)[:, :, None, None]
            e_a = mus + ((1.0 - tb) * sigma2 / var) * diff
            e_eps = (tb / var) * diff
            return (w * (e_eps - e_a)).sum(dim=1)

        actions = euler_integrate(
            velocity,
            x1,
            self.config.num_steps,
            rtc_processor=self.rtc_processor,
            rtc_enabled=self._rtc_enabled(),
            inference_delay=inference_delay,
            prev_chunk_left_over=prev_chunk_left_over,
            execution_horizon=execution_horizon,
        )
        return actions

    # ------------------------------------------------------------ 内部
    def _simulate_latency(self) -> None:
        ms = float(self.config.latency_ms) + random.uniform(
            -float(self.config.latency_jitter_ms), float(self.config.latency_jitter_ms)
        )
        if ms > 0:
            time.sleep(ms / 1000.0)

    def _modes(self, state_deg: Tensor) -> Tensor:
        """按当前关节角找路线上的位置，返回两种绕法的动作块 (2, H, 6)，单位度。"""
        base, off = self._base_deg, self._offset_deg
        cands = torch.stack([base + off, base - off])  # (2,N,6)
        weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.5, 0.4])
        dist = (((cands - state_deg) * weights) ** 2).sum(-1).min(dim=0).values  # (N,)
        n = TABLE_N
        if self._phase is not None:
            # 只在"上次位置附近、往前一点"的窗口里找，避免路线交叉处跳到别的阶段
            idx = torch.arange(n)
            ahead = (idx - int(self._phase * n)) % n
            window = (ahead < int(0.25 * n)) | (ahead > n - int(0.03 * n))
            dist = torch.where(window, dist, torch.full_like(dist, float("inf")))
        i0 = int(torch.argmin(dist))
        self._phase = i0 / n
        step = n / (self.config.cycle_s * self.config.fps)
        h = self.config.chunk_size
        pos = (i0 + step * torch.arange(1, h + 1)) % n
        lo = pos.floor().long() % n
        hi = (lo + 1) % n
        frac = (pos - pos.floor()).unsqueeze(-1)
        path = cands[:, lo] * (1 - frac) + cands[:, hi] * frac  # (2,H,6)
        # 开头几步从当前位置平滑接到路线上（离得越远，接得越慢）
        start = cands[:, i0]  # (2,6)
        gap = (state_deg - start).unsqueeze(1)  # (2,1,6)
        n_blend = int(min(h, max(8.0, float(gap[..., :5].abs().max()) / 3.0)))
        ramp = torch.clamp(1.0 - torch.arange(1, h + 1) / n_blend, min=0.0).view(1, h, 1)
        return path + gap * ramp
