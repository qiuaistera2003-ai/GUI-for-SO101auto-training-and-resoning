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

M4 起它也能被 lerobot-train 微调（用来在模拟臂上走通"接管 → 合并 → 微调 → 再部署"）：
- config.flaw_deg：人为注入的固定偏差（"有缺陷的模型"），每个动作都加上它；
- learned_bias：6 个可训练的数（度），也加到每个动作上。训练损失 = 预测动作块和数据里动作块的均方差，
  所以在"正确路线"的数据（原示教 + 人工纠正）上微调，learned_bias 会学到 ≈ −flaw_deg，缺陷被修掉。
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
_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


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
        # 状态的归一化统计量（M4 起单独存；旧检查点没有这两项，加载后仍是 NaN，退回用动作的统计量）
        self.register_buffer("state_mean", torch.full((6,), float("nan")))
        self.register_buffer("state_std", torch.full((6,), float("nan")))
        # 一个不参与计算的参数：让 .to(device)、保存 / 加载都和普通模型一样
        self.dummy = nn.Parameter(torch.zeros(1))
        # M4：可训练的偏置修正（度）。旧检查点没有这一项，加载后保持 0
        self.learned_bias = nn.Parameter(torch.zeros(6))
        # lerobot-train 会把数据集统计量传进来（make_policy 的 dataset_stats）；处理器用的就是它，
        # 第一次 forward 时写进上面的缓冲区，保证模型内部的反归一化和处理器一致
        self._pending_stats = kwargs.get("dataset_stats")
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

    def _adopt_dataset_stats(self) -> None:
        st = self._pending_stats
        self._pending_stats = None
        if not st:
            return
        with torch.no_grad():
            for key, mean_buf, std_buf in (
                ("action", self.action_mean, self.action_std),
                ("observation.state", self.state_mean, self.state_std),
            ):
                s = st.get(key) or {}
                if "mean" in s and "std" in s:
                    mean_buf.copy_(torch.as_tensor(s["mean"], dtype=torch.float32).reshape(-1)[:6])
                    std_buf.copy_(
                        torch.as_tensor(s["std"], dtype=torch.float32).reshape(-1)[:6].clamp_min(1e-3)
                    )

    def _state_stats(self, device) -> tuple[Tensor, Tensor]:
        if torch.isnan(self.state_mean).any() or torch.isnan(self.state_std).any():
            return self.action_mean.to(device), self.action_std.to(device)
        return self.state_mean.to(device), self.state_std.to(device)

    def _bias_deg(self, device) -> Tensor:
        flaw = torch.tensor(list(self.config.flaw_deg or [0.0] * 6)[:6], dtype=torch.float32, device=device)
        return flaw + self.learned_bias.to(device)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        """微调用：预测动作块（路线 + 缺陷 + 偏置修正）和数据里的动作块比均方差（归一化空间）。"""
        if self._pending_stats is not None:
            self._adopt_dataset_stats()
        state_n = batch[OBS_STATE]
        if state_n.ndim == 3:  # (B, n_obs, 6)
            state_n = state_n[:, -1]
        device = state_n.device
        s_mean, s_std = self._state_stats(device)
        a_mean, a_std = self.action_mean.to(device), self.action_std.to(device)
        state_deg = state_n[:, :6].float() * s_std + s_mean
        target = batch["action"].float()  # (B, H, 6) 归一化
        h = target.shape[1]
        with torch.no_grad():
            paths = torch.stack(
                [self._path_stateless(state_deg[b].cpu(), h) for b in range(state_deg.shape[0])]
            )
        pred_deg = paths.to(device) + self._bias_deg(device)
        pred = (pred_deg - a_mean) / a_std
        err = (pred - target) ** 2
        pad = batch.get("action_is_pad")
        if pad is not None:
            err = err * (~pad.bool()).unsqueeze(-1).float()
        loss = err.mean() + self.dummy.sum() * 0.0
        return loss, {
            "bias_" + j: float(v) for j, v in zip(_JOINTS, self.learned_bias.detach().cpu(), strict=True)
        }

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
        s_mean, s_std = self._state_stats(device)
        state_deg = state_n[:, :6].float() * s_std + s_mean
        mus = torch.stack([self._modes(state_deg[b].cpu()) for b in range(bsize)]).to(device)  # (B,2,H,6) 度
        mus = mus + self._bias_deg(device)  # M4：缺陷 + 学到的修正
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

    def _path_stateless(self, state_deg: Tensor, h: int) -> Tensor:
        """训练用：不带"上次位置"窗口、不分绕法（两种绕法的平均 = 基准路线），返回 (h, 6) 度。"""
        base = self._base_deg
        weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.5, 0.4])
        dist = (((base - state_deg) * weights) ** 2).sum(-1)
        n = TABLE_N
        i0 = int(torch.argmin(dist))
        step = n / (self.config.cycle_s * self.config.fps)
        pos = (i0 + step * torch.arange(1, h + 1)) % n
        lo = pos.floor().long() % n
        hi = (lo + 1) % n
        frac = (pos - pos.floor()).unsqueeze(-1)
        return base[lo] * (1 - frac) + base[hi] * frac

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
