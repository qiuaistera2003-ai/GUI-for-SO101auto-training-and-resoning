"""模型精度开关（32 位 / 16 位）在 LeRobot v0.7.0 里怎么落地。

LeRobot 里有两套互不相干的"16 位"，哪个模型能用哪一套是固定的：

1. ``policy.dtype``：参数的存储类型。只有大模型（π0 / π0.5 / π0-FAST / GR00T / X-VLA 等）的配置
   自己声明了这个字段；设成 ``bfloat16`` 后模型参数（除少数特意保留 32 位的层）以 bf16 存放和计算，
   显存约减半、在新显卡上更快。ACT / Diffusion / SmolVLA 这些没有声明（继承基类的 None），
   传了也没有任何代码读它。
2. ``policy.use_amp``：自动混合精度。参数仍是 32 位，运算时 ``torch.autocast`` 临时转成 fp16。
   训练时真正起作用的是 accelerate 的 ``--accelerator.mixed_precision``（use_amp 只写进保存的配置）；
   推理时只有同步引擎（sync）在 CUDA 上用它，RTC 引擎和 lerobot-policy-server 都不用。

平台的开关只有三档：``auto``（不改，跟模型 / 检查点自己的设置）、``fp32``、``half``（16 位）。
本模块把这三档按"模型类型 × 用在哪"翻译成具体参数，并且在不生效时给出原因，界面原样显示。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

Precision = Literal["auto", "fp32", "half"]

# 配置类自己声明了 `dtype` 字段（默认值不是 None）的策略：能把参数存成 bfloat16。
# 来源：LeRobot v0.7.0 src/lerobot/policies/*/configuration_*.py；
# tests/test_precision.py 会对照装好的 LeRobot 检查这张表有没有过时。
WEIGHT_DTYPE_POLICIES: frozenset[str] = frozenset(
    {
        "pi0",
        "pi05",
        "pi0_fast",
        "groot",
        "xvla",
        "cosmos3_nano",
        "cosmos3_edge",
        "dm05",
        "eo1",
        "evo1",
        "fastwam",
        "fineart_vla",
        "flux3",
        "g05",
        "lingbot_va",
        "lingbot_vla_v2",
        "longwam",
        "molmoact2",
        "vla_jepa",
        "wall_oss_05",
    }
)

LABELS: dict[str, str] = {
    "auto": "跟模型自己的设置",
    "fp32": "32 位（float32）",
    "half": "16 位",
}


def supports_weight_dtype(policy_type: str | None) -> bool:
    return bool(policy_type) and policy_type in WEIGHT_DTYPE_POLICIES


@dataclass(frozen=True)
class PrecisionPlan:
    """一次训练 / 推理实际会怎么用精度。"""

    requested: str
    # checkpoint：不改；weights：改参数存储类型（policy.dtype）；amp：混合精度（policy.use_amp）；
    # none：要了 16 位但这里用不上，按 32 位跑；server：交给推理服务器在加载时按模型类型决定
    method: Literal["checkpoint", "weights", "amp", "none", "server"]
    # 要设的 policy.dtype（"bfloat16" / "float32"），None = 不设
    dtype: str | None = None
    # 要设的 policy.use_amp，None = 不设
    use_amp: bool | None = None
    # 训练用：--accelerator.mixed_precision 的值
    mixed_precision: str | None = None
    # 给人看的一句话：实际是什么精度
    effective: str = ""
    # 要提醒的事（没生效的原因、CPU 上不会更快等），None = 没有
    warning: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _check(precision: str) -> None:
    if precision not in LABELS:
        raise ValueError(f"精度只能是 auto / fp32 / half，收到 {precision!r}")


def training_plan(
    policy_type: str | None, precision: str, *, device: str | None, is_cloud: bool
) -> PrecisionPlan:
    """lerobot-train 的精度参数。device 是本机训练实际用的设备（cuda / cpu / mps），云端训练传 None。"""
    _check(precision)
    if precision == "auto":
        return PrecisionPlan(precision, "checkpoint", effective="不改：用模型 / 检查点自己的精度设置")
    on_gpu = is_cloud or device == "cuda"
    if supports_weight_dtype(policy_type):
        if precision == "fp32":
            return PrecisionPlan(
                precision, "weights", dtype="float32", use_amp=False, effective="32 位（float32 参数）"
            )
        warning = None
        if not on_gpu:
            warning = f"在 {device or '这台机器'} 上 bfloat16 训练只省内存，速度往往比 32 位还慢"
        return PrecisionPlan(
            precision,
            "weights",
            dtype="bfloat16",
            use_amp=False,
            effective="16 位：bfloat16 参数（显存约减半）",
            warning=warning,
        )
    if precision == "fp32":
        return PrecisionPlan(precision, "amp", use_amp=False, effective="32 位（float32）")
    if on_gpu:
        # fp16 和推理端 torch.autocast 在 CUDA 上的默认一致，也能在 T4 这类不支持 bf16 的老卡上跑
        return PrecisionPlan(
            precision,
            "amp",
            use_amp=True,
            mixed_precision="fp16",
            effective="16 位：fp16 混合精度（AMP，参数仍是 32 位，主要是提速）",
        )
    return PrecisionPlan(
        precision,
        "none",
        use_amp=False,
        effective="32 位（float32）",
        warning=f"{policy_type or '这个模型'} 只能用混合精度（AMP），而 AMP 只在 NVIDIA 显卡上生效："
        f"在 {device or '这台机器'} 上按 32 位训练",
    )


def inference_plan(
    policy_type: str | None,
    precision: str,
    *,
    location: str,
    engine: str = "rtc",
    device: str = "cuda",
) -> PrecisionPlan:
    """推理的精度。location / engine / device 和 InferenceSettings 里的含义一样（device 用已解析的值）。

    policy_type=None 表示还不知道模型类型（Hugging Face 仓库没下载、云端检查点在云端）。
    """
    _check(precision)
    if precision == "auto":
        return PrecisionPlan(precision, "checkpoint", effective="跟检查点：按它保存时的精度加载")
    if location == "lan":
        return PrecisionPlan(
            precision,
            "none",
            effective="由那台推理服务器决定",
            warning="局域网服务器不是平台启动的，精度要在那台机器上设：这里的选择不生效",
        )
    want = "bfloat16" if precision == "half" else "float32"
    if location in ("local_server", "cloud"):
        if policy_type is None:
            return PrecisionPlan(
                precision,
                "server",
                dtype=want,
                effective=f"服务器加载时按模型类型决定（目标 {LABELS[precision]}）",
                warning="服务器日志里「LELAB 精度」那一行会写实际用的精度",
            )
        if supports_weight_dtype(policy_type):
            return _weights_plan(precision, want, device)
        if precision == "fp32":
            return PrecisionPlan(precision, "checkpoint", effective="32 位（float32）")
        return PrecisionPlan(
            precision,
            "none",
            effective="32 位（float32）",
            warning=f"{policy_type} 没有 16 位参数开关，只能用混合精度（AMP），"
            "而 lerobot-policy-server 不做 AMP：推理服务器上按 32 位跑",
        )
    # 本机进程内
    if policy_type is None:
        return PrecisionPlan(
            precision,
            "server",
            dtype=want,
            effective=f"加载时按模型类型决定（目标 {LABELS[precision]}）",
        )
    if supports_weight_dtype(policy_type):
        return _weights_plan(precision, want, device)
    if precision == "fp32":
        return PrecisionPlan(precision, "amp", use_amp=False, effective="32 位（float32）")
    if engine == "sync" and device == "cuda":
        return PrecisionPlan(
            precision,
            "amp",
            use_amp=True,
            effective="16 位：fp16 混合精度（AMP，参数仍是 32 位）",
        )
    why = "执行方式是 RTC / 异步（LeRobot 只在同步执行里做 AMP）" if engine != "sync" else f"设备是 {device}"
    return PrecisionPlan(
        precision,
        "none",
        use_amp=False,
        effective="32 位（float32）",
        warning=f"{policy_type} 没有 16 位参数开关，只能用混合精度（AMP），"
        f"AMP 只在「同步执行 + NVIDIA 显卡」时生效，而这次{why}：按 32 位跑",
    )


def _weights_plan(precision: str, want: str, device: str) -> PrecisionPlan:
    if precision == "fp32":
        return PrecisionPlan(precision, "weights", dtype="float32", effective="32 位（float32 参数）")
    warning = None
    if device in ("cpu", "mps"):
        warning = f"在 {device} 上 bfloat16 主要省内存，速度不一定比 32 位快"
    return PrecisionPlan(
        precision,
        "weights",
        dtype=want,
        effective="16 位：bfloat16 参数（显存约减半，延迟更低）",
        warning=warning,
    )
