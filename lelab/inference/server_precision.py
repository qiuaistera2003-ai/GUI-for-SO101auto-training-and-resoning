"""给 lerobot-policy-server 加上精度开关。

LeRobot v0.7.0 的 server.yaml 只有 model.repo_or_path / device / tf32，没有精度这一项；
服务器总是按检查点 config.json 里保存的 dtype 加载。平台要按用户选的精度加载，就在服务器读完
检查点配置之后、建模型之前，把 policy.dtype 换掉——和命令行训练 / 推理时写 --policy.dtype=bfloat16
是同一个字段。

只对自己声明了 dtype 的大模型（π0.5 等）生效；ACT 这类没有这个字段的模型原样加载并在日志里说明。

这个文件只依赖 torch 和 lerobot：云端没装 lelab 时，平台把它单独传到云端 plugin 目录，
以 lelab_server_precision 的名字导入。
"""

from __future__ import annotations

import logging
import os

ENV = "LELAB_POLICY_DTYPE"
logger = logging.getLogger("lelab.precision")


def _declares_dtype(cfg) -> bool:
    """配置类自己声明了 dtype（默认值不是基类的 None）= 模型真的会按 dtype 建参数。"""
    field = getattr(type(cfg), "__dataclass_fields__", {}).get("dtype")
    return field is not None and field.default is not None


def install(dtype_name: str | None = None) -> str | None:
    """让接下来的 load_deployment 按 dtype_name（"bfloat16" / "float32"）加载模型。

    dtype_name 不给时读环境变量 LELAB_POLICY_DTYPE；都没有就什么也不做（= 跟检查点）。
    返回实际安装的 dtype 名字。
    """
    name = (dtype_name or os.environ.get(ENV) or "").strip().removeprefix("torch.")
    if not name:
        return None
    import torch

    import lerobot.remote_inference.deployment as deployment

    target = getattr(torch, name, None)
    if not isinstance(target, torch.dtype):
        raise ValueError(f"{ENV}={name!r} 不是 torch 的 dtype 名字（应为 bfloat16 或 float32）")
    real = deployment.PreTrainedConfig
    if getattr(real, "_lelab_precision", None) is not None:
        real = real._lelab_real

    class _PrecisionConfig:
        _lelab_precision = name
        _lelab_real = real

        @staticmethod
        def from_pretrained(*args, **kwargs):
            cfg = real.from_pretrained(*args, **kwargs)
            saved = str(cfg.dtype).removeprefix("torch.") if cfg.dtype is not None else "未设"
            if _declares_dtype(cfg):
                cfg.dtype = target
                msg = f"LELAB 精度：{cfg.type} 按 {name} 加载（检查点保存的是 {saved}）"
            else:
                msg = f"LELAB 精度：{cfg.type} 没有参数精度开关，按检查点原样（32 位）加载"
            logger.warning(msg)
            print(msg, flush=True)
            return cfg

    deployment.PreTrainedConfig = _PrecisionConfig
    return name
