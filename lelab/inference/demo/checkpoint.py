"""生成 lelab_demo 演示检查点（目录结构和 lerobot-train 存出来的完全一样）。

    python -m lelab.inference.demo.checkpoint <输出目录> [--camera front:240x320] [--latency 150]

目录里有 config.json、model.safetensors、policy_preprocessor*.json / policy_postprocessor*.json，
平台、lerobot-rollout 和 lerobot-policy-server 都按普通检查点加载它（服务器端要能 import lelab.inference.demo）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

# 归一化统计量（度 / 夹爪 0–100）：大致覆盖演示路线的范围
STATS_MEAN = [0.0, 3.0, 15.0, 57.0, 7.0, 35.0]
STATS_STD = [25.0, 15.0, 12.0, 10.0, 12.0, 30.0]
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def make_demo_checkpoint(
    out_dir: str | Path,
    *,
    cameras: dict[str, tuple[int, int]] | None = None,
    latency_ms: float = 150.0,
    latency_jitter_ms: float = 40.0,
    detour_deg: float = 30.0,
    chunk_size: int = 50,
    n_action_steps: int = 25,
    fps: float = 30.0,
    device: str = "cpu",
    flaw_deg: list[float] | None = None,
) -> Path:
    from lerobot.configs import FeatureType, PolicyFeature

    from .configuration_lelab_demo import LelabDemoConfig
    from .modeling_lelab_demo import LelabDemoPolicy
    from .processor_lelab_demo import make_lelab_demo_pre_post_processors

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cameras = {"front": (240, 320)} if cameras is None else cameras
    inputs = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,))}
    for name, (h, w) in cameras.items():
        inputs[f"observation.images.{name}"] = PolicyFeature(type=FeatureType.VISUAL, shape=(3, h, w))
    cfg = LelabDemoConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        latency_ms=latency_ms,
        latency_jitter_ms=latency_jitter_ms,
        detour_deg=detour_deg,
        fps=fps,
        device=device,
        flaw_deg=list(flaw_deg) if flaw_deg else [0.0] * 6,
    )
    policy = LelabDemoPolicy(cfg)
    mean = torch.tensor(STATS_MEAN)
    std = torch.tensor(STATS_STD)
    policy.action_mean.copy_(mean)
    policy.action_std.copy_(std)
    policy.state_mean.copy_(mean)
    policy.state_std.copy_(std)
    policy.save_pretrained(out)

    stats = {
        "observation.state": {"mean": mean.clone(), "std": std.clone()},
        "action": {"mean": mean.clone(), "std": std.clone()},
    }
    for name in cameras:
        stats[f"observation.images.{name}"] = {
            "mean": torch.zeros(3, 1, 1),
            "std": torch.ones(3, 1, 1),
        }
    pre, post = make_lelab_demo_pre_post_processors(cfg, stats)
    pre.save_pretrained(out)
    post.save_pretrained(out)
    (out / "README.md").write_text(
        "# lelab_demo 演示检查点\n\n"
        "不是训练出来的模型：动作来自手写的两峰流匹配分布（搬运路线 + 两种绕法），"
        "推理延迟用 sleep 模拟。只用来在模拟臂上演示同步 / RTC / 远程推理。\n\n"
        f"- 关节顺序：{', '.join(JOINTS)}\n"
        f"- 相机：{', '.join(f'{k} {h}x{w}' for k, (h, w) in cameras.items()) or '无'}\n"
        f"- 模拟延迟：{latency_ms:.0f} ± {latency_jitter_ms:.0f} ms\n"
        + (f"- 注入缺陷（度）：{list(flaw_deg)}\n" if flaw_deg and any(flaw_deg) else ""),
        encoding="utf-8",
    )
    meta = {
        "lelab_demo": True,
        "cameras": {k: list(v) for k, v in cameras.items()},
        "flaw_deg": list(flaw_deg) if flaw_deg else [0.0] * 6,
    }
    (out / "lelab_demo.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="生成 lelab_demo 演示检查点")
    ap.add_argument("out")
    ap.add_argument(
        "--camera", action="append", default=None, help="name:HxW，可多次；--camera none 表示不要相机"
    )
    ap.add_argument("--latency", type=float, default=150.0)
    ap.add_argument("--jitter", type=float, default=40.0)
    ap.add_argument("--detour", type=float, default=30.0)
    ap.add_argument("--flaw", default="", help="注入缺陷，六个数用逗号分隔（度），例如 0,0,0,15,0,0")
    a = ap.parse_args(argv)
    cams = None
    if a.camera:
        cams = {}
        for c in a.camera:
            if c == "none":
                continue
            name, size = c.split(":")
            h, w = size.lower().split("x")
            cams[name] = (int(h), int(w))
    p = make_demo_checkpoint(
        a.out,
        cameras=cams,
        latency_ms=a.latency,
        latency_jitter_ms=a.jitter,
        detour_deg=a.detour,
        flaw_deg=[float(x) for x in a.flaw.split(",")] if a.flaw else None,
    )
    print(p)


if __name__ == "__main__":
    main()
