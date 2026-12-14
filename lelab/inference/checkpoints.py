"""模型（检查点）检查：列出本机能用的检查点，读 config.json 判断类型、块长、相机、能不能 RTC / 远程，
并识别 openpi（JAX）格式——那种 LeRobot 不能直接加载。只读文件，不加载权重。"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

from ..precision import supports_weight_dtype
from .settings import checkpoints_dir

# LeRobot 0.7 源码里实现了 RTC 引导的策略类型
RTC_TYPES = {
    "smolvla",
    "pi0",
    "pi05",
    "groot",
    "evo1",
    "molmoact2",
    "lingbot_vla_v2",
    "fineart_vla",
    "lelab_demo",
}
# remote_inference/README.md 的支持表：真机远程验收过的 / 只是候选的
REMOTE_VALIDATED = {"act", "smolvla", "xvla", "lawam", "evo1", "lelab_demo"}
REMOTE_CANDIDATE = {
    "pi0",
    "pi05",
    "pi0_fast",
    "groot",
    "dm05",
    "vla_jepa",
    "molmoact2",
    "eo1",
    "wall_x",
    "fineart_vla",
}
REMOTE_UNSUPPORTED = {"diffusion", "multi_task_dit", "vqbet", "tdmpc", "gaussian_actor"}
TYPE_LABEL = {
    "act": "ACT",
    "smolvla": "SmolVLA",
    "pi0": "π0",
    "pi05": "π0.5",
    "lelab_demo": "演示策略（不是训练出来的）",
    "diffusion": "Diffusion Policy",
}
# 推荐放哪跑（4060 8 GB 为准）
HEAVY_TYPES = {"pi0", "pi05", "groot", "xvla", "wall_x", "eo1", "fineart_vla", "molmoact2"}


def default_roots() -> list[Path]:
    home = Path.home()
    roots = [
        checkpoints_dir(),
        home / ".cache/huggingface/lerobot/outputs",
        Path.cwd() / "outputs",
    ]
    extra = os.environ.get("LELAB_CHECKPOINT_ROOTS", "")
    roots += [Path(p) for p in extra.split(os.pathsep) if p]
    return roots


def _dir_size(p: Path) -> int:
    total = 0
    for f in p.glob("*.safetensors"):
        with contextlib.suppress(OSError):
            total += f.stat().st_size
    return total


def inspect(path: str | Path) -> dict:
    p = Path(path).expanduser()
    out: dict = {"path": str(p), "name": p.name, "ok": False, "warnings": []}
    w = out["warnings"]
    if not p.exists():
        if "/" in str(path) and not str(path).startswith(("/", ".", "~")) and ":" not in str(path):
            out.update(kind="hub", label="Hugging Face 仓库（第一次用会下载）", ok=True)
            return out
        out["error"] = "目录不存在"
        return out
    if (p / "pretrained_model" / "config.json").exists():
        p = p / "pretrained_model"
        out["path"] = str(p)
    if (
        (p / "params").is_dir()
        or (p / "_CHECKPOINT_METADATA").exists()
        or (p / "assets").is_dir()
        and not (p / "config.json").exists()
    ):
        out.update(
            kind="openpi",
            error="openpi（JAX / Orbax）格式：LeRobot 0.7 不能直接加载。"
            "要么换 LeRobot 版 pi05 检查点，要么用 openpi 自己的服务（平台暂未接入，接口已留）",
        )
        return out
    cfg_f = p / "config.json"
    if not cfg_f.exists():
        out["error"] = "没有 config.json，不是 LeRobot 检查点"
        return out
    try:
        cfg = json.loads(cfg_f.read_text(encoding="utf-8"))
    except Exception as e:
        out["error"] = f"config.json 读不了：{e}"
        return out
    t = cfg.get("type", "?")
    feats = cfg.get("input_features") or {}
    cams = {
        k.removeprefix("observation.images."): v.get("shape")
        for k, v in feats.items()
        if v.get("type") == "VISUAL" or k.startswith("observation.images.")
    }
    state = feats.get("observation.state", {}).get("shape")
    action = (cfg.get("output_features") or {}).get("action", {}).get("shape")
    chunk = cfg.get("chunk_size") or cfg.get("n_action_steps")
    out.update(
        ok=True,
        kind="lerobot",
        type=t,
        label=TYPE_LABEL.get(t, t),
        chunk_size=chunk,
        n_action_steps=cfg.get("n_action_steps"),
        cameras=dict(cams),
        state_shape=state,
        action_shape=action,
        size_mb=round(_dir_size(p) / 1e6, 1),
        has_processors=(p / "policy_preprocessor.json").exists(),
        supports_rtc=t in RTC_TYPES,
        remote=(
            "validated"
            if t in REMOTE_VALIDATED
            else "candidate"
            if t in REMOTE_CANDIDATE
            else "unsupported"
            if t in REMOTE_UNSUPPORTED
            else "unknown"
        ),
        recommend="cloud" if t in HEAVY_TYPES else "local",
        demo=(p / "lelab_demo.json").exists(),
        # 精度：检查点保存时的参数类型 / 是否开了 AMP；weights = 能把参数换成 16 位，amp = 只能混合精度
        saved_dtype=cfg.get("dtype"),
        saved_use_amp=bool(cfg.get("use_amp")),
        precision_mode="weights" if supports_weight_dtype(t) else "amp",
    )
    if t == "act" and cfg.get("temporal_ensemble_coeff") is not None:
        w.append("ACT 开了时间集成（temporal_ensemble_coeff）：异步 / 远程推理要求关掉，只能用同步")
    if state and state != [6]:
        w.append(f"状态维度是 {state}，SO101 是 6：可能不是在 SO101 上训的")
    if action and action != [6]:
        w.append(f"动作维度是 {action}，SO101 是 6：不能直接驱动 SO101")
    if not out["has_processors"]:
        w.append("没有 policy_preprocessor.json：老版本 LeRobot 存的检查点，可能需要迁移")
    if t in HEAVY_TYPES:
        w.append("大模型：4060 8 GB 放不下，建议放云端")
    return out


def scan(roots: list[Path] | None = None, max_depth: int = 6, limit: int = 200) -> list[dict]:
    found: list[dict] = []
    seen: set[str] = set()
    for root in roots or default_roots():
        root = root.expanduser()
        if not root.is_dir():
            continue
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            d = Path(dirpath)
            if len(d.parts) - base_depth >= max_depth:
                dirnames[:] = []
            if "config.json" in filenames and (
                "model.safetensors" in filenames or any(f.endswith(".safetensors") for f in filenames)
            ):
                key = str(d.resolve())
                if key not in seen:
                    seen.add(key)
                    info = inspect(d)
                    try:
                        info["mtime"] = d.stat().st_mtime
                    except OSError:
                        info["mtime"] = 0
                    found.append(info)
                dirnames[:] = []
            if len(found) >= limit:
                break
    found.sort(key=lambda x: -x.get("mtime", 0))
    return found
