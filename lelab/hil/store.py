"""M4 接管续训：设置、会话记录、闭环（轮次 / 版本关系）的存取。全部是 JSON 文件，按档案分开。

位置：~/.cache/huggingface/lerobot/lelab_platform/hil/
    settings/<档案>.json      录制设置（只录纠正 / 全程录、目标条数、每条最长时长、数据集名前缀）
    sessions/<会话 id>.json    每次接管会话的时间线、统计、每段的关节轨迹（控制进程在会话结束时写）
    loop/<档案>.json          闭环：原示教集、每一轮（模型 → 接管会话 → 合并数据集 → 微调任务 → 新模型）
数据集本身放在 LeRobot 的本地缓存里（~/.cache/huggingface/lerobot/local/...），LeLab 的数据集页面能直接打开。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

RecordMode = Literal["corrections", "all"]
_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_lock = threading.Lock()


def hil_dir() -> Path:
    return Path(
        os.environ.get(
            "LELAB_PLATFORM_HIL_DIR",
            os.path.expanduser("~/.cache/huggingface/lerobot/lelab_platform/hil"),
        )
    )


def slug(text: str, fallback: str = "x") -> str:
    s = _NAME_RE.sub("_", text.strip()).strip("._-")
    return s[:60] or fallback


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


# ================================================================== 录制设置
class HilSettings(BaseModel):
    # corrections = 只录人工纠正段（LeRobot 默认，每段纠正一条 episode）
    # all = 自主段和纠正段都录，用 intervention 列区分（record_autonomous=true），按"结束本条"或时长分条
    record_mode: RecordMode = "corrections"
    # 本次会话目标条数（只录纠正时 = 纠正次数）。到了就自动收尾
    num_episodes: int = Field(default=10, ge=1, le=500)
    # 全程录制时每条最长多少秒（到时在不纠正的时刻自动分条）
    episode_time_s: float = Field(default=60.0, ge=5.0, le=1800.0)
    # 数据集名前缀：最终名字 local/<前缀>_<档案>_<时间>
    dataset_prefix: str = "hil"
    # 主臂对齐判定：所有关节误差小于它才允许"开始纠正"（度；夹爪按 0–100 同一数值）
    align_tolerance_deg: float = Field(default=4.0, ge=0.5, le=30.0)
    # 主臂自动对齐速度（0–1，相对 M2 点动的最大速度）
    align_speed: float = Field(default=0.4, ge=0.05, le=1.0)
    # 纠正段短于这个秒数就当误触，不存
    min_correction_s: float = Field(default=0.5, ge=0.0, le=10.0)

    @field_validator("dataset_prefix")
    @classmethod
    def _prefix(cls, v: str) -> str:
        return slug(v, "hil")


def settings_path(profile: str) -> Path:
    return hil_dir() / "settings" / f"{slug(profile)}.json"


def load_settings(profile: str) -> HilSettings:
    raw = _read_json(settings_path(profile), None)
    if raw is None:
        return HilSettings()
    try:
        return HilSettings.model_validate(raw)
    except Exception:
        return HilSettings()


def save_settings(profile: str, s: HilSettings) -> HilSettings:
    _write_json(settings_path(profile), s.model_dump(mode="json"))
    return s


# ================================================================== 会话记录
def sessions_dir() -> Path:
    return hil_dir() / "sessions"


def save_session(record: dict) -> Path:
    path = sessions_dir() / f"{slug(record['id'])}.json"
    _write_json(path, record)
    return path


def load_session(session_id: str) -> dict | None:
    return _read_json(sessions_dir() / f"{slug(session_id)}.json", None)


def list_sessions(profile: str | None = None, *, with_traces: bool = False) -> list[dict]:
    out = []
    d = sessions_dir()
    if not d.is_dir():
        return out
    for p in d.glob("*.json"):
        rec = _read_json(p, None)
        if not isinstance(rec, dict):
            continue
        if profile and rec.get("profile") != profile:
            continue
        if not with_traces:
            rec = {
                **rec,
                "segments": [{k: v for k, v in s.items() if k != "trace"} for s in rec.get("segments", [])],
            }
        out.append(rec)
    out.sort(key=lambda r: r.get("started_at") or 0)
    return out


# ================================================================== 闭环（轮次 / 版本关系）
def loop_path(profile: str) -> Path:
    return hil_dir() / "loop" / f"{slug(profile)}.json"


def load_loop(profile: str) -> dict:
    data = _read_json(loop_path(profile), None)
    if not isinstance(data, dict):
        data = {"profile": profile, "base_dataset": None, "rounds": []}
    data.setdefault("rounds", [])
    data.setdefault("base_dataset", None)
    return data


def save_loop(profile: str, data: dict) -> dict:
    with _lock:
        _write_json(loop_path(profile), data)
    return data


def current_round(loop: dict, checkpoint: str) -> dict:
    """当前模型所在的一轮。最后一轮的模型就是它 → 沿用；否则开新一轮（例如在推理中心手动换了模型）。"""
    rounds = loop["rounds"]
    norm = _norm(checkpoint)
    if rounds and _norm(rounds[-1].get("checkpoint") or "") == norm:
        return rounds[-1]
    rnd = {
        "index": len(rounds) + 1,
        "checkpoint": checkpoint,
        "created_at": time.time(),
        "parent": rounds[-1]["index"] if rounds else None,
        "merged": None,
        "train": None,
        "next_checkpoint": None,
    }
    rounds.append(rnd)
    return rnd


def _norm(p: str) -> str:
    try:
        return str(Path(p).expanduser().resolve())
    except Exception:
        return p
