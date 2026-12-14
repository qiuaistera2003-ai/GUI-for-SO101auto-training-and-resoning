"""M2：命名位姿（安全位等）的存取。

方案 3.3 第 5 条："回零位必须是实测保存的位置"。所以这里只存"保存那一刻从臂（或主臂）的实测读数"，
接口不接受手填的关节角。按档案分开存（不同档案的标定不同，同一组角度对应的真实姿态不同）。

位置：<档案目录的上一级>/poses/<档案名>.json，默认 ~/.cache/huggingface/lerobot/lelab_platform/poses/
单独成文件、不写进档案：会话运行时档案是锁住的（不能改），但随时可能要存一个新位姿。
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

from .profiles import _NAME_RE, profiles_dir
from .safety import MOTORS

_lock = threading.Lock()


def poses_dir() -> Path:
    env = os.environ.get("LELAB_PLATFORM_POSES_DIR")
    return Path(env) if env else profiles_dir().parent / "poses"


def _file(profile: str) -> Path:
    if not _NAME_RE.match(profile):
        raise ValueError(f"非法档案名 {profile!r}")
    return poses_dir() / f"{profile}.json"


def _clean_name(name: str) -> str:
    name = (name or "").strip()
    if not name or len(name) > 32 or any(c in name for c in "/\\\n\r\t"):
        raise ValueError("位姿名要 1–32 个字符，不能有斜杠或换行")
    return name


def list_poses(profile: str) -> dict[str, dict]:
    f = _file(profile)
    if not f.exists():
        return {}
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return dict(data.get("poses") or {})


def get_pose(profile: str, name: str) -> dict | None:
    return list_poses(profile).get(_clean_name(name))


def save_pose(profile: str, name: str, joints: dict[str, float], *, arm: str, backend: str) -> dict:
    name = _clean_name(name)
    clean: dict[str, float] = {}
    for m in MOTORS:
        v = joints.get(m, joints.get(f"{m}.pos"))
        if v is None or not math.isfinite(float(v)):
            raise ValueError(f"读数缺少 {m}，没有保存")
        clean[m] = round(float(v), 2)
    entry = {
        "joints": clean,
        "arm": arm,
        "source": "measured",
        "backend": backend,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with _lock:
        poses = list_poses(profile)
        poses[name] = entry
        _write(profile, poses)
    return entry


def delete_pose(profile: str, name: str) -> bool:
    name = _clean_name(name)
    with _lock:
        poses = list_poses(profile)
        if name not in poses:
            return False
        del poses[name]
        _write(profile, poses)
    return True


def _write(profile: str, poses: dict) -> None:
    f = _file(profile)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"poses": poses}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, f)
