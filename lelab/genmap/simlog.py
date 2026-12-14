"""仿真回合记录：控制进程写，热力图页面读。

控制进程（lelab/control/hardware.py）在每个仿真回合结束时（点"新回合"或断开）调用 append_sim_episode，
追加一行 JSON 到 sim_episodes/<档案>.jsonl。一行 = 一个回合：
    cube（方块起始 x, y，米）、drive_s（人 / 策略各开了几秒）、policy（模型名）、success、success_by …

sync_sim_board 把还没导入的回合变成图板上的点：
- 只有人开（遥操作 / 纠正）≥ 1 s、策略没开 → 示教点
- 策略开了 ≥ 1 s、人没插手 → 测试点，成功 / 失败按仿真的自动判定
- 策略开了、中途有人接管（M4 接管续训的纠正段）→ 测试点，结果记"有人接管"
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .geometry import sim_camera_calibration
from .store import (
    RecordIn,
    _lock,
    add_records,
    board_path,
    create_board,
    genmap_dir,
    get_board,
    slug,
    update_board,
)

MIN_DRIVE_S = 1.0
INTERVENE_S = 0.5
SIM_CAMERA = "top"
SIM_ASPECT = 4 / 3  # 底图按 640x480 渲染


def log_path(profile: str) -> Path:
    return genmap_dir() / "sim_episodes" / f"{slug(profile, 'profile')}.jsonl"


def append_sim_episode(profile: str, rec: dict) -> None:
    p = log_path(profile)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({**rec, "profile": profile}, ensure_ascii=False)
    with _lock, open(p, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_sim_episodes(profile: str) -> list[dict]:
    p = log_path(profile)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # 写到一半断电的最后一行
    return out


def classify(rec: dict) -> tuple[str, str | None] | None:
    """回合 → (kind, outcome)。没人开过的回合返回 None。"""
    drive = rec.get("drive_s") or {}
    human = float(drive.get("human", 0.0))
    policy = float(drive.get("policy", 0.0))
    if policy >= MIN_DRIVE_S:
        if human >= INTERVENE_S:
            return "test", "intervened"
        return "test", "success" if rec.get("success") else "fail"
    if human >= MIN_DRIVE_S:
        return "demo", None
    return None


def sim_board_id(profile: str) -> str:
    return f"sim-{slug(profile, 'profile')}"


def ensure_sim_board(profile: str, scene: str = "cube_pick") -> dict:
    from ..sim.scenes import CUBE_SPAWN_X, CUBE_SPAWN_Y, TARGET_CENTER, TARGET_RADIUS

    bid = sim_board_id(profile)
    with _lock:
        if not board_path(bid).exists():
            create_board(f"仿真 · {profile}", "sim", board_id=bid)

        def fn(b: dict) -> None:
            if not b.get("calib"):
                b["calib"] = sim_camera_calibration(SIM_CAMERA, SIM_ASPECT, scene)
            b["camera"] = SIM_CAMERA
            sim = b.get("sim") or {}
            sim.update(
                {
                    "profile": profile,
                    "scene": scene,
                    "spawn": [[CUBE_SPAWN_X[0], CUBE_SPAWN_Y[0]], [CUBE_SPAWN_X[1], CUBE_SPAWN_Y[1]]],
                    "target": {"center": list(TARGET_CENTER), "radius": TARGET_RADIUS},
                }
            )
            sim.setdefault("skipped", [])
            b["sim"] = sim

        return update_board(bid, fn)


def sync_sim_board(profile: str, scene: str = "cube_pick") -> dict:
    """把 JSONL 里还没导入的回合加到仿真图板上。返回 {"board": ..., "added": n}。"""
    from .store import uv_from_table

    board = ensure_sim_board(profile, scene)
    have = {r.get("sim_uid") for r in board.get("records", [])} | set(board["sim"].get("skipped", []))
    items: list[RecordIn] = []
    for rec in read_sim_episodes(profile):
        uid = rec.get("uid")
        if not uid or uid in have or rec.get("scene", scene) != scene or not rec.get("cube"):
            continue
        c = classify(rec)
        if c is None:
            continue
        kind, outcome = c
        x, y = float(rec["cube"][0]), float(rec["cube"][1])
        u, v = uv_from_table(board, x, y)
        drive = rec.get("drive_s") or {}
        note = f"第 {rec.get('episode')} 回合 · 用时 {rec.get('duration_s', 0):.0f} s"
        if kind == "test" and outcome == "intervened":
            note += f" · 人接管 {float(drive.get('human', 0)):.1f} s" + (
                "，最后成功" if rec.get("success") else ""
            )
        if kind == "demo" and not rec.get("success"):
            note += " · 这条示教没把方块放进目标区"
        items.append(
            RecordIn(
                kind=kind,  # type: ignore[arg-type]
                u=min(1.25, max(-0.25, u)),
                v=min(1.25, max(-0.25, v)),
                outcome=outcome,  # type: ignore[arg-type]
                source="sim",
                model=rec.get("policy") if kind == "test" else None,
                note=note,
                x=round(x, 4),
                y=round(y, 4),
                sim_uid=uid,
            )
        )
        have.add(uid)
    if items:
        board = add_records(board["id"], items)
    return {"board": get_board(board["id"]), "added": len(items)}
