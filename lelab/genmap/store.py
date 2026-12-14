"""图板和记录的存取。全部是 JSON 文件。

位置：~/.cache/huggingface/lerobot/lelab_platform/genmap/
    boards/<图板 id>.json      图板：名字、底图、标定、记录（示教点 / 测试点）
    images/<图板 id>.jpg       底图（俯视 / 正面相机的一帧）
    sim_episodes/<档案>.jsonl   仿真回合记录（控制进程每回合追加一行，见 simlog.py）

"图板" = 一个固定相机视角下的一张桌面图。同一张图板上的所有点都在这个视角的画面坐标里（u, v ∈ [0, 1]）；
标定过的图板每个点还有桌面坐标（x, y，米）。相机挪过位置就该新建一张图板。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from .geometry import apply_h

Kind = Literal["demo", "test"]
Outcome = Literal["success", "fail", "intervened"]
Source = Literal["sim", "manual", "auto"]

_lock = threading.RLock()
_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def genmap_dir() -> Path:
    return Path(
        os.environ.get(
            "LELAB_PLATFORM_GENMAP_DIR",
            os.path.expanduser("~/.cache/huggingface/lerobot/lelab_platform/genmap"),
        )
    )


def slug(text: str, fallback: str = "x") -> str:
    s = _SLUG_RE.sub("_", text.strip()).strip("._-")
    return s[:60] or fallback


def _check_id(board_id: str) -> str:
    if not _ID_RE.match(board_id or ""):
        raise KeyError(f"图板 id 不合法：{board_id!r}")
    return board_id


def board_path(board_id: str) -> Path:
    return genmap_dir() / "boards" / f"{_check_id(board_id)}.json"


def image_path(board_id: str) -> Path:
    return genmap_dir() / "images" / f"{_check_id(board_id)}.jpg"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# ================================================================== 记录
class RecordIn(BaseModel):
    kind: Kind
    u: float = Field(..., ge=-0.25, le=1.25)
    v: float = Field(..., ge=-0.25, le=1.25)
    outcome: Outcome | None = None
    source: Source = "manual"
    dataset: str | None = None
    episode: int | None = None
    model: str | None = None
    note: str | None = None
    # 仿真记录：桌面真值（米）。真机记录由标定换算，不用填
    x: float | None = None
    y: float | None = None
    sim_uid: str | None = None


class RecordPatch(BaseModel):
    kind: Kind | None = None
    u: float | None = Field(None, ge=-0.25, le=1.25)
    v: float | None = Field(None, ge=-0.25, le=1.25)
    outcome: Outcome | None = None
    clear_outcome: bool = False
    model: str | None = None
    note: str | None = None


def _table_xy(board: dict, u: float, v: float) -> tuple[float | None, float | None]:
    cal = board.get("calib")
    if not cal:
        return None, None
    x, y = apply_h(cal["H"], [[u, v]])[0]
    return round(float(x), 4), round(float(y), 4)


def _image_uv(board: dict, x: float, y: float) -> tuple[float, float]:
    cal = board.get("calib")
    if not cal:
        raise ValueError("这张图板没有标定，不能用桌面坐标加点")
    u, v = apply_h(cal["Hinv"], [[x, y]])[0]
    return round(float(u), 5), round(float(v), 5)


def make_record(board: dict, rin: RecordIn) -> dict:
    rec = rin.model_dump()
    if rin.kind == "demo":
        rec["outcome"] = None
    if rin.x is None or rin.y is None:
        rec["x"], rec["y"] = _table_xy(board, rin.u, rin.v)
    rec["u"], rec["v"] = round(rin.u, 5), round(rin.v, 5)
    rec["id"] = uuid.uuid4().hex[:10]
    rec["t"] = time.time()
    return rec


# ================================================================== 图板
def _new_board(name: str, kind: str, board_id: str | None = None) -> dict:
    now = time.time()
    return {
        "id": board_id or f"b{int(now)}-{uuid.uuid4().hex[:4]}",
        "name": name.strip() or "未命名",
        "kind": kind,  # "sim" | "real"
        "created_at": now,
        "updated_at": now,
        "camera": None,  # 底图来自哪个相机（数据集相机名 / 仿真相机名）
        "image": None,  # {"width", "height", "rev", "source"}
        "calib": None,  # geometry.rect_calibration / sim_camera_calibration 的结果
        "sim": None,  # 仿真图板：{"profile", "scene", "spawn", "target"}
        "coverage_cm": 3.0,  # 离最近示教点多远以内算"示教覆盖到了"
        "records": [],
    }


def list_boards() -> list[dict]:
    d = genmap_dir() / "boards"
    out = []
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            b = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        recs = b.get("records") or []
        tests = [r for r in recs if r.get("kind") == "test"]
        out.append(
            {
                "id": b["id"],
                "name": b.get("name"),
                "kind": b.get("kind"),
                "updated_at": b.get("updated_at"),
                "demos": sum(1 for r in recs if r.get("kind") == "demo"),
                "tests": len(tests),
                "successes": sum(1 for r in tests if r.get("outcome") == "success"),
                "calibrated": bool(b.get("calib")),
                "has_image": bool(b.get("image")),
                "profile": (b.get("sim") or {}).get("profile"),
            }
        )
    out.sort(key=lambda b: -(b.get("updated_at") or 0))
    return out


def get_board(board_id: str) -> dict:
    p = board_path(board_id)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KeyError(f"没有图板 {board_id}") from None


def save_board(board: dict) -> dict:
    with _lock:
        board["updated_at"] = time.time()
        _write_json(board_path(board["id"]), board)
        return board


def create_board(name: str, kind: str = "real", board_id: str | None = None) -> dict:
    with _lock:
        b = _new_board(name, kind, board_id)
        if board_path(b["id"]).exists():
            raise ValueError(f"图板 {b['id']} 已存在")
        return save_board(b)


def delete_board(board_id: str) -> None:
    with _lock:
        board_path(board_id).unlink(missing_ok=True)
        image_path(board_id).unlink(missing_ok=True)


def update_board(board_id: str, fn) -> dict:
    """读 → fn(board) 改 → 写，整个过程持锁。"""
    with _lock:
        b = get_board(board_id)
        fn(b)
        return save_board(b)


def set_image(board_id: str, jpeg: bytes, width: int, height: int, source: str, camera: str | None) -> dict:
    with _lock:
        p = image_path(board_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(jpeg)
        os.replace(tmp, p)

        def fn(b: dict) -> None:
            rev = int((b.get("image") or {}).get("rev", 0)) + 1
            b["image"] = {"width": int(width), "height": int(height), "rev": rev, "source": source}
            if camera:
                b["camera"] = camera

        return update_board(board_id, fn)


def set_calibration(board_id: str, calib: dict | None) -> dict:
    """换标定后所有记录的桌面坐标跟着重算（仿真记录的真值不动）。"""

    def fn(b: dict) -> None:
        b["calib"] = calib
        recompute_xy(b)

    return update_board(board_id, fn)


def recompute_xy(b: dict) -> None:
    recs = [r for r in b.get("records", []) if r.get("source") != "sim"]
    if not recs:
        return
    if not b.get("calib"):
        for r in recs:
            r["x"] = r["y"] = None
        return
    xy = apply_h(b["calib"]["H"], np.array([[r["u"], r["v"]] for r in recs]))
    for r, (x, y) in zip(recs, xy, strict=True):
        r["x"], r["y"] = round(float(x), 4), round(float(y), 4)


def add_records(board_id: str, items: list[RecordIn], replace_same_episode: bool = True) -> dict:
    """加点。同一数据集同一条（dataset + episode + kind）重复标注时替换旧点。"""

    def fn(b: dict) -> None:
        recs = b.setdefault("records", [])
        for it in items:
            if replace_same_episode and it.dataset and it.episode is not None:
                recs[:] = [
                    r
                    for r in recs
                    if not (
                        r.get("dataset") == it.dataset
                        and r.get("episode") == it.episode
                        and r.get("kind") == it.kind
                    )
                ]
            if it.sim_uid and any(r.get("sim_uid") == it.sim_uid for r in recs):
                continue
            recs.append(make_record(b, it))

    return update_board(board_id, fn)


def patch_record(board_id: str, rid: str, patch: RecordPatch) -> dict:
    def fn(b: dict) -> None:
        r = next((r for r in b.get("records", []) if r.get("id") == rid), None)
        if r is None:
            raise KeyError(f"没有记录 {rid}")
        data = patch.model_dump(exclude_unset=True)
        if data.pop("clear_outcome", False):
            r["outcome"] = None
        for k in ("kind", "outcome", "model", "note"):
            if data.get(k) is not None:
                r[k] = data[k]
        if r["kind"] == "demo":
            r["outcome"] = None
        if data.get("u") is not None and data.get("v") is not None:
            if r.get("source") == "sim":
                raise ValueError("仿真记录的位置是真值，不能拖动")
            r["u"], r["v"] = round(data["u"], 5), round(data["v"], 5)
            r["x"], r["y"] = _table_xy(b, r["u"], r["v"])

    return update_board(board_id, fn)


def delete_records(board_id: str, ids: list[str] | None = None, kind: str | None = None) -> dict:
    def fn(b: dict) -> None:
        recs = b.get("records", [])
        if ids is not None:
            keep = [r for r in recs if r.get("id") not in set(ids)]
        elif kind:
            keep = [r for r in recs if r.get("kind") != kind]
        else:
            keep = []
        b["records"] = keep
        if b.get("sim") is not None:
            # 删掉的仿真回合不要在下次同步时又导回来
            gone = {r.get("sim_uid") for r in recs if r not in keep and r.get("sim_uid")}
            b["sim"]["skipped"] = sorted(set(b["sim"].get("skipped", [])) | gone)[-5000:]

    return update_board(board_id, fn)


def uv_from_table(board: dict, x: float, y: float) -> tuple[float, float]:
    return _image_uv(board, x, y)
