"""泛化热力图接口：/genmap/*。都不需要连接机械臂（只有"拍仿真底图"要连着 MuJoCo 档案）。

图板：
- GET    /genmap/boards                     图板列表（带示教 / 测试 / 成功数）
- POST   /genmap/boards {name}              新建真机图板
- GET    /genmap/boards/{id}                图板全部内容（底图信息、标定、所有点）
- PATCH  /genmap/boards/{id}                改名字、覆盖半径
- DELETE /genmap/boards/{id}
- GET    /genmap/boards/{id}/image.jpg      底图
- POST   /genmap/boards/{id}/image          设底图：数据集某条的某一帧 / 仿真俯视相机 / 上传图片
- POST   /genmap/boards/{id}/calibration    四点标定（A4 纸等已知尺寸的矩形）；DELETE 取消标定
点：
- POST   /genmap/boards/{id}/records        加点（示教 / 测试，测试带成功 / 失败 / 有人接管）
- PATCH  /genmap/boards/{id}/records/{rid}  改结果、拖动位置
- POST   /genmap/boards/{id}/records/delete 删点（按 id，或按类型清空）
仿真：
- POST   /genmap/sim/sync                   把仿真回合记录导入仿真图板（页面每几秒调一次）
数据集标注：
- POST   /genmap/sample-color               在数据集某帧上点一下方块，取它的颜色
- POST   /genmap/detect                     按颜色在一批数据集条目的第一帧里找方块（给出建议，人确认）
"""

from __future__ import annotations

import base64
import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from . import detect, store
from .geometry import rect_calibration
from .store import RecordIn, RecordPatch

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_DETECT_EPISODES = 400
BG_MAX_WIDTH = 960


def _nf(e: Exception) -> HTTPException:
    return HTTPException(404, str(e).strip("'\""))


def _encode_jpeg(img_rgb, quality: int = 88) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", img_rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise HTTPException(500, "JPEG 编码失败")
    return buf.tobytes()


def _fit_width(img_rgb, max_w: int = BG_MAX_WIDTH):
    import cv2

    h, w = img_rgb.shape[:2]
    if w <= max_w:
        return img_rgb
    return cv2.resize(img_rgb, (max_w, round(h * max_w / w)), interpolation=cv2.INTER_AREA)


def _dataset_frame(repo_id: str, episode: int, camera: str | None, frame_index: int = 0):
    from .. import datasets as dataset_browser
    from ..episode_media import DatasetNotFoundError, EpisodeNotFoundError

    try:
        png = dataset_browser.load_episode_frame_png(repo_id, episode, camera, frame_index, None)
    except (DatasetNotFoundError, EpisodeNotFoundError) as e:
        raise HTTPException(404, str(e)) from e
    return detect.decode_image(png)


# ================================================================== 图板
@router.get("/genmap/boards")
def boards_list() -> dict:
    return {"boards": store.list_boards()}


class NewBoard(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)


@router.post("/genmap/boards")
def boards_create(body: NewBoard) -> dict:
    return store.create_board(body.name, "real")


@router.get("/genmap/boards/{board_id}")
def boards_get(board_id: str) -> dict:
    try:
        return store.get_board(board_id)
    except KeyError as e:
        raise _nf(e) from e


class BoardPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=80)
    coverage_cm: float | None = Field(None, gt=0, le=50)


@router.patch("/genmap/boards/{board_id}")
def boards_patch(board_id: str, body: BoardPatch) -> dict:
    def fn(b: dict) -> None:
        if body.name:
            b["name"] = body.name.strip()
        if body.coverage_cm is not None:
            b["coverage_cm"] = round(body.coverage_cm, 2)

    try:
        return store.update_board(board_id, fn)
    except KeyError as e:
        raise _nf(e) from e


@router.delete("/genmap/boards/{board_id}")
def boards_delete(board_id: str) -> dict:
    try:
        store.board_path(board_id)
    except KeyError as e:
        raise _nf(e) from e
    store.delete_board(board_id)
    return {"ok": True}


@router.get("/genmap/boards/{board_id}/image.jpg")
def boards_image(board_id: str) -> Response:
    try:
        p = store.image_path(board_id)
    except KeyError as e:
        raise _nf(e) from e
    if not p.exists():
        raise HTTPException(404, "这张图板还没有底图")
    return Response(p.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


class ImageBody(BaseModel):
    source: str = Field(..., pattern="^(dataset|sim|upload)$")
    repo_id: str | None = None
    episode: int = 0
    camera: str | None = None
    frame_index: int = 0
    data_b64: str | None = None


def _sim_frame_jpeg(camera: str = "top") -> tuple[bytes, int, int]:
    from ..control.manager import SessionError, session_manager
    from ..control.state import Lifecycle

    prof = session_manager.profile
    if session_manager.lifecycle != Lifecycle.RUNNING or prof is None or prof.backend != "mujoco":
        raise HTTPException(409, "要先在控制台连接 MuJoCo 仿真档案，才能拍仿真底图")
    try:
        res = session_manager.request(
            "sim_frame",
            {"camera": camera, "width": 640, "height": 480, "quality": 88, "hide_cube": True},
            timeout_s=5.0,
        )
    except SessionError as e:
        raise HTTPException(e.status_code, str(e)) from e
    return base64.b64decode(res["jpeg_b64"]), 640, 480


@router.post("/genmap/boards/{board_id}/image")
def boards_set_image(board_id: str, body: ImageBody) -> dict:
    try:
        board = store.get_board(board_id)
    except KeyError as e:
        raise _nf(e) from e
    if body.source == "sim":
        if board.get("kind") != "sim":
            raise HTTPException(409, "只有仿真图板能用仿真底图")
        jpg, w, h = _sim_frame_jpeg(board.get("camera") or "top")
        return store.set_image(board_id, jpg, w, h, "sim", board.get("camera") or "top")
    if board.get("kind") == "sim":
        raise HTTPException(409, "仿真图板的底图只能用仿真俯视相机（点和画面的对应是算出来的）")
    if body.source == "dataset":
        if not body.repo_id:
            raise HTTPException(422, "要选数据集")
        img = _fit_width(_dataset_frame(body.repo_id, body.episode, body.camera, body.frame_index))
        src = f"数据集 {body.repo_id} 第 {body.episode} 条"
    else:
        if not body.data_b64:
            raise HTTPException(422, "没有图片数据")
        raw = body.data_b64.split(",", 1)[-1]
        try:
            img = _fit_width(detect.decode_image(base64.b64decode(raw)))
        except ValueError as e:
            raise HTTPException(422, f"图片读不了：{e}") from e
        src = "上传的图片"
    h, w = img.shape[:2]
    if board.get("image") and board.get("records"):
        ow, oh = board["image"]["width"], board["image"]["height"]
        if abs(ow / oh - w / h) > 0.02:
            raise HTTPException(
                409,
                f"新底图的宽高比（{w}x{h}）和原来的（{ow}x{oh}）不一样，已有的点会对不上。"
                "请用同一个相机、同一分辨率的画面，或者新建一张图板",
            )
    return store.set_image(board_id, _encode_jpeg(img), w, h, src, body.camera)


class CalibBody(BaseModel):
    img_pts: list[list[float]] = Field(..., min_length=4, max_length=4)
    width_mm: float = Field(297.0, gt=0, le=3000)
    height_mm: float = Field(210.0, gt=0, le=3000)


@router.post("/genmap/boards/{board_id}/calibration")
def boards_calibrate(board_id: str, body: CalibBody) -> dict:
    try:
        board = store.get_board(board_id)
    except KeyError as e:
        raise _nf(e) from e
    if board.get("kind") == "sim":
        raise HTTPException(409, "仿真图板的标定是精确算出来的，不用点")
    try:
        cal = rect_calibration(body.img_pts, body.width_mm / 1000.0, body.height_mm / 1000.0)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return store.set_calibration(board_id, cal)


@router.delete("/genmap/boards/{board_id}/calibration")
def boards_uncalibrate(board_id: str) -> dict:
    try:
        board = store.get_board(board_id)
    except KeyError as e:
        raise _nf(e) from e
    if board.get("kind") == "sim":
        raise HTTPException(409, "仿真图板不能取消标定")
    return store.set_calibration(board_id, None)


# ================================================================== 点
class RecordsBody(BaseModel):
    records: list[RecordIn] = Field(..., min_length=1, max_length=2000)


@router.post("/genmap/boards/{board_id}/records")
def records_add(board_id: str, body: RecordsBody) -> dict:
    # 仿真图板也允许手动加点（例如仿真自动判错了，人工补一个结果），桌面坐标由精确标定换算
    try:
        return store.add_records(board_id, body.records)
    except KeyError as e:
        raise _nf(e) from e


@router.patch("/genmap/boards/{board_id}/records/{rid}")
def records_patch(board_id: str, rid: str, body: RecordPatch) -> dict:
    try:
        return store.patch_record(board_id, rid, body)
    except KeyError as e:
        raise _nf(e) from e
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


class DeleteBody(BaseModel):
    ids: list[str] | None = None
    kind: str | None = Field(None, pattern="^(demo|test|all)$")


@router.post("/genmap/boards/{board_id}/records/delete")
def records_delete(board_id: str, body: DeleteBody) -> dict:
    if body.ids is None and body.kind is None:
        raise HTTPException(422, "要么给 ids，要么给 kind（demo / test / all）")
    try:
        return store.delete_records(board_id, body.ids, None if body.kind == "all" else body.kind)
    except KeyError as e:
        raise _nf(e) from e


# ================================================================== 仿真
class SyncBody(BaseModel):
    profile: str | None = None
    refresh_image: bool = False


@router.post("/genmap/sim/sync")
def sim_sync(body: SyncBody | None = None) -> dict:
    """导入仿真回合。不给 profile 时：连着 MuJoCo 档案就用它；否则把所有有记录的档案都导一遍。"""
    from ..control.manager import session_manager
    from ..control.state import Lifecycle
    from .simlog import sync_sim_board

    body = body or SyncBody()
    prof = session_manager.profile
    live = session_manager.lifecycle == Lifecycle.RUNNING and prof is not None and prof.backend == "mujoco"
    profiles: list[tuple[str, str]] = []
    if body.profile:
        scene = prof.sim.scene if live and prof.name == body.profile else "cube_pick"
        profiles.append((body.profile, scene))
    elif live:
        profiles.append((prof.name, prof.sim.scene))
    else:
        d = store.genmap_dir() / "sim_episodes"
        for p in sorted(d.glob("*.jsonl")) if d.exists() else []:
            profiles.append((p.stem, "cube_pick"))

    out = []
    for name, scene in profiles:
        if scene != "cube_pick":
            continue  # 空桌面场景没有方块
        res = sync_sim_board(name, scene)
        board = res["board"]
        if live and prof.name == name and (body.refresh_image or not board.get("image")):
            try:
                jpg, w, h = _sim_frame_jpeg("top")
                board = store.set_image(board["id"], jpg, w, h, "sim", "top")
            except HTTPException as e:
                logger.info("仿真底图没拍成：%s", e.detail)
        out.append({"board_id": board["id"], "added": res["added"], "profile": name})
    return {"live_profile": prof.name if live else None, "synced": out}


# ================================================================== 数据集标注
class SampleBody(BaseModel):
    repo_id: str
    episode: int = 0
    camera: str | None = None
    frame_index: int = 0
    u: float = Field(..., ge=0, le=1)
    v: float = Field(..., ge=0, le=1)


@router.post("/genmap/sample-color")
def sample_color(body: SampleBody) -> dict:
    img = _dataset_frame(body.repo_id, body.episode, body.camera, body.frame_index)
    hsv = detect.sample_color(img, body.u, body.v)
    r, g, b = (int(c) for c in img[int(body.v * (img.shape[0] - 1)), int(body.u * (img.shape[1] - 1))])
    return {"hsv": hsv, "rgb": [r, g, b]}


class DetectBody(BaseModel):
    repo_id: str
    camera: str | None = None
    episodes: list[int] = Field(default_factory=list, max_length=MAX_DETECT_EPISODES)
    frame_index: int = 0
    hsv: list[float] = Field(..., min_length=3, max_length=3)
    tol_h: float = Field(12, gt=0, le=60)
    roi: list[float] | None = Field(None, min_length=4, max_length=4)


@router.post("/genmap/detect")
def detect_episodes(body: DetectBody) -> dict:
    from .. import datasets as dataset_browser

    eps = body.episodes
    if not eps:
        listing = dataset_browser.handle_list_episodes(body.repo_id)
        if not listing.get("success"):
            raise HTTPException(404, listing.get("message") or "数据集读不了")
        eps = [e["episode_index"] for e in listing["episodes"]][:MAX_DETECT_EPISODES]
    results = []
    for ep in eps:
        try:
            img = _dataset_frame(body.repo_id, ep, body.camera, body.frame_index)
            hit = detect.find_blob(img, body.hsv, tol_h=body.tol_h, roi=body.roi)
            results.append({"episode": ep, **(hit or {"u": None, "v": None, "score": 0.0})})
        except HTTPException as e:
            results.append({"episode": ep, "u": None, "v": None, "score": 0.0, "error": e.detail})
        except Exception as e:  # 单条解码失败不影响其它条
            results.append({"episode": ep, "u": None, "v": None, "score": 0.0, "error": str(e)})
    return {"results": results, "found": sum(1 for r in results if r.get("u") is not None)}
