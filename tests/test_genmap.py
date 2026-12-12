"""泛化热力图（lelab/genmap）：坐标换算、仿真回合记录与分类、图板接口、按颜色找方块。"""

from __future__ import annotations

import base64
import json
import math
import queue
import time

import numpy as np
import pytest

from lelab.genmap import detect, simlog, store
from lelab.genmap.geometry import apply_h, homography, rect_calibration, sim_camera_calibration


# ------------------------------------------------------------------ 坐标换算
def test_homography_roundtrip_and_rect_calibration():
    # 一个透视变形的 A4 纸：四个角在画面里的位置
    img = [[0.30, 0.62], [0.71, 0.60], [0.66, 0.35], [0.35, 0.36]]
    cal = rect_calibration(img, 0.297, 0.210)
    table = apply_h(cal["H"], img)
    assert np.allclose(table, [[0, 0], [0.297, 0], [0.297, 0.21], [0, 0.21]], atol=1e-6)
    # 纸中心：画面里对角线的交点 → 桌面 (0.1485, 0.105)
    c = apply_h(cal["H"], [[0.5, 0.48]])[0]
    back = apply_h(cal["Hinv"], [c])[0]
    assert np.allclose(back, [0.5, 0.48], atol=1e-6)
    with pytest.raises(ValueError):
        rect_calibration([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [0.4, 0.4]], 0.297, 0.21)
    with pytest.raises(ValueError):
        homography([[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 0], [1, 1]])


def test_sim_top_camera_geometry():
    """俯视相机：桌面上离相机越远（x 越大）越靠画面上方，y 越大越靠左（机械臂底座在画面下方）。"""
    cal = sim_camera_calibration("top")
    (u0, v0), (u1, v1), (u2, v2) = apply_h(cal["Hinv"], [[0.22, 0.0], [0.32, 0.0], [0.22, 0.1]])
    assert abs(u0 - 0.5) < 1e-6 and abs(v0 - 0.5) < 1e-6  # 相机正对 (0.22, 0)
    assert v1 < v0 and abs(u1 - u0) < 1e-6
    assert u2 < u0 and abs(v2 - v0) < 1e-6


# ------------------------------------------------------------------ 仿真回合分类
@pytest.mark.parametrize(
    ("drive", "success", "expected"),
    [
        ({"human": 12.0}, True, ("demo", None)),
        ({"policy": 8.0}, True, ("test", "success")),
        ({"policy": 8.0}, False, ("test", "fail")),
        ({"policy": 8.0, "human": 2.0}, True, ("test", "intervened")),
        ({"human": 0.2}, False, None),
        ({}, False, None),
    ],
)
def test_classify(drive, success, expected):
    assert simlog.classify({"drive_s": drive, "success": success}) == expected


def _ep(uid, cube, drive, success, policy=None):
    return {
        "uid": uid,
        "scene": "cube_pick",
        "episode": 1,
        "cube": cube,
        "drive_s": drive,
        "success": success,
        "policy": policy,
        "duration_s": 10.0,
    }


def test_sync_sim_board_imports_once_and_respects_deletes():
    simlog.append_sim_episode("mujoco-cube", _ep("a-1", [0.20, 0.05], {"human": 9.0}, True))
    simlog.append_sim_episode("mujoco-cube", _ep("a-2", [0.25, 0.10], {"policy": 9.0}, True, "act_x"))
    simlog.append_sim_episode("mujoco-cube", _ep("a-3", [0.30, -0.02], {"policy": 9.0}, False, "act_x"))
    simlog.append_sim_episode("mujoco-cube", _ep("a-4", [0.18, 0.08], {"human": 0.1}, False))
    # 写到一半的坏行不影响
    with open(simlog.log_path("mujoco-cube"), "a", encoding="utf-8") as f:
        f.write('{"uid": "broken"')
    res = simlog.sync_sim_board("mujoco-cube")
    b = res["board"]
    assert res["added"] == 3 and b["kind"] == "sim" and b["calib"]["exact"]
    recs = {r["sim_uid"]: r for r in b["records"]}
    assert recs["a-1"]["kind"] == "demo" and recs["a-1"]["outcome"] is None
    assert recs["a-2"]["outcome"] == "success" and recs["a-2"]["model"] == "act_x"
    assert recs["a-3"]["outcome"] == "fail"
    # 真值坐标原样保留；画面坐标和精确标定一致
    u, v = apply_h(b["calib"]["Hinv"], [[0.25, 0.10]])[0]
    assert recs["a-2"]["x"] == 0.25 and math.isclose(recs["a-2"]["u"], u, abs_tol=1e-4)
    assert math.isclose(recs["a-2"]["v"], v, abs_tol=1e-4)

    assert simlog.sync_sim_board("mujoco-cube")["added"] == 0  # 不重复导入
    store.delete_records(b["id"], ids=[recs["a-3"]["id"]])
    assert simlog.sync_sim_board("mujoco-cube")["added"] == 0  # 删掉的不会再导回来
    with pytest.raises(ValueError):
        store.patch_record(b["id"], recs["a-1"]["id"], store.RecordPatch(u=0.1, v=0.1))


# ------------------------------------------------------------------ 图板 / 点
def test_board_records_and_calibration_recompute():
    b = store.create_board("真机 · 俯视", "real")
    b = store.add_records(
        b["id"],
        [
            store.RecordIn(kind="demo", u=0.5, v=0.5, dataset="me/pick", episode=0),
            store.RecordIn(kind="test", u=0.6, v=0.4, outcome="fail"),
        ],
    )
    assert all(r["x"] is None for r in b["records"])  # 没标定：只有画面坐标
    # 同一条数据重新标注：替换，不重复
    b = store.add_records(b["id"], [store.RecordIn(kind="demo", u=0.52, v=0.5, dataset="me/pick", episode=0)])
    assert sum(1 for r in b["records"] if r["kind"] == "demo") == 1
    cal = rect_calibration([[0.2, 0.8], [0.8, 0.8], [0.8, 0.2], [0.2, 0.2]], 0.3, 0.3)
    b = store.set_calibration(b["id"], cal)
    demo = next(r for r in b["records"] if r["kind"] == "demo")
    assert math.isclose(demo["x"], 0.16, abs_tol=1e-3) and math.isclose(demo["y"], 0.15, abs_tol=1e-3)
    # 示教点没有"结果"
    b = store.patch_record(b["id"], demo["id"], store.RecordPatch(outcome="success"))
    assert next(r for r in b["records"] if r["id"] == demo["id"])["outcome"] is None
    assert store.list_boards()[0]["demos"] == 1


def _jpeg(img):
    import cv2

    ok, buf = cv2.imencode(".jpg", img[:, :, ::-1])
    assert ok
    return buf.tobytes()


def test_find_blob_on_synthetic_image():
    img = np.full((240, 320, 3), (200, 190, 170), np.uint8)  # 米色桌面
    img[100:120, 200:220] = (220, 30, 25)  # 红方块，中心 (209.5, 109.5)
    img[10:12, 10:12] = (220, 30, 25)  # 两个像素的噪点
    hsv = detect.sample_color(img, 210 / 319, 110 / 239)
    hit = detect.find_blob(img, hsv)
    assert hit and abs(hit["u"] * 319 - 209.5) < 1 and abs(hit["v"] * 239 - 109.5) < 1
    assert detect.find_blob(img, [60, 200, 200]) is None  # 没有绿色
    # 只在左半边找：找不到
    assert detect.find_blob(img, hsv, roi=[0, 0, 0.5, 1]) is None


# ------------------------------------------------------------------ HTTP
@pytest.fixture()
def http(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("LELAB_PLATFORM_PROFILES_DIR", str(tmp_path / "profiles"))
    from lelab.server import app

    with TestClient(app) as c:
        yield c


def test_http_board_flow(http):
    b = http.post("/genmap/boards", json={"name": "桌面 A"}).json()
    bid = b["id"]
    assert http.get(f"/genmap/boards/{bid}/image.jpg").status_code == 404
    img = np.full((300, 400, 3), 180, np.uint8)
    data = "data:image/jpeg;base64," + base64.b64encode(_jpeg(img)).decode()
    r = http.post(f"/genmap/boards/{bid}/image", json={"source": "upload", "data_b64": data})
    assert r.status_code == 200 and r.json()["image"]["width"] == 400
    assert http.get(f"/genmap/boards/{bid}/image.jpg").content[:2] == b"\xff\xd8"
    assert http.post(f"/genmap/boards/{bid}/image", json={"source": "sim"}).status_code == 409

    r = http.post(
        f"/genmap/boards/{bid}/records",
        json={
            "records": [
                {"kind": "demo", "u": 0.3, "v": 0.4},
                {"kind": "test", "u": 0.7, "v": 0.4, "outcome": "success"},
            ]
        },
    )
    assert r.status_code == 200 and len(r.json()["records"]) == 2
    # 换一张宽高比不同的底图：已有点会对不上，拒绝
    data2 = "data:image/jpeg;base64," + base64.b64encode(_jpeg(np.full((300, 300, 3), 90, np.uint8))).decode()
    r = http.post(f"/genmap/boards/{bid}/image", json={"source": "upload", "data_b64": data2})
    assert r.status_code == 409 and "宽高比" in r.json()["detail"]

    r = http.post(
        f"/genmap/boards/{bid}/calibration",
        json={"img_pts": [[0.1, 0.9], [0.9, 0.9], [0.9, 0.1], [0.1, 0.1]], "width_mm": 297, "height_mm": 210},
    )
    assert r.status_code == 200
    recs = r.json()["records"]
    assert all(rec["x"] is not None for rec in recs)
    test_id = next(rec["id"] for rec in recs if rec["kind"] == "test")
    r = http.patch(f"/genmap/boards/{bid}/records/{test_id}", json={"outcome": "fail"})
    assert next(rec for rec in r.json()["records"] if rec["id"] == test_id)["outcome"] == "fail"
    r = http.patch(f"/genmap/boards/{bid}", json={"coverage_cm": 4.5, "name": "桌面 B"})
    assert r.json()["coverage_cm"] == 4.5 and r.json()["name"] == "桌面 B"
    r = http.post(f"/genmap/boards/{bid}/records/delete", json={"kind": "test"})
    assert [rec["kind"] for rec in r.json()["records"]] == ["demo"]
    assert http.delete(f"/genmap/boards/{bid}/calibration").json()["calib"] is None
    assert any(x["id"] == bid for x in http.get("/genmap/boards").json()["boards"])
    assert http.delete(f"/genmap/boards/{bid}").status_code == 200
    assert http.get(f"/genmap/boards/{bid}").status_code == 404
    assert http.get("/genmap/boards/..%2Fetc").status_code == 404


def test_http_sim_sync_without_session(http):
    simlog.append_sim_episode("my-sim", _ep("z-1", [0.2, 0.05], {"human": 5.0}, True))
    r = http.post("/genmap/sim/sync", json={})
    assert r.status_code == 200
    synced = r.json()["synced"]
    assert synced == [{"board_id": "sim-my-sim", "added": 1, "profile": "my-sim"}]
    assert r.json()["live_profile"] is None


# ------------------------------------------------------------------ 仿真（要装 mujoco）
@pytest.fixture()
def mj():
    from lelab.sim import _default_gl_backend

    _default_gl_backend()
    return pytest.importorskip("mujoco")


def test_world_logs_episodes_with_driver(mj):
    from lelab.sim.world import MujocoWorld

    w = MujocoWorld("cube_pick", seed=1, realtime=False)
    got = []
    w.on_episode_end = got.append
    start = w.cube_pos()
    w.reset_objects()  # 没人开过：不记
    assert got == []
    w.note_driver("human", 3.0)
    w.place_cube(0.21, -0.13)  # 放进目标区（模拟"示教成功"）
    w.step_seconds(0.5)
    assert w.status()["success"]
    w.reset_objects(at=(0.33, -0.04))
    assert len(got) == 1 and got[0]["success"] and got[0]["drive_s"] == {"human": 3.0}
    assert got[0]["success_by"] == "human" and got[0]["cube"] != [round(v, 4) for v in start[:2]]
    assert w.cube_pos()[:2] == pytest.approx((0.33, -0.04), abs=1e-3)
    w.note_driver("policy", 2.0, "act_x")
    w.close()  # 断开时当前回合也收尾
    assert len(got) == 2 and got[1]["cube"] == [0.33, -0.04] and got[1]["policy"] == "act_x"
    assert not got[1]["success"]
    with pytest.raises(ValueError):
        MujocoWorld("cube_pick", realtime=False).reset_objects(at=(2.0, 0.0))


def test_controller_teleop_episode_becomes_demo_point(mj):
    """控制进程里：镜像遥操作一会儿 → 点"新回合（放在某处）"→ 上一回合记成示教点，位置是方块真值。"""
    from lelab.control.process import Controller
    from lelab.control.profiles import default_mujoco_profile

    sent: list[dict] = []
    ctl = Controller(default_mujoco_profile(), sent.append)
    ctl.connect()
    inbox: queue.Queue = queue.Queue()

    def run(sec):
        t0 = time.time()
        while time.time() - t0 < sec:
            inbox.put({"type": "heartbeat", "operator_ok": True})
            ctl.step(inbox)
            time.sleep(1 / 30)

    def cmd(name, **args):
        inbox.put({"type": "heartbeat", "operator_ok": True})
        inbox.put({"type": "cmd", "id": 7, "cmd": name, "args": args})
        ctl.step(inbox)
        return [m for m in sent if m["type"] == "ack"][-1]

    try:
        start = ctl.hw.world.cube_pos()
        run(0.2)
        assert cmd("set_mode", mode="teleop_mirror")["ok"]
        run(1.5)
        ack = cmd("sim", kind="scene_reset", x=0.3, y=0.0)
        assert ack["ok"], ack
        assert ack["result"]["sim"]["cube"] == [0.3, 0.0]
    finally:
        ctl.shutdown()
    lines = simlog.read_sim_episodes(default_mujoco_profile().name)
    assert len(lines) == 1
    ep = lines[0]
    assert ep["drive_s"]["human"] > 1.0 and "policy" not in ep["drive_s"]
    assert ep["cube"] == pytest.approx(list(start[:2]), abs=1e-3)
    b = simlog.sync_sim_board(default_mujoco_profile().name)["board"]
    assert [r["kind"] for r in b["records"]] == ["demo"]


def test_sim_detection_matches_projection(mj):
    """仿真俯视相机：按颜色找到的方块 → 精确标定换回桌面，和真值差不到 1.5 cm（方块 3 cm，有透视）。"""
    from lelab.sim.world import MujocoWorld, SimRenderError

    w = MujocoWorld("cube_pick", realtime=False)
    cal = sim_camera_calibration("top")
    try:
        try:
            w.place_cube(0.12, 0.18)
            w.step_n(10)
            img = w.render("top", 640, 480)
        except SimRenderError:
            pytest.skip("没有可用的 OpenGL")
        u, v = apply_h(cal["Hinv"], [[0.12, 0.18]])[0]
        hsv = detect.sample_color(img, u, v)
        for x, y in [(0.12, 0.18), (0.27, 0.12), (0.35, -0.05), (0.22, 0.07)]:
            w.place_cube(x, y)
            w.step_n(10)
            hit = detect.find_blob(w.render("top", 640, 480), hsv)
            assert hit, (x, y)
            xb, yb = apply_h(cal["H"], [[hit["u"], hit["v"]]])[0]
            assert math.hypot(xb - x, yb - y) < 0.015, (x, y, xb, yb)
        # 底图用的"不画方块"：找不到方块，而且只影响这一帧
        assert detect.find_blob(w.render("top", 640, 480, hide_cube=True), hsv) is None
        assert detect.find_blob(w.render("top", 640, 480), hsv) is not None
    finally:
        w.close()


def test_jsonl_lines_are_valid_json():
    simlog.append_sim_episode("p", {"uid": "q-1", "cube": [0.1, 0.1]})
    line = simlog.log_path("p").read_text(encoding="utf-8").strip()
    assert json.loads(line)["profile"] == "p"
