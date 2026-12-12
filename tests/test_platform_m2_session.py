"""M2 端到端：真的拉起控制进程（模拟臂），走 /platform/m2/* 接口。"""

import time

import pytest
from fastapi.testclient import TestClient

from tests.test_platform_session import Operator, status, wait_for


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LELAB_PLATFORM_PROFILES_DIR", str(tmp_path / "profiles"))
    from lelab.control.manager import session_manager
    from lelab.server import app

    with TestClient(app) as c:
        yield c
        session_manager.stop()
        if session_manager.lifecycle.value == "fault":
            session_manager.reset_fault()


def tel(client):
    return status(client).get("telemetry") or {}


def test_modes_listed_with_module(client):
    modes = {m["name"]: m for m in client.get("/platform/modes").json()["modes"]}
    for name in ("follower_jog", "leader_jog", "reverse_mirror", "freeze", "go_home"):
        assert modes[name]["module"] == "M2"
    assert modes["freeze"]["requires_operator"] is False
    assert modes["leader_jog"]["needs_leader"] is True


def test_pose_endpoints_need_session(client):
    assert client.post("/platform/m2/poses", json={"name": "home"}).status_code == 409
    assert client.post("/platform/m2/go_home", json={"name": "home"}).status_code == 409
    assert client.get("/platform/m2/poses", params={"profile": "sim-default"}).json()["poses"] == {}


def test_jog_save_pose_and_go_home_end_to_end(client):
    op = Operator(client)
    try:
        assert client.post("/platform/session/start", json={"profile": "sim-default"}).status_code == 200
        wait_for(lambda: status(client)["operator"]["ok"] and tel(client).get("follower"))
        client.post("/platform/sim", json={"kind": "leader_script", "args": {"enabled": False}})

        # 1) 把当前（实测）位姿存成"桌面"
        r = client.post("/platform/m2/poses", json={"name": "桌面"})
        assert r.status_code == 200, r.text
        saved = r.json()["pose"]["joints"]
        assert r.json()["pose"]["source"] == "measured"
        poses = client.get("/platform/m2/poses").json()
        assert poses["profile"] == "sim-default" and "桌面" in poses["poses"]

        # 2) 只动从臂：滑块目标 + 末端点动
        assert (
            client.post("/platform/mode", json={"mode": "follower_jog", "args": {"speed": 1.0}}).status_code
            == 200
        )
        r = client.post(
            "/platform/m2/cmd",
            json={"mode": "follower_jog", "name": "goal", "args": {"joints": {"shoulder_pan": 30.0}}},
        )
        assert r.status_code == 200 and r.json()["result"]["goal"]["shoulder_pan"] == 30.0
        r = client.post(
            "/platform/m2/cmd", json={"mode": "follower_jog", "name": "cartesian", "args": {"dz": 0.01}}
        )
        assert r.status_code == 200 and r.json()["result"]["ik"]["ok"]
        # 发给错的模式 → 409
        r = client.post("/platform/m2/cmd", json={"mode": "leader_jog", "name": "stop"})
        assert r.status_code == 409
        wait_for(lambda: abs(tel(client)["follower"]["shoulder_pan"] - 30.0) < 2.0, timeout=4.0)
        assert tel(client)["extra"]["m2"]["mode"] == "follower_jog"

        # 3) 回安全位
        r = client.post("/platform/m2/go_home", json={"name": "桌面", "speed": 1.0})
        assert r.status_code == 200, r.text
        wait_for(lambda: (tel(client).get("extra", {}).get("m2") or {}).get("arrived"), timeout=6.0)
        f = tel(client)["follower"]
        assert abs(f["shoulder_pan"] - saved["shoulder_pan"]) < 3.0
        assert client.post("/platform/m2/go_home", json={"name": "不存在"}).status_code == 404

        # 4) 只动主臂 + 手动力矩
        assert client.post("/platform/mode", json={"mode": "leader_jog"}).status_code == 200
        wait_for(lambda: (tel(client).get("torque") or {}).get("leader") is True)
        assert client.post("/platform/m2/leader_torque", json={"enabled": False}).status_code == 409
        client.post("/platform/mode", json={"mode": "hold"})
        assert client.post("/platform/m2/leader_torque", json={"enabled": False}).status_code == 200

        # 5) 关页面 → 只动从臂自动暂停
        client.post("/platform/mode", json={"mode": "follower_jog"})
        op.close()
        wait_for(lambda: status(client)["state"] == "paused", timeout=2.0)
        r = client.post("/platform/m2/cmd", json={"mode": "follower_jog", "name": "stop"})
        assert r.status_code == 409 and "暂停" in r.json()["detail"]

        assert client.delete("/platform/m2/poses/桌面").json()["deleted"]
    finally:
        op.close()


def test_m2_equivalent_command_notes(client):
    r = client.get("/platform/command", params={"profile": "sim-default", "mode": "follower_jog"}).json()
    assert r["argv"] is None and any("只动从臂" in n for n in r["notes"])


def test_bad_pose_names(client):
    op = Operator(client)
    try:
        client.post("/platform/session/start", json={"profile": "sim-default"})
        wait_for(lambda: tel(client).get("follower"))
        time.sleep(0.1)
        assert client.post("/platform/m2/poses", json={"name": "  "}).status_code == 400
        assert client.post("/platform/m2/poses", json={"name": "a/b"}).status_code == 400
        assert client.post("/platform/m2/poses", json={"name": "主臂位", "arm": "leader"}).status_code == 200
    finally:
        op.close()
