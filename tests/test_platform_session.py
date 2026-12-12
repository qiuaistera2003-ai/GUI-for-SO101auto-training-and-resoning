"""平台骨架：端到端（真的拉起控制进程，模拟臂），走 HTTP 接口和 /ws/platform。

覆盖方案里 M1 的验收：浏览器关掉 → 机器人自动保持；急停可用；原有功能不坏（互斥）。
"""

import threading
import time

import pytest
from fastapi.testclient import TestClient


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


class Operator:
    """假的控制台页面：连上 /ws/platform?role=operator，收到 ping 就回 pong。"""

    def __init__(self, client):
        self.client = client
        self.stop = threading.Event()
        self.statuses: list[dict] = []
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        with self.client.websocket_connect("/ws/platform?role=operator") as ws:
            while not self.stop.is_set():
                msg = ws.receive_json()
                if msg["type"] == "ping":
                    ws.send_json({"type": "pong", "seq": msg["seq"]})
                elif msg["type"] == "status":
                    self.statuses.append(msg["status"])

    def close(self):
        self.stop.set()
        self.th.join(timeout=3)


def wait_for(fn, timeout=3.0, step=0.01):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = fn()
        if v:
            return time.monotonic() - t0
        time.sleep(step)
    raise AssertionError("等待超时")


def status(client):
    return client.get("/platform/status").json()


def test_profiles_and_equivalent_command(client):
    names = {p["name"] for p in client.get("/platform/profiles").json()["profiles"]}
    assert {"sim-default", "fakebus-default", "real-so101"} <= names
    body = client.get("/platform/profiles/sim-default").json()
    body["fps"] = 50
    assert client.put("/platform/profiles/my-sim", json=body).json()["fps"] == 50
    assert client.put("/platform/profiles/bad name", json=body).status_code in (404, 422)
    cmd = client.get("/platform/command", params={"profile": "real-so101", "mode": "teleop_mirror"}).json()
    assert cmd["argv"][0] == "lerobot-teleoperate" and "--robot.id=white_follower_v07" in cmd["argv"]
    assert client.delete("/platform/profiles/my-sim").json()["deleted"]


def test_equivalent_teleop_command_parses_with_lerobot():
    """等价命令要能被已安装 LeRobot 的命令行解析器接受（防止 LeRobot 改参数名）。"""
    import draccus

    from lelab.control.commands import equivalent_command
    from lelab.control.profiles import default_real_profile_template
    from lerobot.scripts.lerobot_teleoperate import TeleoperateConfig

    prof = default_real_profile_template()
    prof.follower.port = "/dev/tty.usbmodemF"
    prof.leader.port = "/dev/tty.usbmodemL"
    argv = equivalent_command(prof, "teleop_mirror")["argv"]
    cfg = draccus.parse(TeleoperateConfig, args=argv[1:])
    assert cfg.robot.port == "/dev/tty.usbmodemF" and cfg.teleop.id == "black_leader_v07" and cfg.fps == 30


def test_full_session_watchdog_and_estop(client):
    op = Operator(client)
    try:
        r = client.post("/platform/session/start", json={"profile": "sim-default"})
        assert r.status_code == 200, r.text
        wait_for(lambda: status(client)["operator"]["ok"])
        assert (
            client.post("/platform/mode", json={"mode": "teleop_mirror"}).json()["control"]["mode"]
            == "teleop_mirror"
        )
        wait_for(
            lambda: (status(client).get("telemetry") or {}).get("state", {}).get("mode") == "teleop_mirror"
        )

        # LeLab 原有功能此时开不了（互斥）
        r = client.post(
            "/move-arm",
            json={"leader_port": "x", "follower_port": "y", "leader_config": "a", "follower_config": "b"},
        )
        assert r.json()["success"] is False and "platform" in r.json()["message"]

        # 关掉控制台页面 → 0.5 s 心跳超时 + 一帧，应在 1 s 内自动暂停
        op.close()
        dt = wait_for(lambda: status(client)["state"] == "paused", timeout=2.0)
        assert dt < 1.0, f"页面关掉 {dt:.2f}s 后才暂停"
        assert status(client)["control"]["pause_reason"] == "operator_lost"
        assert client.post("/platform/resume").status_code == 409

        # 页面回来 → 可以继续
        op = Operator(client)
        wait_for(lambda: status(client)["operator"]["ok"])
        assert client.post("/platform/resume").json()["state"] == "active"

        # 急停：接口快速返回，状态锁存，模式切不了
        r = client.post("/platform/estop", json={"reason": "test"}).json()
        assert r["control"] == "estop" and r["elapsed_ms"] < 300
        assert status(client)["state"] == "estop"
        assert client.post("/platform/mode", json={"mode": "teleop_mirror"}).status_code == 409
        tel1 = status(client)["telemetry"]["target"]
        time.sleep(0.3)
        assert status(client)["telemetry"]["target"] == tel1  # 急停期间目标不再变化
        assert client.post("/platform/estop/reset").json()["control"]["mode"] == "hold"

        # 正常断开
        assert client.post("/platform/session/stop").json()["state"] == "idle"
    finally:
        op.close()


def test_child_crash_becomes_fault_and_resets(client):
    import psutil

    r = client.post("/platform/session/start", json={"profile": "sim-default"})
    assert r.status_code == 200
    pid = r.json()["pid"]
    psutil.Process(pid).kill()  # Windows 上没有 SIGKILL，用 psutil 跨平台强杀
    wait_for(lambda: status(client)["state"] == "fault", timeout=3.0)
    assert "意外退出" in status(client)["fault"]
    assert client.post("/platform/fault/reset").json()["state"] == "idle"


def test_estop_when_idle_is_harmless(client):
    r = client.post("/platform/estop")
    assert r.status_code == 200 and r.json()["control"] is None


def test_start_refused_while_legacy_feature_runs(client, monkeypatch):
    from lelab import teleoperate

    monkeypatch.setattr(teleoperate, "teleoperation_active", True)
    r = client.post("/platform/session/start", json={"profile": "sim-default"})
    assert r.status_code == 409 and "teleoperation" in r.json()["detail"]


def test_fakebus_session_starts(client):
    r = client.post("/platform/session/start", json={"profile": "fakebus-default"})
    assert r.status_code == 200, r.text
    wait_for(lambda: status(client).get("telemetry"))
    assert status(client)["telemetry"]["hw"]["backend"] == "fakebus"
