"""M3 推理中心：设置、命令、检查点识别、演示策略 + RTC、在 M1 控制进程里跑策略模式、/inference 接口。

需要 torch + LeRobot（演示策略在 CPU 上跑，几秒）。远程推理的测试另起一个本机推理服务进程，
需要 lerobot[remote]（msgpack）和 zenoh，缺了就跳过。
"""

# No `from __future__ import annotations`: parser.wrap reads the config class off the annotation.
import json
import queue
import socket
import sys
import time
from pathlib import Path

import pytest

from lelab.inference import checkpoints as ckpts, commands, servers
from lelab.inference.settings import (
    PRESETS,
    CameraSpec,
    InferenceSettings,
    SSHSettings,
    apply_preset,
    load_settings,
    save_settings,
)

FAST = {"latency_ms": 20.0, "latency_jitter_ms": 0.0}


@pytest.fixture(autouse=True)
def _inference_home(tmp_path, monkeypatch):
    """推理设置和演示检查点都写到临时目录，不碰 ~/.cache。"""
    monkeypatch.setenv("LELAB_PLATFORM_INFERENCE_DIR", str(tmp_path / "inference"))
    yield
    servers.shutdown_all()


@pytest.fixture(scope="module")
def demo_ckpt(tmp_path_factory) -> Path:
    from lelab.inference.demo.checkpoint import make_demo_checkpoint

    out = tmp_path_factory.mktemp("ckpt") / "lelab-demo"
    make_demo_checkpoint(
        out, cameras={"front": (240, 320)}, latency_ms=FAST["latency_ms"], latency_jitter_ms=0.0
    )
    return out


def _settings(ckpt: Path, **kw) -> InferenceSettings:
    s = InferenceSettings(
        checkpoint=str(ckpt), device="cpu", task="把方块搬到右边", cameras=[CameraSpec(name="front")]
    )
    s.server.device = "cpu"
    for k, v in kw.items():
        setattr(s, k, v)
    return s


# ------------------------------------------------------------------ 设置
def test_presets_and_ssh_parse():
    s = InferenceSettings()
    smooth = apply_preset(s, "smooth")
    assert (
        smooth.rtc.enabled and smooth.rtc.execution_horizon == PRESETS["smooth"]["rtc"]["execution_horizon"]
    )
    assert smooth.remote.mode == "rtc_guided"
    off = apply_preset(s, "off")
    assert not off.rtc.enabled and off.remote.mode == "chunk"
    with pytest.raises(ValueError):
        apply_preset(s, "nope")
    assert SSHSettings.parse_command("ssh -p 23456 root@connect.westb.seetacloud.com") == {
        "port": 23456,
        "user": "root",
        "host": "connect.westb.seetacloud.com",
    }


def test_endpoints_and_save_roundtrip():
    s = InferenceSettings(location="local_server")
    s.server.port = 7500
    assert s.is_remote and s.effective_endpoint() == "tcp/127.0.0.1:7500"
    s.location = "cloud"
    s.ssh.local_port = 17000
    assert s.effective_endpoint() == "tcp/127.0.0.1:17000"
    s.location = "local"
    assert not s.is_remote
    save_settings("unit-test", s)
    assert load_settings("unit-test").ssh.local_port == 17000
    with pytest.raises(ValueError):
        save_settings("../evil", s)


def test_default_settings_for_sim_use_demo():
    s = load_settings("sim-default", "sim")
    assert s.checkpoint.endswith("lelab-demo") and s.cameras[0].source == "sim"
    real = load_settings("real-so101", "real")
    assert real.checkpoint == "" and {c.source for c in real.cameras} == {"opencv"}


# ------------------------------------------------------------------ 检查点识别
def test_inspect_checkpoints(demo_ckpt, tmp_path):
    info = ckpts.inspect(demo_ckpt)
    assert info["ok"] and info["type"] == "lelab_demo" and info["supports_rtc"] and info["chunk_size"] == 50
    assert info["cameras"] == {"front": [3, 240, 320]} and info["demo"]
    # openpi（JAX）格式：明确说不支持，而不是加载时报一堆错
    op = tmp_path / "pi05_libero"
    (op / "params").mkdir(parents=True)
    (op / "_CHECKPOINT_METADATA").write_text("{}")
    r = ckpts.inspect(op)
    assert not r["ok"] and r["kind"] == "openpi"
    assert ckpts.inspect(tmp_path / "missing")["error"]
    assert ckpts.inspect("lerobot/smolvla_base")["kind"] == "hub"
    found = ckpts.scan([demo_ckpt.parent])
    assert [c["type"] for c in found] == ["lelab_demo"]


# ------------------------------------------------------------------ 等价命令能被 LeRobot 解析
@pytest.mark.parametrize("variant", ["rtc", "sync", "cloud"])
def test_rollout_argv_parses_with_lerobot(monkeypatch, demo_ckpt, variant):
    import lerobot.scripts.lerobot_rollout as lerobot_rollout

    s = _settings(demo_ckpt)
    if variant == "sync":
        s.engine = "sync"
    if variant == "cloud":
        s.location = "cloud"
        s.remote.mode = "rtc_guided"
        s.ssh.local_port = 17447
    s.cameras = [CameraSpec(name="front", source="opencv", index_or_path="0", width=640, height=480)]
    argv = commands.rollout_argv(s, fps=30, follower_port="COM5", follower_id="white_follower")

    parsed = []

    class _StopBeforeHardwareError(Exception):
        pass

    def stop(cfg, _ev):
        parsed.append(cfg)
        raise _StopBeforeHardwareError

    monkeypatch.setattr(lerobot_rollout, "build_rollout_context", stop)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(_StopBeforeHardwareError):
        lerobot_rollout.main()
    (cfg,) = parsed
    assert cfg.robot.port == "COM5" and cfg.robot.id == "white_follower" and cfg.fps == 30
    assert set(cfg.robot.cameras) == {"front"}
    inf = cfg.inference
    if variant == "rtc":
        assert inf.type == "rtc" and inf.rtc.enabled and inf.rtc.execution_horizon == s.rtc.execution_horizon
    elif variant == "sync":
        assert inf.type == "sync"
    else:
        assert (
            inf.type == "remote"
            and inf.endpoint == "tcp/127.0.0.1:17447"
            and str(getattr(inf.mode, "value", inf.mode)) == "rtc_guided"
        )


def test_server_yaml_parses_with_lerobot(demo_ckpt, tmp_path):
    import draccus

    from lerobot.remote_inference import ServerConfig

    s = _settings(demo_ckpt, location="local_server")
    s.remote.mode = "rtc_guided"
    f = tmp_path / "server.yaml"
    f.write_text(commands.to_yaml(commands.server_config(s, fps=30)), encoding="utf-8")
    cfg = draccus.parse(ServerConfig, config_path=str(f), args=[])
    assert cfg.deployment == "so101" and cfg.model.repo_or_path == str(demo_ckpt)
    d = commands.describe(_settings(demo_ckpt, location="cloud"), fps=30)
    assert "-L 127.0.0.1:17447:127.0.0.1:7447" in d["tunnel_shell"]


# ------------------------------------------------------------------ 演示策略 + RTC
def test_demo_rtc_makes_seams_continuous(demo_ckpt):
    """同一个旧块、同样的延迟：开 RTC 引导时新块开头贴着旧块，关掉时会跳。"""
    import torch

    import lelab.inference.demo  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class

    cfg = PreTrainedConfig.from_pretrained(demo_ckpt)
    cfg.device = "cpu"
    cfg.latency_ms = 0.0
    policy = get_policy_class(cfg.type).from_pretrained(demo_ckpt, config=cfg)
    policy.eval()
    from lerobot.policies.rtc import RTCConfig

    policy.config.rtc_config = RTCConfig(enabled=True, execution_horizon=10)
    policy.init_rtc_processor()

    std = policy.action_std.view(-1)  # 动作是归一化的，乘 std 换回度
    batch = {"observation.state": torch.zeros(1, 6), "observation.images.front": torch.zeros(1, 3, 240, 320)}
    s, d = 10, 5
    off, on = [], []
    for trial in range(6):
        g = torch.Generator().manual_seed(trial)
        prev = policy.predict_action_chunk(batch, noise=torch.randn(1, 50, 6, generator=g))[0]
        left = prev[s:]
        noise = torch.randn(1, 50, 6, generator=g)
        new_off = policy.predict_action_chunk(batch, noise=noise.clone())[0]
        new_on = policy.predict_action_chunk(
            batch, noise=noise.clone(), inference_delay=d, prev_chunk_left_over=left.unsqueeze(0)
        )[0]
        off.append(float(((new_off[d] - left[d]) * std)[:5].abs().max()))
        on.append(float(((new_on[d] - left[d]) * std)[:5].abs().max()))
    # 单次离线对比：引导把接缝从十几度压到几度以内（实际运行中相邻块的接缝在 0.1° 量级，见远程测试）
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    assert med(off) > 5.0, off
    assert med(on) < med(off) / 3, (on, off)


# ------------------------------------------------------------------ 在 M1 控制进程里跑
class _Ctl:
    def __init__(self):
        from lelab.control.process import Controller
        from lelab.control.profiles import default_sim_profile

        self.sent: list[dict] = []
        self.ctl = Controller(default_sim_profile(), self.sent.append)
        self.ctl.connect()
        self.inbox: queue.Queue = queue.Queue()
        self._id = 0

    def run(self, sec: float):
        t0 = time.time()
        while time.time() - t0 < sec:
            self.inbox.put({"type": "heartbeat", "operator_ok": True})
            self.ctl.step(self.inbox)
            time.sleep(1 / 30)

    def cmd(self, cmd_name: str, **args) -> dict:
        self._id += 1
        self.inbox.put({"type": "heartbeat", "operator_ok": True})
        self.inbox.put({"type": "cmd", "id": self._id, "cmd": cmd_name, "args": args})
        self.ctl.step(self.inbox)
        return [m for m in self.sent if m["type"] == "ack" and m["id"] == self._id][-1]

    def tel(self) -> dict:
        return [m for m in self.sent if m["type"] == "telemetry"][-1]

    def inf(self) -> dict:
        return self.tel()["extra"].get("inference", {})

    def wait_ready(self, timeout=60.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.run(0.2)
            if self.inf().get("phase") in ("ready", "failed"):
                return self.inf()
        raise AssertionError(f"推理没有就绪：{self.inf()}")

    def events(self):
        return [m["msg"] for m in self.sent if m["type"] == "event"]

    def close(self):
        self.ctl.shutdown() if hasattr(self.ctl, "shutdown") else None


@pytest.mark.parametrize("engine", ["rtc", "sync"])
def test_policy_mode_in_controller(demo_ckpt, engine):
    c = _Ctl()
    try:
        s = _settings(demo_ckpt, engine=engine)
        ack = c.cmd("set_mode", mode="policy", args={"settings": s.model_dump(mode="json")})
        assert ack["ok"], ack
        inf = c.wait_ready()
        assert inf["phase"] == "ready", inf
        start = dict(c.tel()["follower"])
        c.run(4.0)
        inf = c.inf()
        assert inf["counters"]["dispatched"] > 60 and inf["counters"]["chunks"] >= 2
        assert inf["counters"]["starved"] <= 2
        moved = max(abs(c.tel()["follower"][k] - start[k]) for k in start)
        assert moved > 3.0, "从臂应该被策略带着动"
        sched = inf["schedule"]
        assert sched["H"] == 50 and sched["d"] is not None
        assert inf["latency"]["p50_ms"] > 10
        # 运行中改任务（与 M2 一致的 mode_cmd）
        ack = c.cmd("mode_cmd", mode="policy", name="set_task", args={"task": "放回左边"})
        assert ack["ok"] and ack["result"]["result"] == {"changed": True}
        assert c.inf()["task"] == "放回左边"
        # 暂停：不出动作，会话保留
        assert c.cmd("pause")["ok"]
        c.run(0.5)
        held = dict(c.ctl.last_sent)
        c.run(0.5)
        assert c.ctl.last_sent == held and c.inf()["phase"] == "ready"
        # 暂停时 mode_cmd 被拒绝（和 M2 规则一致）
        assert not c.cmd("mode_cmd", mode="policy", name="reset")["ok"]
        n0 = c.inf()["counters"]["dispatched"]
        assert c.cmd("resume")["ok"]
        c.run(2.0)
        assert c.inf()["counters"]["dispatched"] > n0
        # 急停：退出推理模式，遥测里不再有推理
        assert c.cmd("estop", reason="test")["ok"]
        c.run(0.3)
        assert c.tel()["state"]["phase"] == "estop" and "inference" not in c.tel()["extra"]
    finally:
        c.close()


def test_policy_failure_requests_pause(tmp_path):
    c = _Ctl()
    try:
        s = _settings(tmp_path / "does-not-exist")
        assert c.cmd("set_mode", mode="policy", args={"settings": s.model_dump(mode="json")})["ok"]
        inf = c.wait_ready(30)
        assert inf["phase"] == "failed" and inf["error"]
        c.run(0.3)
        assert c.tel()["state"]["phase"] == "paused"
        assert any("推理加载失败" in e for e in c.events())
    finally:
        c.close()


def test_policy_equivalent_command_registered():
    from lelab.control.commands import equivalent_command
    from lelab.control.profiles import default_sim_profile

    r = equivalent_command(default_sim_profile(), "policy")
    assert r["argv"][0] == "lerobot-rollout" and any(a.startswith("--inference.type=") for a in r["argv"])


# ------------------------------------------------------------------ /inference 接口
def test_inference_api(client, demo_ckpt):
    r = client.get("/inference/settings/sim-default")
    assert r.status_code == 200
    body = r.json()
    assert body["backend"] == "sim" and set(body["presets"]) == {"smooth", "reactive", "off"}
    s = body["settings"]
    s["checkpoint"] = str(demo_ckpt)
    s["task"] = "测试"
    assert client.put("/inference/settings/sim-default", json=s).status_code == 200
    assert client.get("/inference/settings/sim-default").json()["settings"]["task"] == "测试"
    assert client.put("/inference/settings/sim-default", json={"location": "mars"}).status_code == 422
    r = client.post("/inference/settings/sim-default/preset", json={"preset": "reactive"})
    assert r.status_code == 200 and r.json()["settings"]["rtc"]["execution_horizon"] == 8
    assert client.post("/inference/settings/sim-default/preset", json={"preset": "x"}).status_code == 400
    assert client.get("/inference/settings/nope").status_code == 404

    info = client.post("/inference/checkpoints/inspect", json={"path": str(demo_ckpt)}).json()
    assert info["type"] == "lelab_demo"
    assert client.post("/inference/ssh/parse", json={"command": "ssh -p 2 root@h"}).json() == {
        "port": 2,
        "user": "root",
        "host": "h",
    }
    cmd = client.get("/inference/command/sim-default").json()
    assert cmd["client_argv"][0] == "lerobot-rollout"
    assert client.post("/inference/probe", json={"profile": "sim-default"}).json()["ok"] is False
    # 没连接就开始推理：409，提示先连接
    r = client.post("/inference/start", json={"profile": "sim-default"})
    assert r.status_code == 409 and "连接" in r.json()["detail"]
    st = client.get("/inference/servers").json()
    assert st["local_server"]["state"] == "stopped" and st["tunnel"]["state"] == "stopped"


def test_demo_checkpoint_endpoint(client):
    r = client.post("/inference/demo-checkpoint", json={"profile": "sim-default", "latency_ms": 10})
    assert r.status_code == 200 and r.json()["type"] == "lelab_demo"
    found = client.get("/inference/checkpoints").json()["checkpoints"]
    assert any(c["type"] == "lelab_demo" for c in found)


# ------------------------------------------------------------------ 远程：本机推理服务
def _free_port() -> int:
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


@pytest.mark.parametrize("mode", ["rtc_guided", "chunk"])
def test_remote_via_local_server(demo_ckpt, mode):
    pytest.importorskip("msgpack", reason="需要 lerobot[remote]")
    pytest.importorskip("zenoh", reason="需要 eclipse-zenoh")
    from lelab.inference.session import InferenceSession

    s = _settings(demo_ckpt, location="local_server")
    s.server.port = _free_port()
    s.remote.mode = mode
    try:
        servers.start_local_server(s, fps=30)
        t0 = time.time()
        while servers.local_server.status()["state"] == "starting" and time.time() - t0 < 60:
            time.sleep(0.2)
        st = servers.local_server.status()
        assert st["state"] == "ready", st["logs"][-5:]
        pr = servers.probe(s, n=3)
        assert pr["ok"] and pr["capabilities"]["modes"] == [mode], pr

        sess = InferenceSession(s, fps=30, backend="sim", emit=lambda *_: None)
        q = {
            f"{j}.pos": 0.0
            for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
        }
        sess.start()
        t0 = time.time()
        while time.time() - t0 < 6:
            a = sess.tick(q)
            if a:
                for k in q:
                    q[k] += max(-6.0, min(6.0, a[k] - q[k]))
            time.sleep(1 / 30)
        tel = sess.telemetry()
        sess.close()
        assert tel["phase"] == "ready", tel["error"]
        assert tel["policy"]["type"] == "lelab_demo" and tel["remote"]["modes"] == [mode]
        assert tel["counters"]["chunks"] >= 2 and tel["counters"]["starved"] <= 2
        if mode == "rtc_guided":
            seams = [x["jump"] for x in tel["seams"][1:]]
            assert seams and max(seams) < 2.0, seams
        json.dumps(tel)  # 遥测要能序列化发给页面
    finally:
        servers.local_server.stop()
