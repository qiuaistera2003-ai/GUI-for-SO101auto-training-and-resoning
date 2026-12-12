"""M4 接管续训：和 LeRobot dagger 的对应、控制进程里的接管流程、录制、合并、微调命令、/hil 接口。

需要 torch + LeRobot。控制流程在模拟臂上跑（几秒一个），演示策略在 CPU 上推理。
"""

# No `from __future__ import annotations`: parser.wrap reads the config class off the annotation.
import json
import queue
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from lelab.hil import commands as hil_commands, pipeline, store
from lelab.hil.mode import TRANSITIONS
from lelab.hil.recorder import INTERVENTION_FEATURE, EpisodeRecorder
from lelab.inference import servers
from lelab.inference.settings import CameraSpec, InferenceSettings

REPO = Path(__file__).parent.parent
FLAW = [0.0, 0.0, 0.0, 12.0, 0.0, 0.0]  # 腕俯仰偏 12°


@pytest.fixture(autouse=True)
def _homes(tmp_path, monkeypatch):
    monkeypatch.setenv("LELAB_PLATFORM_INFERENCE_DIR", str(tmp_path / "inference"))
    monkeypatch.setenv("LELAB_PLATFORM_HIL_DIR", str(tmp_path / "hil"))
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "lerobot"))
    yield
    servers.shutdown_all()


@pytest.fixture(scope="module")
def flawed_ckpt(tmp_path_factory) -> Path:
    from lelab.inference.demo.checkpoint import make_demo_checkpoint

    out = tmp_path_factory.mktemp("ckpt") / "lelab-demo-flawed"
    make_demo_checkpoint(
        out, cameras={"front": (240, 320)}, latency_ms=20.0, latency_jitter_ms=0.0, flaw_deg=FLAW
    )
    return out


def _settings(ckpt: Path) -> InferenceSettings:
    s = InferenceSettings(
        checkpoint=str(ckpt), device="cpu", task="把方块搬到右边", cameras=[CameraSpec(name="front")]
    )
    s.server.device = "cpu"
    return s


# ------------------------------------------------------------------ 和 LeRobot dagger 一致
def test_transitions_match_lerobot_dagger():
    from lerobot.rollout.strategies.dagger import _DAGGER_TRANSITIONS

    theirs = {(p.value, ev): q.value for (p, ev), q in _DAGGER_TRANSITIONS.items()}
    assert theirs == TRANSITIONS


def test_intervention_feature_matches_lerobot():
    from lerobot.rollout.configs import DAggerStrategyConfig

    assert DAggerStrategyConfig.extra_dataset_features(
        DAggerStrategyConfig.__new__(DAggerStrategyConfig)
    ) == (INTERVENTION_FEATURE)


@pytest.mark.parametrize("record_mode", ["corrections", "all"])
def test_dagger_argv_parses_with_lerobot(monkeypatch, flawed_ckpt, record_mode):
    import lerobot.scripts.lerobot_rollout as lerobot_rollout
    from lelab.control.profiles import default_sim_profile

    prof = default_sim_profile()
    prof.follower.port, prof.leader.port = "COM5", "COM6"
    prof.follower.calibration, prof.leader.calibration = "white_follower.json", "black_leader.json"
    s = _settings(flawed_ckpt)
    s.cameras = [CameraSpec(name="front", source="opencv", index_or_path="0", width=640, height=480)]
    hil = store.HilSettings(record_mode=record_mode, num_episodes=7)
    argv = hil_commands.dagger_argv_for(prof, s, hil, dataset_repo_id="me/rollout_hil_test")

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
    assert cfg.strategy.type == "dagger"
    assert cfg.strategy.num_episodes == 7
    assert cfg.strategy.record_autonomous == (record_mode == "all")
    # so100_leader / so101_leader 在 LeRobot 里是同一个配置类注册了两个名字，type 读出来是哪个都行
    assert type(cfg.teleop).__name__ == "SOLeaderTeleopConfig"
    assert cfg.teleop.port == "COM6" and cfg.teleop.id == "black_leader"
    assert cfg.robot.port == "COM5" and cfg.robot.id == "white_follower"
    assert cfg.dataset.repo_id == "me/rollout_hil_test" and cfg.dataset.single_task == "把方块搬到右边"


def test_edit_dataset_argv_parses_with_lerobot(monkeypatch):
    import lerobot.scripts.lerobot_edit_dataset as ed

    got = []
    monkeypatch.setattr(ed, "handle_merge", got.append)
    monkeypatch.setattr(ed, "handle_remove_feature", got.append)
    for argv in (
        hil_commands.remove_feature_argv("local/a", "/d/a", "local/a_clean", "/d/a_clean"),
        hil_commands.merge_argv(["local/a", "local/b"], ["/d/a", "/d/b"], "local/m", "/d/m"),
    ):
        monkeypatch.setattr(sys, "argv", argv)
        ed.edit_dataset()
    rm, mg = got
    assert rm.operation.feature_names == ["intervention"] and rm.new_repo_id == "local/a_clean"
    assert mg.operation.repo_ids == ["local/a", "local/b"] and mg.operation.roots == ["/d/a", "/d/b"]


def test_finetune_argv_parses_with_lerobot(monkeypatch, flawed_ckpt):
    import lerobot.scripts.lerobot_train  # noqa: F401
    from lelab.train import build_training_command
    from lerobot.configs import parser
    from lerobot.configs.train import TrainPipelineConfig

    @parser.wrap()
    def _parse(cfg: TrainPipelineConfig) -> TrainPipelineConfig:
        return cfg

    req = pipeline.build_finetune_request(
        checkpoint=str(flawed_ckpt),
        dataset_repo_id="local/m",
        dataset_root="/d/m",
        steps=100,
        batch_size=8,
        num_workers=0,
        device="cpu",
        lr=None,
    )
    cmd = build_training_command(req, "/tmp/out")
    assert cmd[cmd.index("--policy.path") + 1] == str(flawed_ckpt)
    assert not any(a.startswith("--policy.type") for a in cmd)
    monkeypatch.setattr(sys, "argv", ["lerobot-train", *cmd[3:]])
    cfg = _parse()
    cfg.validate()  # lerobot-train 也是在这里按 --policy.path 读检查点的配置
    assert cfg.policy.type == "lelab_demo" and cfg.policy.pretrained_path == flawed_ckpt
    assert cfg.steps == 100 and cfg.dataset.repo_id == "local/m"


# ------------------------------------------------------------------ 在 M1 控制进程里接管
class _Ctl:
    def __init__(self):
        from lelab.control.process import Controller
        from lelab.control.profiles import default_sim_profile

        self.sent: list[dict] = []
        self.ctl = Controller(default_sim_profile(), self.sent.append)
        self.ctl.connect()
        self.inbox: queue.Queue = queue.Queue()
        self._id = 0

    def run(self, sec: float, *, heartbeat: bool = True):
        t0 = time.time()
        while time.time() - t0 < sec:
            if heartbeat:
                self.inbox.put({"type": "heartbeat", "operator_ok": True})
            self.ctl.step(self.inbox)
            time.sleep(1 / 30)

    def cmd(self, cmd_name: str, **args) -> dict:
        self._id += 1
        self.inbox.put({"type": "heartbeat", "operator_ok": True})
        self.inbox.put({"type": "cmd", "id": self._id, "cmd": cmd_name, "args": args})
        self.ctl.step(self.inbox)
        return [m for m in self.sent if m["type"] == "ack" and m["id"] == self._id][-1]

    def ev(self, name: str, **args) -> dict:
        return self.cmd("mode_cmd", mode="hil", name=name, args=args)

    def tel(self) -> dict:
        return [m for m in self.sent if m["type"] == "telemetry"][-1]

    def hil(self) -> dict:
        return self.tel()["extra"]["hil"]

    def wait(self, pred, timeout: float, what: str):
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.run(0.2)
            if pred():
                return
        raise AssertionError(f"等不到：{what}")

    def events(self) -> list[str]:
        return [m["msg"] for m in self.sent if m["type"] == "event"]

    def hand(self, wrist_delta: float):
        goal = {f"{k}.pos": v for k, v in self.tel()["follower"].items()}
        goal["wrist_flex.pos"] += wrist_delta
        assert self.cmd("sim", kind="leader_hand", goals=[goal], speed=40)["ok"]


def _start(c: _Ctl, ckpt: Path, root: Path, **hil) -> None:
    args = {
        "settings": _settings(ckpt).model_dump(mode="json"),
        "hil": store.HilSettings(**hil).model_dump(mode="json"),
        "session_id": "t1",
        "round": 1,
        "checkpoint": str(ckpt),
        "dataset_repo_id": "local/hil_t1",
        "dataset_root": str(root),
    }
    ack = c.cmd("set_mode", mode="hil", args=args)
    assert ack["ok"], ack
    c.wait(lambda: c.tel()["extra"].get("inference", {}).get("phase") in ("ready", "failed"), 60, "推理就绪")
    assert c.tel()["extra"]["inference"]["phase"] == "ready", c.tel()["extra"]["inference"]


def _pause_and_align(c: _Ctl):
    assert c.ev("pause_resume")["ok"]
    c.run(0.1)
    assert c.hil()["phase"] == "paused"
    c.wait(lambda: (c.hil()["align"] or {}).get("ok"), 10, "主臂对齐到从臂")


def test_hil_session_in_controller(flawed_ckpt, tmp_path):
    root = tmp_path / "lerobot" / "local" / "hil_t1"
    c = _Ctl()
    _start(c, flawed_ckpt, root, num_episodes=5, min_correction_s=0.5)
    c.run(1.0)
    assert c.hil()["phase"] == "autonomous"
    assert c.tel()["torque"]["leader"] is False  # 自主时主臂卸力

    # 自主时不能直接开始纠正（和 LeRobot 一样：要先暂停）
    r = c.ev("correction")
    assert not r["ok"] and "自主" in r["error"]

    # 暂停：从臂停住，主臂上力并被带到从臂位置；没对齐前不许开始纠正
    assert c.ev("pause_resume")["ok"]
    c.run(0.1)
    align = c.hil()["align"]
    assert c.tel()["torque"]["leader"] is True
    if align and not align["ok"]:
        assert not c.ev("correction")["ok"]
    c.wait(lambda: (c.hil()["align"] or {}).get("ok"), 10, "主臂对齐到从臂")
    held = dict(c.ctl.last_sent)
    c.run(0.5)
    assert c.ctl.last_sent == held, "暂停时从臂不动"

    # 纠正 1：人手把腕俯仰往回扳，从臂跟着；结束后存成一条，帧都标了 intervention
    assert c.ev("correction")["ok"]
    c.run(0.1)
    assert c.hil()["phase"] == "correcting" and c.tel()["torque"]["leader"] is False
    w0 = c.tel()["follower"]["wrist_flex"]
    c.hand(-12)
    c.run(1.5)
    assert c.tel()["follower"]["wrist_flex"] < w0 - 6, "从臂应跟着主臂走"
    assert c.ev("correction")["ok"]
    c.wait(lambda: c.hil()["recorder"]["episodes"] == 1, 30, "第一条存盘")

    # 纠正 2：太短，当作误触放弃（不算一次干预）
    assert c.ev("correction")["ok"]
    c.run(0.1)
    assert c.ev("correction")["ok"]
    c.run(0.3)
    assert c.hil()["stats"]["discarded"] == 1

    # 纠正 3：平台暂停（如看门狗）时进行中的纠正被丢弃，主臂重新上力
    c.hand(0)
    assert c.ev("correction")["ok"]
    c.run(0.8)
    assert c.cmd("pause")["ok"]
    c.run(0.3)
    assert c.hil()["stats"]["discarded"] == 2 and c.tel()["torque"]["leader"] is True
    assert c.cmd("resume")["ok"]
    c.run(0.2)
    assert c.hil()["phase"] == "paused"  # 平台恢复后回到 DAgger 的暂停，要人决定下一步

    # 继续自主 → 结束：数据集收尾
    assert c.ev("pause_resume")["ok"]
    c.run(1.0)
    st = c.hil()["stats"]
    assert st["interventions"] == 2 and st["auto_s"] > 0.5 and st["mtbi_s"] is not None
    kinds = [s["kind"] for s in c.hil()["segments"]]
    assert {"autonomous", "paused", "correcting", "hold"} <= set(kinds)
    assert c.ev("finish")["ok"]
    c.run(0.3)
    assert c.hil()["finished"]
    assert not c.ev("pause_resume")["ok"]
    c.wait(lambda: c.hil()["recorder"]["finalized"], 30, "数据集收尾")
    assert c.cmd("set_mode", mode="hold")["ok"]

    info = json.loads((root / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 1 and info["features"]["intervention"]["dtype"] == "bool"
    assert info["robot_type"] == "so101_follower"
    assert pipeline.intervention_frames("local/hil_t1") == info["total_frames"]
    rec = store.load_session("t1")
    assert rec["finished"] and rec["dataset"] == "local/hil_t1" and rec["stats"]["episodes"] == 1
    seg = next(s for s in rec["segments"] if s["kind"] == "correcting" and s.get("saved"))
    assert seg["trace"], "纠正段应带关节轨迹"


def test_estop_during_correction_discards_it(flawed_ckpt, tmp_path):
    root = tmp_path / "lerobot" / "local" / "hil_t1"
    c = _Ctl()
    _start(c, flawed_ckpt, root)
    _pause_and_align(c)
    assert c.ev("correction")["ok"]
    c.hand(-10)
    c.run(1.0)
    assert c.cmd("estop", reason="test")["ok"]
    c.run(0.3)
    assert c.tel()["state"]["phase"] == "estop" and "hil" not in c.tel()["extra"]
    assert any("急停：进行中的这段纠正已丢弃" in e for e in c.events())
    rec = store.load_session("t1")
    assert rec["finished"] and rec["stats"]["episodes"] == 0 and rec["stats"]["discarded"] == 1


def test_manual_leader_torque_refused_in_hil(flawed_ckpt, tmp_path):
    c = _Ctl()
    _start(c, flawed_ckpt, tmp_path / "lerobot" / "local" / "hil_t1")
    r = c.cmd("leader_torque", on=True)
    assert not r["ok"]
    assert c.cmd("set_mode", mode="hold")["ok"]


# ------------------------------------------------------------------ 录制 / 合并 / 微调
def _record(repo_id: str, root: Path, episodes: int, frames: int) -> None:
    rec = EpisodeRecorder(repo_id, root, fps=30, camera_shapes={"front": (240, 320)}, emit=lambda *_: None)
    rec.start()
    for _ in range(episodes):
        for i in range(frames):
            q = {f"{j}.pos": float(i) for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")}
            rec.add(q, q, {"front": np.zeros((240, 320, 3), np.uint8)}, intervention=True, task="t")
        rec.save()
    rec.close(save_pending=False)
    rec.join(60)
    assert rec.finalized and rec.error is None


def test_merge_and_finetune_closes_the_loop(flawed_ckpt, tmp_path):
    """原示教集 + 一份接管数据 → 合并（去掉 intervention 列）→ 从缺陷模型微调 → 学到的偏置把缺陷抵回去。"""
    import os

    from lelab.episode_media import lerobot_cache_root
    from lelab.train import build_training_command

    base = pipeline.make_demo_dataset("local/demo_base", {"front": (240, 320)}, episodes=2)
    assert base["episodes"] == 2
    _record("local/hil_a", lerobot_cache_root() / "local" / "hil_a", episodes=2, frames=15)
    assert pipeline.check_compatible(["local/demo_base", "local/hil_a"]) == []

    loop = store.load_loop("sim-default")
    store.current_round(loop, str(flawed_ckpt))
    store.save_loop("sim-default", loop)
    job = pipeline.start_merge("sim-default", 1, ["local/demo_base", "local/hil_a"], "merged1")
    t0 = time.time()
    while job.state == "running" and time.time() - t0 < 120:
        time.sleep(0.3)
    assert job.state == "done", job.status()
    m = job.result
    assert m["episodes"] == 4 and m["intervention_frames"] == 30
    info = json.loads((Path(m["root"]) / "meta" / "info.json").read_text())
    assert "intervention" not in info["features"]
    rnd = store.load_loop("sim-default")["rounds"][0]
    assert rnd["merged"]["repo_id"] == m["repo_id"]

    req = pipeline.build_finetune_request(
        checkpoint=str(flawed_ckpt),
        dataset_repo_id=m["repo_id"],
        dataset_root=m["root"],
        steps=40,
        batch_size=8,
        num_workers=0,
        device="cpu",
        lr=None,
    )
    out = tmp_path / "out"
    cmd = build_training_command(req, str(out), python_executable=sys.executable)
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    from safetensors.torch import load_file

    f = out / "checkpoints" / "last" / "pretrained_model" / "model.safetensors"
    bias = load_file(f)["learned_bias"]
    assert float(bias[3]) < -4.0, f"腕俯仰的缺陷（+12°）应被学回去一部分：{bias.tolist()}"

    # 部署：推理设置换成新模型，开下一轮
    d = pipeline.deploy("sim-default", 1, str(f.parent))
    loop = store.load_loop("sim-default")
    assert len(loop["rounds"]) == 2 and loop["rounds"][1]["parent"] == 1
    assert d["checkpoint"] == str(f.parent)


def test_current_round_opens_new_round_for_new_checkpoint():
    loop = store.load_loop("p")
    r1 = store.current_round(loop, "/ck/a")
    assert store.current_round(loop, "/ck/a") is r1
    r2 = store.current_round(loop, "/ck/b")
    assert r2["index"] == 2 and len(loop["rounds"]) == 2


# ------------------------------------------------------------------ /hil 接口
def test_hil_api_idle(client):
    s = client.get("/hil/settings/sim-default").json()
    assert s["record_mode"] == "corrections"
    s["num_episodes"] = 3
    assert client.put("/hil/settings/sim-default", json=s).json()["num_episodes"] == 3
    assert client.put("/hil/settings/sim-default", json={**s, "record_mode": "nope"}).status_code == 422
    assert client.get("/hil/sessions?profile=sim-default").json() == {"sessions": []}
    assert client.get("/hil/sessions/nope").status_code == 404
    loop = client.get("/hil/loop/sim-default").json()
    assert loop["rounds"] == []
    cmd = client.get("/hil/command/sim-default").json()
    assert cmd["dagger"]["argv"][0] == "lerobot-rollout" and "--strategy.type=dagger" in cmd["dagger"]["argv"]
    # 没连控制进程时：开始会话和事件都给出明确错误，而不是 500
    assert client.post("/hil/start", json={}).status_code in (400, 409)
    assert client.post("/hil/event", json={"name": "pause_resume"}).status_code in (400, 409)
    assert client.post(
        "/hil/merge", json={"profile": "sim-default", "round": 1, "sources": ["a"]}
    ).status_code in (
        400,
        404,
        422,
    )
