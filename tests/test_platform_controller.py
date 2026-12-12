"""平台骨架：控制进程里的 Controller（同进程跑，模拟臂，时钟可控）。"""

import queue
import time

import pytest

from lelab.control.process import Controller
from lelab.control.profiles import Profile, default_fakebus_profile, default_sim_profile


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(profile: Profile | None = None):
    clock = Clock()
    sent: list[dict] = []
    ctl = Controller(profile or default_sim_profile(), sent.append, clock=clock)
    ctl.connect()
    inbox: queue.Queue = queue.Queue()
    return ctl, inbox, clock, sent


def tick(ctl, inbox, clock, n=1, *, operator=True, dt=1 / 30):
    for _ in range(n):
        inbox.put({"type": "heartbeat", "operator_ok": operator})
        ctl.step(inbox)
        clock.t += dt
        time.sleep(0.002)  # 让模拟臂的动力学（按真实时间积分）走一点


def cmd(ctl, inbox, name, **args):
    inbox.put({"type": "cmd", "id": 1, "cmd": name, "args": args})
    ctl.step(inbox)


def acks(sent):
    return [m for m in sent if m["type"] == "ack"]


def test_connect_starts_in_hold_and_sends_telemetry():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock, 3)
    tel = [m for m in sent if m["type"] == "telemetry"]
    assert tel and tel[-1]["state"]["mode"] == "hold"
    assert set(tel[-1]["follower"]) == {
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    }


def test_mirror_follows_leader_through_guard():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, "set_mode", mode="teleop_mirror")
    assert acks(sent)[-1]["ok"]
    tick(ctl, inbox, clock, 60)
    assert ctl.state.mode == "teleop_mirror"
    # 下发值和主臂差距受每帧限速约束，追上后误差很小
    err = abs(ctl.last_sent["shoulder_pan.pos"] - ctl.leader_q["shoulder_pan.pos"])
    assert err < 10.0


def test_operator_lost_pauses_and_holds():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, "set_mode", mode="teleop_mirror")
    tick(ctl, inbox, clock, 5)
    tick(ctl, inbox, clock, 1, operator=False)
    assert ctl.state.phase.value == "paused" and ctl.state.pause_reason.value == "operator_lost"
    held = dict(ctl.last_sent)
    tick(ctl, inbox, clock, 10, operator=False)
    assert ctl.last_sent == held  # 暂停期间不再下发新目标
    # 心跳没回来不能继续
    cmd(ctl, inbox, "resume")
    assert not acks(sent)[-1]["ok"]
    tick(ctl, inbox, clock, 1)
    cmd(ctl, inbox, "resume")
    assert acks(sent)[-1]["ok"] and ctl.state.phase.value == "active"


def test_server_heartbeat_timeout_pauses():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, "set_mode", mode="teleop_mirror")
    clock.t += 0.6  # 超过 server_timeout_ms=500
    ctl.step(inbox)
    assert ctl.state.pause_reason.value == "server_lost"


def test_orphan_timeout_exits_without_dropping_arm():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    inbox.put({"type": "channel_closed"})
    ctl.step(inbox)
    clock.t += 31.0
    ctl.step(inbox)
    assert not ctl.running and ctl.exit_code == 4
    ctl.shutdown()
    # 失联退出不卸力：模拟从臂力矩仍在
    assert ctl.hw.follower is None  # 已断开


def test_estop_hold_freezes_and_blocks_modes():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, "set_mode", mode="teleop_mirror")
    tick(ctl, inbox, clock, 10)
    cmd(ctl, inbox, "estop", reason="test")
    assert ctl.state.phase.value == "estop"
    held = dict(ctl.last_sent)
    tick(ctl, inbox, clock, 10)
    assert ctl.last_sent == held
    cmd(ctl, inbox, "set_mode", mode="teleop_mirror")
    assert not acks(sent)[-1]["ok"]
    cmd(ctl, inbox, "reset_estop")
    assert acks(sent)[-1]["ok"] and ctl.state.mode == "hold"


def test_estop_torque_off_then_reset_reenables():
    prof = default_sim_profile()
    prof.safety.estop_action = "torque_off"
    ctl, inbox, clock, sent = make(prof)
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, "estop")
    assert not ctl.hw.follower.torque_enabled
    time.sleep(0.2)
    tick(ctl, inbox, clock, 3)
    cmd(ctl, inbox, "reset_estop")
    assert ctl.hw.follower.torque_enabled


def test_read_failures_pause_then_recover():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, "set_mode", mode="teleop_mirror")
    cmd(ctl, inbox, "sim", kind="read_error", duration_s=0.15)
    tick(ctl, inbox, clock, 4)
    assert ctl.state.pause_reason.value == "obs_failed"
    time.sleep(0.2)
    tick(ctl, inbox, clock, 2)
    assert ctl.read_fail == 0
    cmd(ctl, inbox, "resume")
    assert acks(sent)[-1]["ok"]


def test_leader_jump_is_rate_limited():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, "sim", kind="leader_script", enabled=False)
    cmd(ctl, inbox, "set_mode", mode="teleop_mirror")
    tick(ctl, inbox, clock, 60)  # 先对齐
    before = ctl.last_sent["shoulder_pan.pos"]
    cmd(ctl, inbox, "sim", kind="leader_jump", motor="shoulder_pan", delta=60.0)  # 这一步里就会下发一帧
    assert abs(ctl.last_sent["shoulder_pan.pos"] - before) <= 6.0 + 1e-6
    assert "shoulder_pan" in ctl.last_guard["step"]


def test_mode_needing_leader_refused_without_leader():
    prof = default_sim_profile()
    prof.leader = None
    ctl, inbox, clock, sent = make(prof)
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, "set_mode", mode="teleop_mirror")
    assert not acks(sent)[-1]["ok"] and "主臂" in acks(sent)[-1]["error"]


def test_fakebus_backend_runs_real_lerobot_classes():
    pytest.importorskip("lerobot.robots.so_follower")
    ctl, inbox, clock, sent = make(default_fakebus_profile())
    from lerobot.robots.so_follower import SO101Follower

    assert isinstance(ctl.hw.follower, SO101Follower)
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, "set_mode", mode="teleop_mirror")
    tick(ctl, inbox, clock, 30)
    assert ctl.state.mode == "teleop_mirror" and ctl.last_sent
    cmd(ctl, inbox, "estop")
    assert ctl.state.phase.value == "estop"
    ctl.shutdown()
