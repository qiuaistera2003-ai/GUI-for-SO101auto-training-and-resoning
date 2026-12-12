"""M2：主从臂分别操控的模式（同进程跑 Controller，模拟臂，时钟可控）。

方案 M2 的验收："每种模式都能一键切换，切换时不跳"。
"""

import queue
import time

import numpy as np
import pytest

from lelab.control import kinematics as kin
from lelab.control.process import Controller
from lelab.control.profiles import default_fakebus_profile, default_sim_profile
from lelab.control.safety import MOTORS

DT = 1 / 30


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(profile=None, *, script=False):
    prof = profile or default_sim_profile()
    prof.sim.leader_script = script  # 默认让模拟主臂停住，结果可重复
    clock = Clock()
    sent: list[dict] = []
    ctl = Controller(prof, sent.append, clock=clock)
    ctl.connect()
    return ctl, queue.Queue(), clock, sent


class Recorder:
    """记录每帧下发给从臂 / 主臂的目标（连同当时的实测），用来检查"不跳"。"""

    def __init__(self, ctl):
        self.f: list[dict] = []
        self.l: list[dict] = []
        self.f_meas: list[dict] = []
        self.l_meas: list[dict] = []
        hw = ctl.hw
        orig_f, orig_l = hw.send_follower, hw.send_leader

        def sf(a):
            self.f.append(dict(a))
            self.f_meas.append(dict(ctl.follower_q))
            return orig_f(a)

        def sl(a):
            self.l.append(dict(a))
            self.l_meas.append(dict(ctl.leader_q or {}))
            return orig_l(a)

        hw.send_follower, hw.send_leader = sf, sl

    @staticmethod
    def max_step(seq, meas=None, anchor_tol=1.0):
        """相邻两帧下发目标的最大变化（夹爪除外）。

        给了 meas 时，"新目标就落在实测位置上"（换模式时从实测处重新起步 = 原地停住）不算跳变：
        臂实际上在那里，命令它停在原地不会让它动。
        """
        worst = 0.0
        for i, (a, b) in enumerate(zip(seq, seq[1:], strict=False)):
            for k in b:
                if k not in a or k == "gripper.pos":
                    continue
                d = abs(b[k] - a[k])
                if meas is not None and abs(b[k] - meas[i + 1].get(k, 1e9)) < anchor_tol:
                    continue
                worst = max(worst, d)
        return worst


def tick(ctl, inbox, clock, n=1, *, operator=True, sleep=0.002):
    for _ in range(n):
        inbox.put({"type": "heartbeat", "operator_ok": operator})
        ctl.step(inbox)
        clock.t += DT
        if sleep:
            time.sleep(sleep)


def cmd(ctl, inbox, sent, cmd_name, **args):
    inbox.put({"type": "cmd", "id": len(sent) + 1, "cmd": cmd_name, "args": args})
    inbox.put({"type": "heartbeat", "operator_ok": True})
    ctl.step(inbox)
    return [m for m in sent if m["type"] == "ack"][-1]


def mcmd(ctl, inbox, sent, mode, action, **args):
    return cmd(ctl, inbox, sent, "mode_cmd", mode=mode, name=action, args=args)


def telemetry(sent):
    return [m for m in sent if m["type"] == "telemetry"][-1]


def events(sent):
    return [m["msg"] for m in sent if m["type"] == "event"]


# ---------------------------------------------------------------- 只动从臂
def test_follower_jog_goal_is_smooth_and_reached():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock, 2)
    assert cmd(ctl, inbox, sent, "set_mode", mode="follower_jog", args={"speed": 0.5})["ok"]
    rec = Recorder(ctl)
    start = ctl.last_sent["shoulder_pan.pos"]
    ack = mcmd(ctl, inbox, sent, "follower_jog", "goal", joints={"shoulder_pan": start + 40.0})
    assert ack["ok"], ack
    tick(ctl, inbox, clock, 120, sleep=0)
    assert ctl.last_sent["shoulder_pan.pos"] == pytest.approx(start + 40.0, abs=0.01)
    # 速度 50% → 30°/s → 每帧 ≤ 1°（守卫允许 6°，平滑轨迹远低于它）
    assert rec.max_step(rec.f) <= 30.0 * DT + 1e-6
    assert not ctl.last_guard["step"]
    tel = telemetry(sent)
    assert tel["extra"]["m2"]["mode"] == "follower_jog"
    assert tel["torque"] == {"follower": True, "leader": False}


def test_follower_jog_nudge_and_limits():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, sent, "set_mode", mode="follower_jog")
    ack = mcmd(ctl, inbox, sent, "follower_jog", "goal", joints={"elbow_flex": 500.0})
    assert ack["ok"] and "elbow_flex" in ack["result"]["result"]["limit_hits"]
    assert ack["result"]["result"]["goal"]["elbow_flex"] == 110.0  # 夹到档案限位
    bad = mcmd(ctl, inbox, sent, "follower_jog", "nudge", joint="elbow_flex", delta=90)
    assert not bad["ok"] and "最多" in bad["error"]
    bad = mcmd(ctl, inbox, sent, "follower_jog", "goal", joints={"elbow_flex": float("nan")})
    assert not bad["ok"]


def test_follower_jog_cartesian_moves_end_effector():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock, 2)
    cmd(ctl, inbox, sent, "set_mode", mode="follower_jog", args={"speed": 1.0})
    p0 = np.array(kin.ee_position(ctl.last_sent))
    for _ in range(2):
        ack = mcmd(ctl, inbox, sent, "follower_jog", "cartesian", dz=0.01)
        assert ack["ok"], ack
    tick(ctl, inbox, clock, 90, sleep=0)
    p1 = np.array(kin.ee_position(ctl.last_sent))
    assert p1 - p0 == pytest.approx([0.0, 0.0, 0.02], abs=0.002)
    # 太远 / 够不到 → 拒绝，目标不变
    assert not mcmd(ctl, inbox, sent, "follower_jog", "cartesian", dx=0.2)["ok"]
    for _ in range(12):  # 一直往前伸，最终够不到
        r = mcmd(ctl, inbox, sent, "follower_jog", "cartesian", dx=0.05)
        if not r["ok"]:
            break
    assert not r["ok"]


def test_cartesian_down_stops_at_table():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, sent, "set_mode", mode="follower_jog")
    for _ in range(10):
        r = mcmd(ctl, inbox, sent, "follower_jog", "cartesian", dz=-0.02)
        if not r["ok"]:
            break
    assert not r["ok"] and "桌面" in r["error"]
    assert kin.ee_position(ctl.mode.tracker.goal)[2] >= 0.015


def test_follower_jog_align_to_leader():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    ctl.hw.leader.inject_jump("shoulder_pan", 25.0)
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, sent, "set_mode", mode="follower_jog", args={"speed": 1.0})
    assert mcmd(ctl, inbox, sent, "follower_jog", "align")["ok"]
    tick(ctl, inbox, clock, 60, sleep=0)
    assert ctl.last_sent["shoulder_pan.pos"] == pytest.approx(ctl.leader_q["shoulder_pan.pos"], abs=0.5)


# ---------------------------------------------------------------- 按钮的状态约束
def test_mode_cmd_rejected_when_paused_wrong_mode_or_estop():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, sent, "set_mode", mode="follower_jog")
    wrong = mcmd(ctl, inbox, sent, "leader_jog", "goal", joints={"elbow_flex": 0})
    assert not wrong["ok"] and "当前模式" in wrong["error"]
    cmd(ctl, inbox, sent, "pause")
    paused = mcmd(ctl, inbox, sent, "follower_jog", "goal", joints={"elbow_flex": 0})
    assert not paused["ok"] and "暂停" in paused["error"]
    cmd(ctl, inbox, sent, "estop")
    est = mcmd(ctl, inbox, sent, "follower_jog", "goal", joints={"elbow_flex": 0})
    assert not est["ok"] and "急停" in est["error"]


def test_resume_does_not_continue_old_goal():
    """暂停前点了一个远目标，继续后不能接着冲过去：目标被清成暂停时的实测位置。"""
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, sent, "set_mode", mode="follower_jog")
    mcmd(ctl, inbox, sent, "follower_jog", "goal", joints={"shoulder_pan": 80.0})
    tick(ctl, inbox, clock, 5)
    cmd(ctl, inbox, sent, "pause")
    held = ctl.last_sent["shoulder_pan.pos"]
    tick(ctl, inbox, clock, 3)
    assert cmd(ctl, inbox, sent, "resume")["ok"]
    tick(ctl, inbox, clock, 30, sleep=0)
    assert abs(ctl.last_sent["shoulder_pan.pos"] - held) < 3.0


def test_operator_lost_pauses_jog():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, sent, "set_mode", mode="follower_jog")
    tick(ctl, inbox, clock, 1, operator=False)
    assert ctl.state.phase.value == "paused"


# ---------------------------------------------------------------- 只动主臂 / 反向镜像 / 冻结
def test_leader_jog_drives_leader_follower_holds():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock, 2)
    f_before = dict(ctl.last_sent)
    ctl.hw.leader.inject_jump("elbow_flex", 0.0)
    assert cmd(ctl, inbox, sent, "set_mode", mode="leader_jog", args={"speed": 1.0})["ok"]
    assert ctl.leader_torque_on
    rec = Recorder(ctl)
    l0 = ctl.leader_q["elbow_flex.pos"]
    assert mcmd(ctl, inbox, sent, "leader_jog", "goal", joints={"elbow_flex": l0 - 30})["ok"]
    for _ in range(80):
        tick(ctl, inbox, clock, 1, sleep=0.004)
    assert ctl.leader_last_sent["elbow_flex.pos"] == pytest.approx(l0 - 30, abs=0.5)
    assert ctl.leader_q["elbow_flex.pos"] == pytest.approx(l0 - 30, abs=4.0)  # 模拟主臂真的走过去了
    assert rec.f == []  # 从臂一帧都没下发
    assert ctl.last_sent == f_before
    assert rec.max_step(rec.l) <= 60.0 * DT + 1e-6
    tel = telemetry(sent)
    assert tel["leader_target"] is not None and tel["torque"]["leader"] is True


def test_leader_jog_align_to_follower():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    ctl.hw.leader.inject_jump("shoulder_pan", 20.0)
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, sent, "set_mode", mode="leader_jog", args={"speed": 1.0})
    assert mcmd(ctl, inbox, sent, "leader_jog", "align")["ok"]
    tick(ctl, inbox, clock, 60, sleep=0)
    goal = ctl.mode.tracker.goal["shoulder_pan"]
    assert goal == pytest.approx(ctl.follower_q["shoulder_pan.pos"], abs=0.5)
    assert ctl.leader_last_sent["shoulder_pan.pos"] == pytest.approx(goal, abs=0.5)


def test_leader_guard_clamps_big_leader_steps():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, sent, "set_mode", mode="leader_jog")
    # 绕过平滑轨迹，直接让模式给出一个 50° 的跳变
    ctl.mode._advance = lambda ctx: {
        **ctx.leader_q,
        "shoulder_pan.pos": ctx.leader_q["shoulder_pan.pos"] + 50,
    }
    tick(ctl, inbox, clock)
    assert "shoulder_pan" in ctl.leader_guard_flags["step"]
    ref = ctl.leader_q["shoulder_pan.pos"]
    assert abs(ctl.leader_last_sent["shoulder_pan.pos"] - ref) <= 4.0 + 1.0


def test_reverse_mirror_leader_follows_follower():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock, 2)
    assert cmd(ctl, inbox, sent, "set_mode", mode="reverse_mirror", args={"speed": 1.0})["ok"]
    assert ctl.leader_torque_on
    start = ctl.last_sent["wrist_flex.pos"]
    mcmd(ctl, inbox, sent, "reverse_mirror", "goal", joints={"wrist_flex": start - 30})
    for _ in range(90):
        tick(ctl, inbox, clock, 1, sleep=0.004)
    f = ctl.follower_q["wrist_flex.pos"]
    assert f == pytest.approx(start - 30, abs=3.0)
    assert ctl.leader_last_sent["wrist_flex.pos"] == pytest.approx(f, abs=3.0)
    assert "leader_setpoint" in telemetry(sent)["extra"]["m2"]


def test_freeze_holds_both_and_survives_operator_loss():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    assert cmd(ctl, inbox, sent, "set_mode", mode="freeze")["ok"]
    assert ctl.leader_torque_on
    rec = Recorder(ctl)
    tick(ctl, inbox, clock, 10, operator=False)
    assert ctl.state.phase.value == "active"  # 冻结不需要人在
    assert rec.f == [] and rec.l == []


def test_leader_torque_command():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    assert cmd(ctl, inbox, sent, "leader_torque", enabled=True)["ok"]
    assert ctl.leader_torque_on and ctl.hw.leader.torque_enabled
    cmd(ctl, inbox, sent, "set_mode", mode="leader_jog")
    ack = cmd(ctl, inbox, sent, "leader_torque", enabled=False)
    assert not ack["ok"] and "固定了主臂力矩" in ack["error"]
    cmd(ctl, inbox, sent, "set_mode", mode="hold")
    assert cmd(ctl, inbox, sent, "leader_torque", enabled=False)["ok"]
    assert not ctl.hw.leader.torque_enabled


def test_leader_modes_need_leader():
    prof = default_sim_profile()
    prof.leader = None
    ctl, inbox, clock, sent = make(prof)
    tick(ctl, inbox, clock)
    for m in ("leader_jog", "reverse_mirror"):
        assert not cmd(ctl, inbox, sent, "set_mode", mode=m)["ok"]
    assert cmd(ctl, inbox, sent, "set_mode", mode="follower_jog")["ok"]
    assert cmd(ctl, inbox, sent, "set_mode", mode="freeze")["ok"]


# ---------------------------------------------------------------- 回安全位
def test_go_home_requires_valid_pose_and_state_unchanged():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    ack = cmd(ctl, inbox, sent, "set_mode", mode="go_home", args={})
    assert not ack["ok"] and "安全位" in ack["error"]
    assert ctl.state.mode == "hold"
    bad = dict.fromkeys(MOTORS, 0.0) | {"elbow_flex": 300.0}
    ack = cmd(ctl, inbox, sent, "set_mode", mode="go_home", args={"pose": bad})
    assert not ack["ok"] and "超出限位" in ack["error"]


def test_go_home_reaches_pose_slowly():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock, 2)
    home = {k.removesuffix(".pos"): v for k, v in ctl.follower_q.items()}
    cmd(ctl, inbox, sent, "set_mode", mode="follower_jog", args={"speed": 1.0})
    mcmd(ctl, inbox, sent, "follower_jog", "goal", joints={"shoulder_pan": 30.0, "elbow_flex": 0.0})
    for _ in range(90):
        tick(ctl, inbox, clock, 1, sleep=0.004)
    rec = Recorder(ctl)
    assert cmd(
        ctl, inbox, sent, "set_mode", mode="go_home", args={"pose": home, "name": "桌面", "speed": 0.25}
    )["ok"]
    for _ in range(200):
        tick(ctl, inbox, clock, 1, sleep=0.003)
        if ctl.mode.arrived:
            break
    assert ctl.mode.arrived
    assert any("已到达「桌面」" in e for e in events(sent))
    assert rec.max_step(rec.f) <= 60.0 * 0.25 * DT + 1e-6


# ---------------------------------------------------------------- 镜像软启动 & 一键切换不跳
def test_mirror_soft_start_when_far():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    ctl.hw.leader.inject_jump("shoulder_pan", 60.0)
    tick(ctl, inbox, clock)
    rec = Recorder(ctl)
    cmd(ctl, inbox, sent, "set_mode", mode="teleop_mirror")
    assert any("先慢速对齐" in e for e in events(sent))
    tick(ctl, inbox, clock, 150, sleep=0)
    # 守卫允许每帧 6°；软启动按 30°/s（肩、肘）≈ 每帧 1°，交接成直接跟随时误差 < 1°
    assert rec.max_step(rec.f) <= 1.0 + 0.2
    assert any("已对齐" in e for e in events(sent))
    assert ctl.mode._tracker is None  # 已切成直接跟随
    assert ctl.last_sent["shoulder_pan.pos"] == pytest.approx(ctl.leader_q["shoulder_pan.pos"], abs=1.0)


@pytest.mark.parametrize("profile_factory", [default_sim_profile, default_fakebus_profile])
def test_switching_through_every_mode_never_jumps(tmp_path, monkeypatch, profile_factory):
    """一键切换：hold → 只动从臂 → 反向镜像 → 冻结 → 只动主臂 → 镜像 → 回安全位 → hold，
    每次切换前后从臂 / 主臂的下发目标都没有超过平滑速度的跳变。"""
    monkeypatch.setenv("LELAB_PLATFORM_PROFILES_DIR", str(tmp_path))
    ctl, inbox, clock, sent = make(profile_factory())
    tick(ctl, inbox, clock, 2)
    home = {k.removesuffix(".pos"): v for k, v in ctl.follower_q.items()}
    rec = Recorder(ctl)
    plan = [
        ("follower_jog", {"speed": 1.0}, ("goal", {"joints": {"shoulder_pan": 25.0, "wrist_flex": 10.0}})),
        ("reverse_mirror", {"speed": 1.0}, ("cartesian", {"dz": 0.02})),
        ("freeze", {}, None),
        ("leader_jog", {"speed": 1.0}, ("align", {})),
        ("teleop_mirror", {}, None),
        ("go_home", {"pose": home, "speed": 1.0}, None),
        ("hold", {}, None),
    ]
    for mode, args, action in plan:
        ack = cmd(ctl, inbox, sent, "set_mode", mode=mode, args=args)
        assert ack["ok"], (mode, ack)
        if action:
            assert mcmd(ctl, inbox, sent, mode, action[0], **action[1])["ok"]
        for _ in range(45):
            tick(ctl, inbox, clock, 1, sleep=0.003)
    # 平滑轨迹最快 120°/s（手腕旋转），其余 ≤ 90°/s；守卫上限是每帧 6–10°
    assert rec.max_step(rec.f) <= 120.0 * DT + 0.1, rec.max_step(rec.f)
    assert rec.max_step(rec.l, rec.l_meas) <= 120.0 * DT + 0.1, rec.max_step(rec.l, rec.l_meas)
    assert not any(m["type"] == "fault" for m in sent)
    assert ctl.state.mode == "hold"


def test_estop_during_leader_jog_holds_leader():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock)
    cmd(ctl, inbox, sent, "set_mode", mode="leader_jog", args={"speed": 1.0})
    mcmd(ctl, inbox, sent, "leader_jog", "nudge", joint="elbow_flex", delta=-25)
    tick(ctl, inbox, clock, 8)
    cmd(ctl, inbox, sent, "estop")
    rec = Recorder(ctl)
    tick(ctl, inbox, clock, 10)
    assert ctl.state.phase.value == "estop"
    assert rec.l == []  # 急停后不再驱动主臂
    assert ctl.leader_torque_on  # 主臂保持（不卸力，避免掉）


def test_telemetry_has_end_effector_positions():
    ctl, inbox, clock, sent = make()
    tick(ctl, inbox, clock, 2)
    tel = telemetry(sent)
    assert len(tel["ee"]["follower"]) == 3 and len(tel["ee"]["leader"]) == 3
    assert tel["leader_guard"] == {"limit": [], "step": [], "rejected": None}
