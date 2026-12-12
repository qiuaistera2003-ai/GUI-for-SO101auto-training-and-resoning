"""平台骨架：状态机和安全守卫（纯逻辑）。"""

import math

import pytest

from lelab.control.safety import SafetyConfig, SafetyGuard
from lelab.control.state import ControlState, Lifecycle, PauseReason, Phase, TransitionError, combined_state


def test_mode_switch_and_pause_resume():
    s = ControlState()
    assert s.phase == Phase.ACTIVE and s.mode == "hold"
    s.set_mode("teleop_mirror")
    assert s.mode == "teleop_mirror"
    assert s.pause(PauseReason.USER)
    assert not s.pause(PauseReason.USER)  # 重复暂停不算转移
    assert s.phase == Phase.PAUSED and s.resume_to == "teleop_mirror"
    s.resume(operator_ok=True, server_ok=True)
    assert s.phase == Phase.ACTIVE and s.mode == "teleop_mirror"


def test_watchdog_reason_overrides_user_pause():
    s = ControlState()
    s.pause(PauseReason.USER)
    s.pause(PauseReason.OPERATOR_LOST)
    assert s.pause_reason == PauseReason.OPERATOR_LOST


def test_resume_requires_heartbeats():
    s = ControlState()
    s.pause(PauseReason.OPERATOR_LOST)
    with pytest.raises(TransitionError):
        s.resume(operator_ok=False, server_ok=True)
    with pytest.raises(TransitionError):
        s.resume(operator_ok=True, server_ok=False)
    s.resume(operator_ok=True, server_ok=True)
    assert s.phase == Phase.ACTIVE


def test_set_mode_while_paused_only_changes_resume_target():
    s = ControlState()
    s.set_mode("teleop_mirror")
    s.pause(PauseReason.USER)
    s.set_mode("hold")
    assert s.phase == Phase.PAUSED and s.mode == "teleop_mirror" and s.resume_to == "hold"


def test_estop_latches_and_resets_to_hold():
    s = ControlState()
    s.set_mode("teleop_mirror")
    assert s.estop("btn")
    assert not s.estop("again")
    for fn in (lambda: s.set_mode("teleop_mirror"), lambda: s.resume(operator_ok=True, server_ok=True)):
        with pytest.raises(TransitionError):
            fn()
    assert not s.pause(PauseReason.USER)  # 急停优先级最高，暂停不能覆盖
    s.reset_estop()
    assert s.phase == Phase.ACTIVE and s.mode == "hold"  # 绝不自动恢复之前的模式
    with pytest.raises(TransitionError):
        s.reset_estop()


def test_combined_state():
    assert combined_state(Lifecycle.IDLE, None) == "idle"
    assert combined_state(Lifecycle.RUNNING, {"phase": "estop"}) == "estop"
    assert combined_state(Lifecycle.FAULT, {"phase": "active"}) == "fault"


def _q(**kw):
    base = dict.fromkeys(
        ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"], 0.0
    )
    base["gripper"] = 50.0
    base.update(kw)
    return {f"{k}.pos": v for k, v in base.items()}


def test_guard_passes_small_moves():
    g = SafetyGuard(SafetyConfig())
    r = g.filter(_q(shoulder_pan=3.0), _q())
    assert r.action["shoulder_pan.pos"] == 3.0 and not r.clamped_step and not r.clamped_limit


def test_guard_limits_step_and_range():
    g = SafetyGuard(SafetyConfig())
    r = g.filter(_q(shoulder_pan=60.0, gripper=0.0), _q())
    assert r.action["shoulder_pan.pos"] == pytest.approx(6.0)
    assert "shoulder_pan" in r.clamped_step
    assert r.action["gripper.pos"] == pytest.approx(42.0)  # 先夹到下限 2，再限速 8
    assert "gripper" in r.clamped_limit and "gripper" in r.clamped_step


def test_guard_rejects_nan_and_fills_missing():
    g = SafetyGuard(SafetyConfig())
    assert g.filter(_q(elbow_flex=math.nan), _q()).action is None
    r = g.filter({"shoulder_pan.pos": 1.0}, _q(wrist_roll=12.0))
    assert r.action["wrist_roll.pos"] == 12.0  # 缺的关节保持上一帧


def test_safety_config_overrides():
    cfg = SafetyConfig.from_dict(
        {"joint_limits": {"shoulder_pan": [-10, 10]}, "max_step": {"shoulder_pan": 100}}
    )
    r = SafetyGuard(cfg).filter(_q(shoulder_pan=50.0), _q())
    assert r.action["shoulder_pan.pos"] == 10.0
