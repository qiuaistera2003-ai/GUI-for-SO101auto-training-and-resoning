"""M2：自写的 SO-101 运动学（和 URDF、placo 对照）与平滑轨迹。"""

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from lelab.control import kinematics as kin
from lelab.control.motion import SmoothTracker

URDF = Path(__file__).resolve().parents[1] / "frontend/public/so-101-urdf/urdf/so101_new_calib.urdf"
HOME = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -20.0,
    "elbow_flex": 30.0,
    "wrist_flex": 40.0,
    "wrist_roll": 0.0,
}


def _floats(s):
    return tuple(float(x) for x in s.split())


def test_chain_constants_match_urdf():
    root = ET.parse(URDF).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    for name, xyz, rpy in kin.CHAIN:
        o = joints[name].find("origin")
        assert _floats(o.get("xyz")) == pytest.approx(xyz, abs=1e-9)
        assert _floats(o.get("rpy")) == pytest.approx(rpy, abs=1e-9)
        assert _floats(joints[name].find("axis").get("xyz")) == (0.0, 0.0, 1.0)
        lim = joints[name].find("limit")
        lo, hi = math.degrees(float(lim.get("lower"))), math.degrees(float(lim.get("upper")))
        assert kin.URDF_LIMITS_DEG[name] == pytest.approx((lo, hi), abs=0.1)
    o = joints["gripper_frame_joint"].find("origin")
    assert _floats(o.get("xyz")) == pytest.approx(kin.TOOL[0], abs=1e-9)
    assert _floats(o.get("rpy")) == pytest.approx(kin.TOOL[1], abs=1e-9)


def test_fk_matches_placo(tmp_path):
    placo_kin = pytest.importorskip("lerobot.model.kinematics")
    pytest.importorskip("placo")
    src = URDF.read_text()
    meshes = str(URDF.parents[1] / "meshes") + os.sep
    p = tmp_path / "so101.urdf"
    p.write_text(src.replace("package://so_arm_description/meshes/", meshes))
    rk = placo_kin.RobotKinematics(str(p), "gripper_frame_link", list(kin.ARM_JOINTS))
    rng = np.random.default_rng(0)
    for _ in range(100):
        q = rng.uniform(-90, 90, 5)
        ref = rk.forward_kinematics(q)
        mine = kin.fk(dict(zip(kin.ARM_JOINTS, q, strict=True)))
        assert np.abs(ref - mine).max() < 1e-9


def test_fk_accepts_pos_suffix_and_rejects_nan():
    a = kin.fk(HOME)
    b = kin.fk({f"{k}.pos": v for k, v in HOME.items()})
    assert np.allclose(a, b)
    assert kin.fk({**HOME, "elbow_flex": float("nan")}) is None
    # 基座坐标：+X 向前（伸出方向）、+Z 向上
    pos = kin.ee_position(HOME)
    assert pos[0] > 0.2 and abs(pos[1]) < 1e-3 and pos[2] > 0


@pytest.mark.parametrize(
    "d", [(0.02, 0, 0), (-0.02, 0, 0), (0, 0.02, 0), (0, -0.03, 0), (0, 0, 0.02), (0, 0, -0.03)]
)
def test_ik_reaches_small_cartesian_steps(d):
    t0 = kin.fk(HOME)
    res = kin.solve_ik(HOME, t0[:3, 3] + np.array(d), keep_axis=kin.approach_axis(t0))
    assert res.ok, res.reason
    got = kin.fk(res.q)[:3, 3]
    assert np.linalg.norm(got - (t0[:3, 3] + np.array(d))) < 0.002
    # 手腕旋转不动
    assert res.q["wrist_roll"] == HOME["wrist_roll"]


def test_ik_rejects_unreachable():
    t0 = kin.fk(HOME)
    res = kin.solve_ik(HOME, t0[:3, 3] + np.array([0.5, 0, 0]))
    assert not res.ok and "够不到" in res.reason


def test_ik_respects_limits():
    t0 = kin.fk(HOME)
    res = kin.solve_ik(HOME, t0[:3, 3] + np.array([0, 0, 0.02]), limits={"wrist_flex": (-10.0, 40.0)})
    assert res.q["wrist_flex"] <= 40.0 + 1e-9


def test_tracker_respects_speed_and_reaches_goal():
    tr = SmoothTracker({"shoulder_pan": 0.0}, motors=("shoulder_pan",), speed_scale=0.5)
    tr.set_goal({"shoulder_pan": 45.0})
    dt = 1 / 30
    prev, prev_v = 0.0, 0.0
    vmax = 60.0 * 0.5
    for _ in range(300):
        x = tr.step(dt)["shoulder_pan.pos"]
        v = (x - prev) / dt
        assert v <= vmax + 1e-6
        assert abs(v - prev_v) / dt <= 180.0 * 0.5 + 1e-6  # 加速度上限
        prev, prev_v = x, v
    assert prev == pytest.approx(45.0)
    assert not tr.moving


def test_tracker_stop_decelerates_smoothly():
    tr = SmoothTracker({"elbow_flex": 0.0}, motors=("elbow_flex",), speed_scale=1.0)
    tr.set_goal({"elbow_flex": 90.0})
    for _ in range(15):
        tr.step(1 / 30)
    before = tr.pos["elbow_flex"]
    tr.stop()
    for _ in range(60):
        tr.step(1 / 30)
    after = tr.pos["elbow_flex"]
    assert before < after < 90.0  # 没有瞬间停住，也没有走到原目标
    assert not tr.moving
