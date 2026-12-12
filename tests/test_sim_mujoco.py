"""MuJoCo 仿真后端（lelab/sim/ + backend = "mujoco"）。

mujoco 是可选依赖：没装就整份跳过。渲染需要 OpenGL（Linux 服务器上用 EGL），
渲染不了的环境里只跳过画面相关的几项，物理和控制照测。
"""

import math
import queue
import time

import pytest  # noqa: I001

from lelab.sim import _default_gl_backend  # noqa: E402

_default_gl_backend()  # 先选好 OpenGL 后端（没有显示器的 Linux 用 EGL），再 import mujoco
mujoco = pytest.importorskip("mujoco")

from lelab.control.process import Controller  # noqa: E402
from lelab.control.profiles import Profile, default_mujoco_profile  # noqa: E402
from lelab.sim.scenes import (  # noqa: E402
    CUBE_SPAWN_X,
    CUBE_SPAWN_Y,
    TARGET_CENTER,
    get_scene,
    list_scenes,
    load_assets,
    look_at_xyaxes,
    robot_mesh_files,
)
from lelab.sim.world import MujocoWorld, SimRenderError, current_world  # noqa: E402

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def _can_render() -> bool:
    w = MujocoWorld("empty", realtime=False)
    try:
        w.render("front", 32, 24)
        return True
    except SimRenderError:
        return False
    finally:
        w.close()


RENDER = pytest.mark.skipif(not _can_render(), reason="这台机器上没有可用的 OpenGL（MuJoCo 无法离屏渲染）")


# ------------------------------------------------------------------ 场景和资源
def test_assets_resolve_and_scenes_list():
    assets = load_assets()
    for f in robot_mesh_files():
        assert f in assets, f"缺网格 {f}"
    names = {s["name"] for s in list_scenes()}
    assert {"cube_pick", "empty"} <= names
    with pytest.raises(ValueError):
        get_scene("nope")


def test_look_at_points_camera_at_target():
    # 相机沿自身 -z 看：x × y = z，-z 应该指向目标
    pos, target = (0.6, 0.0, 0.3), (0.2, 0.0, 0.0)
    x, y = look_at_xyaxes(pos, target)[:3], look_at_xyaxes(pos, target)[3:]
    z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]
    d = [target[i] - pos[i] for i in range(3)]
    n = math.sqrt(sum(v * v for v in d))
    assert sum(-z[i] * d[i] / n for i in range(3)) > 0.999


def test_joint_convention_matches_platform_kinematics():
    """仿真关节角 = LeRobot 读数换成弧度；末端位置和 M2 的运动学（三维视图、末端点动用的）一致。

    两边"末端点"的定义差一点（Menagerie 把 gripperframe 挪到了夹爪中间），所以只比到 3 cm。
    """
    from lelab.control.kinematics import ee_position

    w = MujocoWorld("empty", realtime=False)
    sid = w.model.site("gripperframe").id
    for q in ([0, -20, 30, 40, 0, 10], [30, 10, -20, 60, 45, 50], [-45, -60, 80, -30, -90, 0]):
        with w.lock:
            for j, v in zip(MOTORS, q, strict=True):
                w.data.qpos[w._qadr[j]] = math.radians(v)
            mujoco.mj_forward(w.model, w.data)
            sim_ee = w.data.site_xpos[sid].copy()
        kin = ee_position({f"{j}.pos": v for j, v in zip(MOTORS, q, strict=True)})
        assert math.dist(sim_ee, kin) < 0.03, (q, sim_ee, kin)
        got = w.read_arm()
        assert all(abs(got[f"{j}.pos"] - v) < 1e-6 for j, v in zip(MOTORS, q, strict=True))
    w.close()


# ------------------------------------------------------------------ 物理
def test_position_servo_tracks_goal_and_holds():
    w = MujocoWorld("empty", realtime=False)
    w.set_arm_goal({"shoulder_pan.pos": 30.0, "elbow_flex.pos": 50.0, "gripper.pos": 60.0})
    w.step_seconds(1.5)
    q = w.read_arm()
    assert abs(q["shoulder_pan.pos"] - 30.0) < 1.0
    assert abs(q["elbow_flex.pos"] - 50.0) < 2.0
    assert abs(q["gripper.pos"] - 60.0) < 2.0
    # 超出行程的目标被夹到行程里，不报错
    w.set_arm_goal({"shoulder_pan.pos": 500.0})
    w.step_seconds(2.0)
    assert w.read_arm()["shoulder_pan.pos"] < 111.0
    w.close()


def test_torque_off_falls_and_retorque_does_not_jump():
    w = MujocoWorld("empty", realtime=False, start_pose={"shoulder_lift": 0.0, "elbow_flex": -60.0})
    before = w.read_arm()
    w.set_torque(False)
    w.step_seconds(2.0)
    fallen = w.read_arm()
    assert max(abs(fallen[k] - before[k]) for k in before) > 5.0, "卸力后臂应该在重力下动"
    w.set_torque(True)
    a = w.read_arm()
    w.step_seconds(0.5)
    b = w.read_arm()
    assert max(abs(a[k] - b[k]) for k in a) < 1.5, "上力矩时目标先写成当前位置，不应该跳"
    w.close()


def test_realtime_advance_follows_wall_clock():
    w = MujocoWorld("empty", realtime=True)
    w.read_arm()
    time.sleep(0.2)
    w.read_arm()
    assert 0.15 < w.data.time < 0.4
    w.close()


def test_cube_reset_is_seeded_and_arm_is_not_teleported():
    a = MujocoWorld("cube_pick", seed=7, realtime=False)
    b = MujocoWorld("cube_pick", seed=7, realtime=False)
    assert a.cube_pos() == b.cube_pos()
    x, y, z = a.cube_pos()
    assert CUBE_SPAWN_X[0] <= x <= CUBE_SPAWN_X[1] and CUBE_SPAWN_Y[0] <= y <= CUBE_SPAWN_Y[1]
    a.set_arm_goal({"shoulder_pan.pos": 25.0})
    a.step_seconds(1.0)
    q0 = a.read_arm()
    info = a.reset_objects()
    assert info["episode"] == 2 and a.status()["episode"] == 2
    assert a.read_arm() == q0, "重置只动物体，臂不瞬移"
    fixed = a.reset_objects(randomize=False)
    assert fixed["cube"] == [round(sum(CUBE_SPAWN_X) / 2, 4), round(sum(CUBE_SPAWN_Y) / 2, 4)]
    a.close()
    b.close()


def test_success_when_cube_rests_in_target_and_counts_once():
    w = MujocoWorld("cube_pick", seed=1, realtime=False)
    w.step_seconds(0.5)
    assert w.status()["success"] is False
    w.place_cube(*TARGET_CENTER, z=0.06)  # 从 6 cm 高处掉进目标区
    w.step_seconds(0.05)
    assert w.status()["success"] is False, "还在空中 / 还在动，不算成功"
    w.step_seconds(1.5)
    st = w.status()
    assert st["in_zone"] and st["success"] and st["successes"] == 1
    w.step_seconds(0.5)
    assert w.status()["successes"] == 1, "同一回合只记一次"
    w.reset_objects()
    assert w.status()["success"] is False
    w.close()


def _ik_down(w: MujocoWorld, q: dict[str, float], target) -> dict[str, float]:
    """测试用的小逆运动学（直接用 MuJoCo 的雅可比）：末端 gripperframe 到 target，夹爪竖直朝下。"""
    import numpy as np

    m, d = w.model, w.data
    sid = m.site("gripperframe").id
    joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
    dofs = [w._dadr[j] for j in joints]
    data = mujoco.MjData(m)
    data.qpos[:] = d.qpos
    for j, v in q.items():
        data.qpos[w._qadr[j.removesuffix(".pos")]] = math.radians(v)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(200):
        mujoco.mj_forward(m, data)
        x_axis = data.site_xmat[sid].reshape(3, 3)[:, 0]
        e_pos = np.asarray(target) - data.site_xpos[sid]
        e_rot = np.cross(x_axis, [0.0, 0.0, -1.0])  # 把夹爪 x 轴（指向）转到竖直向下
        if np.linalg.norm(e_pos) < 5e-4 and np.linalg.norm(e_rot) < 1e-2:
            break
        mujoco.mj_jacSite(m, data, jp, jr, sid)
        jac = np.vstack([jp[:, dofs], 0.3 * jr[:, dofs]])
        err = np.concatenate([e_pos, 0.3 * e_rot])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
        for j, a, v in zip(joints, dofs, dq, strict=True):
            lo, hi = w._range[j]
            data.qpos[w._qadr[j]] = min(hi, max(lo, data.qpos[w._qadr[j]] + 0.5 * v))
            _ = a
    out = dict(q)
    for j in joints:
        out[f"{j}.pos"] = math.degrees(float(data.qpos[w._qadr[j]]))
    return out


def test_gripper_can_pick_up_cube():
    """仿真里真的能抓起方块：张开爪、从上方下到方块两边、合上、抬起。验证接触和摩擦参数够用。"""
    w = MujocoWorld("cube_pick", seed=0, realtime=False)
    w.reset_objects(randomize=False)
    cx, cy, _ = w.cube_pos()
    q = w.read_arm()
    q["wrist_roll.pos"] = 90.0  # 两指水平张开
    q["gripper.pos"] = 60.0
    for z in (0.10, 0.05, 0.02):
        q = _ik_down(w, q, (cx, cy, z))
        w.set_arm_goal(q)
        w.step_seconds(1.0)
    q["gripper.pos"] = 0.0
    w.set_arm_goal(q)
    w.step_seconds(1.0)
    q = _ik_down(w, q, (cx, cy, 0.10))
    w.set_arm_goal(q)
    w.step_seconds(1.5)
    st = w.status()
    assert st["lifted"] and st["cube"][2] > 0.05, f"方块没被抓起来：{st}"
    w.close()


# ------------------------------------------------------------------ 接进控制进程
def make_ctl(profile: Profile | None = None):
    sent: list[dict] = []
    ctl = Controller(profile or default_mujoco_profile(), sent.append)
    ctl.connect()
    return ctl, queue.Queue(), sent


def run(ctl, inbox, sec):
    t0 = time.time()
    while time.time() - t0 < sec:
        inbox.put({"type": "heartbeat", "operator_ok": True})
        ctl.step(inbox)
        time.sleep(1 / 30)


def cmd(ctl, inbox, sent, name, **args):
    inbox.put({"type": "heartbeat", "operator_ok": True})
    inbox.put({"type": "cmd", "id": 99, "cmd": name, "args": args})
    ctl.step(inbox)
    return [m for m in sent if m["type"] == "ack"][-1]


def test_controller_mirror_and_scene_commands():
    ctl, inbox, sent = make_ctl()
    try:
        assert current_world() is ctl.hw.world
        run(ctl, inbox, 0.2)
        # 加载场景 + 预热渲染器要将近 1 s：不能因此报"服务器心跳断开"
        assert ctl.state.phase.value == "active" and ctl.state.mode == "hold", ctl.state.snapshot()
        tel = [m for m in sent if m["type"] == "telemetry"][-1]
        assert tel["hw"]["backend"] == "mujoco" and tel["hw"]["sim"]["scene"] == "cube_pick"
        assert any("MuJoCo 仿真" in m.get("msg", "") for m in sent if m["type"] == "event")

        assert cmd(ctl, inbox, sent, "set_mode", mode="teleop_mirror")["ok"]
        run(ctl, inbox, 2.5)
        err = max(abs(ctl.follower_q[k] - ctl.leader_q[k]) for k in ctl.follower_q if "gripper" not in k)
        assert err < 15.0, f"仿真从臂应该跟着模拟主臂：最大误差 {err:.1f}°"

        ack = cmd(ctl, inbox, sent, "sim", kind="scene_reset", seed=3)
        assert ack["ok"] and ack["result"]["sim"]["episode"] == 2
        ack = cmd(ctl, inbox, sent, "sim", kind="place_cube", where="target")
        assert ack["ok"]
        run(ctl, inbox, 1.0)
        tel = [m for m in sent if m["type"] == "telemetry"][-1]
        assert tel["hw"]["sim"]["success"] is True

        # 故障注入沿用模拟臂那一套
        assert cmd(ctl, inbox, sent, "sim", kind="read_error", duration_s=0.3)["ok"]
        run(ctl, inbox, 0.2)
        assert ctl.state.phase.value == "paused"
        assert not cmd(ctl, inbox, sent, "sim", kind="nope")["ok"]
        assert cmd(ctl, inbox, sent, "sim", kind="clear")["ok"]
        run(ctl, inbox, 0.2)

        # 急停卸力 → 仿真里伺服失效
        ctl.profile.safety.estop_action = "torque_off"
        assert cmd(ctl, inbox, sent, "estop", reason="test")["ok"]
        assert ctl.hw.world.torque is False
        assert cmd(ctl, inbox, sent, "reset_estop")["ok"]
        assert ctl.hw.world.torque is True
    finally:
        ctl.shutdown()
    assert current_world() is None


def test_scene_commands_refused_on_plain_sim():
    from lelab.control.profiles import default_sim_profile

    ctl, inbox, sent = make_ctl(default_sim_profile())
    try:
        ack = cmd(ctl, inbox, sent, "sim", kind="scene_reset")
        assert not ack["ok"] and "MuJoCo" in ack["error"]
    finally:
        ctl.shutdown()


def test_missing_scene_is_a_clear_connect_error():
    from lelab.control.hardware import HardwareError

    p = default_mujoco_profile()
    p.sim.scene = "nope"
    with pytest.raises(HardwareError, match="仿真场景加载失败"):
        Controller(p, lambda m: None).connect()


def test_real_leader_without_calibration_is_refused():
    from lelab.control.hardware import HardwareError

    p = default_mujoco_profile()
    p.leader.port = "/dev/does-not-exist"
    p.leader.calibration = ""
    with pytest.raises(HardwareError, match="标定"):
        Controller(p, lambda m: None).connect()
    assert current_world() is None, "连接失败时仿真世界要收掉"


@RENDER
def test_render_cameras_and_frame_command():
    import base64

    ctl, inbox, sent = make_ctl()
    try:
        w = ctl.hw.world
        for cam in ("front", "top", "overview", "wrist"):
            img = w.render(cam, 160, 120)
            assert img.shape == (120, 160, 3) and img.std() > 5, cam
        with pytest.raises(ValueError):
            w.render("nope")
        ack = cmd(ctl, inbox, sent, "sim_frame", camera="front", width=320, height=240)
        assert ack["ok"]
        jpg = base64.b64decode(ack["result"]["jpeg_b64"])
        assert jpg[:2] == b"\xff\xd8"
    finally:
        ctl.shutdown()


@RENDER
def test_inference_camera_reads_rendered_frames():
    from lelab.inference.cameras import MujocoCamera, make_camera
    from lelab.inference.settings import CameraSpec, default_settings

    s = default_settings("x", "mujoco")
    assert s.cameras[0].name == "front" and s.checkpoint.endswith("lelab-demo")

    ctl, inbox, sent = make_ctl()
    try:
        cam = make_camera(CameraSpec(name="front", width=64, height=48, fps=30), "mujoco")
        assert isinstance(cam, MujocoCamera)
        cam.connect()
        img = cam.read()
        assert img.shape == (48, 64, 3)
        other = make_camera(CameraSpec(name="side_cam", width=64, height=48), "mujoco")
        other.connect()  # 场景里没有的相机名退回 front
        assert other.camera == "front"
        other.disconnect()
        cam.disconnect()
    finally:
        ctl.shutdown()


def test_inference_camera_without_world_errors():
    from lelab.inference.cameras import MujocoCamera
    from lelab.inference.settings import CameraSpec

    with pytest.raises(RuntimeError, match="MuJoCo"):
        MujocoCamera(CameraSpec(name="front")).connect()


def test_mujoco_profile_is_created_by_default(tmp_path, monkeypatch):
    from lelab.control import profiles

    monkeypatch.setenv("LELAB_PLATFORM_PROFILES_DIR", str(tmp_path))
    names = {p.name for p in profiles.list_profiles()}
    assert "mujoco-cube" in names
    p = profiles.load_profile("mujoco-cube")
    assert p.backend == "mujoco" and p.sim.scene == "cube_pick" and p.leader.port == ""


# ------------------------------------------------------------------ 推理（演示策略 + 仿真相机）
@RENDER
def test_policy_runs_on_mujoco_with_rendered_camera(tmp_path, monkeypatch):
    from lelab.inference.demo.checkpoint import make_demo_checkpoint
    from lelab.inference.settings import CameraSpec, InferenceSettings

    monkeypatch.setenv("LELAB_PLATFORM_INFERENCE_DIR", str(tmp_path / "inference"))
    ckpt = tmp_path / "lelab-demo"
    make_demo_checkpoint(ckpt, cameras={"front": (240, 320)}, latency_ms=20.0, latency_jitter_ms=0.0)
    s = InferenceSettings(
        checkpoint=str(ckpt), device="cpu", task="把方块搬到右边", cameras=[CameraSpec(name="front")]
    )
    s.server.device = "cpu"
    s.engine = "rtc"
    ctl, inbox, sent = make_ctl()
    try:
        ack = cmd(ctl, inbox, sent, "set_mode", mode="policy", args={"settings": s.model_dump(mode="json")})
        assert ack["ok"], ack
        t0 = time.time()
        while time.time() - t0 < 60:
            run(ctl, inbox, 0.2)
            inf = [m for m in sent if m["type"] == "telemetry"][-1]["extra"].get("inference", {})
            if inf.get("phase") in ("ready", "failed"):
                break
        assert inf["phase"] == "ready", inf
        start = dict(ctl.follower_q)
        run(ctl, inbox, 3.0)
        moved = max(abs(ctl.follower_q[k] - start[k]) for k in start)
        assert moved > 3.0, "仿真从臂应该被策略带着动"
    finally:
        ctl.shutdown()


# ------------------------------------------------------------------ 端到端（真的拉起控制进程，走 HTTP）
@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("LELAB_PLATFORM_PROFILES_DIR", str(tmp_path / "profiles"))
    from lelab.control.manager import session_manager
    from lelab.server import app

    with TestClient(app) as c:
        yield c
        session_manager.stop()
        if session_manager.lifecycle.value == "fault":
            session_manager.reset_fault()


def _wait(fn, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError("等待超时")


def test_http_session_reset_and_frames(client):
    info = client.get("/platform/sim/info").json()
    assert info["mujoco"] and any(s["name"] == "cube_pick" for s in info["scenes"])
    # 没有会话时：清楚地拒绝
    assert client.post("/platform/sim/reset").status_code == 409

    r = client.post("/platform/session/start", json={"profile": "mujoco-cube"})
    assert r.status_code == 200, r.text
    tel = _wait(
        lambda: (client.get("/platform/status").json().get("telemetry") or {}).get("hw", {}).get("sim")
    )
    assert tel["scene"] == "cube_pick" and tel["episode"] == 1

    r = client.post("/platform/sim/reset", json={"seed": 5})
    assert r.status_code == 200 and r.json()["sim"]["episode"] == 2
    r = client.post("/platform/sim/place_cube", json={"where": "target"})
    assert r.status_code == 200
    _wait(lambda: client.get("/platform/status").json()["telemetry"]["hw"]["sim"].get("success"))
    assert client.post("/platform/sim/place_cube", json={}).status_code == 422

    if _can_render():
        r = client.get("/platform/sim/frame.jpg", params={"camera": "front", "width": 160, "height": 120})
        assert (
            r.status_code == 200
            and r.headers["content-type"] == "image/jpeg"
            and r.content[:2] == b"\xff\xd8"
        )
        r = client.get("/platform/sim/frame.jpg", params={"camera": "nope"})
        assert r.status_code == 409 and "没有相机" in r.json()["detail"]

    cmdline = client.get("/platform/command", params={"profile": "mujoco-cube"}).json()
    assert any("MuJoCo" in n for n in cmdline["notes"])
    assert client.post("/platform/session/stop").json()["state"] == "idle"


def test_http_frame_refused_for_plain_sim(client):
    r = client.post("/platform/session/start", json={"profile": "sim-default"})
    assert r.status_code == 200
    r = client.get("/platform/sim/frame.jpg")
    assert r.status_code == 409 and "MuJoCo" in r.json()["detail"]


def test_policy_camera_failure_pauses_instead_of_fault():
    """相机读不到画面（真相机线松了 / 仿真渲染跟不上）时，策略模式请求暂停，不让控制循环报故障。"""
    from lelab.control.modes import ControlContext
    from lelab.inference.mode import PolicyMode

    class _Sess:
        phase = "ready"

        def tick(self, q):
            raise RuntimeError("仿真相机 front 没有新画面")

    m = PolicyMode()
    m.session = _Sess()
    m._flush = lambda ctx: None
    ctx = ControlContext(profile=default_mujoco_profile(), hardware=None)
    assert m.step(ctx) is None
    assert "读取观测失败" in ctx.pause_request and "front" in ctx.pause_request
