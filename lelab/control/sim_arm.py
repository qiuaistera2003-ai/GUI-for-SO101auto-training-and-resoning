"""模拟 SO-101 主臂和从臂：不接硬件也能把整个平台跑通。

和 LeRobot 的 SO101Follower / SO101Leader 对外接口一致（键名 "<motor>.pos"、度 + 夹爪 0–100、
connect / get_observation / send_action / disconnect、主臂的 enable_torque / send_feedback），
所以控制进程里换成真机只是换一个工厂函数（见 hardware.py）。

模拟的物理：
- 从臂：每个关节朝目标做"一阶跟随 + 限速"（STS3215 位置环的粗略近似），叠加 0.05° 读数噪声；
  上力矩时 shoulder_lift 有约 1° 的重力下垂（真机 P 控制的稳态误差）；
  卸力时大臂、小臂在"重力"作用下慢慢掉到桌面姿态——用来直观看到"急停卸力 = 臂会掉"。
- 主臂：不上力矩时按一段平滑的多正弦轨迹自己动（假装有人在拉），可以暂停；
  上力矩后跟随 send_feedback 的目标（M2 的"只动主臂"、M4 的"暂停对齐"会用到）。

故障注入（给急停、看门狗、守卫做测试用）：
- "read_error"：接下来 N 秒 get_observation 抛异常（模拟串口丢包 / 线松了）；
- "latency"：接下来 N 秒每次读数多花 X 毫秒（模拟总线拥堵）；
- "leader_jump"：主臂某关节突然跳 60°（模拟标定错 / 读数跳变，看守卫限速）。
"""

from __future__ import annotations

import math
import random
import threading
import time

from .safety import MOTORS

# 标定中点即 0°（上游 LeRobot 新标定 / 官方 URDF 的零点），这里取一个"立着、略前倾"的姿态当起点
HOME_POSE: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -20.0,
    "elbow_flex": 30.0,
    "wrist_flex": 40.0,
    "wrist_roll": 0.0,
    "gripper": 10.0,
}
# 卸力后掉落的"桌面姿态"
REST_POSE: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -100.0,
    "elbow_flex": 95.0,
    "wrist_flex": 60.0,
    "wrist_roll": 0.0,
    "gripper": 2.0,
}


class SimFaultError(ConnectionError):
    """模拟的串口通信失败（真机上对应 LeRobot 的 'Incorrect status packet' 一类错误）。"""


class _Faults:
    def __init__(self) -> None:
        self.read_error_until = 0.0
        self.latency_until = 0.0
        self.latency_s = 0.0
        self.lock = threading.Lock()

    def inject(self, kind: str, duration_s: float, **kw) -> None:
        now = time.monotonic()
        with self.lock:
            if kind == "read_error":
                self.read_error_until = now + duration_s
            elif kind == "latency":
                self.latency_until = now + duration_s
                self.latency_s = float(kw.get("latency_ms", 150)) / 1000.0
            elif kind == "clear":
                self.read_error_until = 0.0
                self.latency_until = 0.0

    def before_read(self) -> None:
        now = time.monotonic()
        with self.lock:
            err = now < self.read_error_until
            lat = self.latency_s if now < self.latency_until else 0.0
        if lat:
            time.sleep(lat)
        if err:
            raise SimFaultError("模拟：串口读数失败")


class _SimJoints:
    """一组关节的一阶跟随 + 限速动力学，按调用时刻惰性积分，不需要后台线程。"""

    def __init__(self, start: dict[str, float], *, tau_s: float, max_speed: float, seed: int):
        self.q = dict(start)
        self.goal = dict(start)
        self.tau_s = tau_s
        self.max_speed = max_speed  # 度/秒（夹爪按 0–100/秒）
        self.torque = False
        self.t = time.monotonic()
        self.rng = random.Random(seed)
        self.lock = threading.Lock()

    def integrate(self, *, gravity_sag: float = 0.0, limp_drop: bool = True) -> None:
        now = time.monotonic()
        dt = min(now - self.t, 0.5)
        self.t = now
        if dt <= 0:
            return
        for m in MOTORS:
            if self.torque:
                goal = self.goal[m]
                if m == "shoulder_lift":
                    goal -= gravity_sag
                err = goal - self.q[m]
                v = err / self.tau_s
                v = max(-self.max_speed, min(self.max_speed, v))
                self.q[m] += v * dt
            elif limp_drop and m in ("shoulder_lift", "elbow_flex", "wrist_flex", "gripper"):
                # 卸力：大臂小臂往桌面掉，其余关节不动（主臂有摩擦、有人扶，不掉）
                err = REST_POSE[m] - self.q[m]
                self.q[m] += max(-60.0 * dt, min(60.0 * dt, err * 2.0 * dt))

    def read(self, noise: float) -> dict[str, float]:
        return {f"{m}.pos": self.q[m] + self.rng.gauss(0.0, noise) for m in MOTORS}


class SimSO101Follower:
    """模拟从臂。接口对齐 lerobot.robots.so_follower.SOFollower。"""

    name = "sim_so101_follower"
    supports_position_hold = True

    def __init__(
        self, *, id: str = "sim_follower", tau_s: float = 0.06, max_speed: float = 240.0, seed: int = 0
    ):
        self.id = id
        self._j = _SimJoints(HOME_POSE, tau_s=tau_s, max_speed=max_speed, seed=seed)
        self._connected = False
        self.faults = _Faults()
        self.disable_torque_on_disconnect = True

    @property
    def action_features(self) -> dict[str, type]:
        return {f"{m}.pos": float for m in MOTORS}

    @property
    def observation_features(self) -> dict[str, type]:
        return self.action_features

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = False) -> None:
        self._connected = True
        with self._j.lock:
            self._j.t = time.monotonic()
            self._j.goal = dict(self._j.q)
            self._j.torque = True

    def get_observation(self) -> dict[str, float]:
        if not self._connected:
            raise ConnectionError("模拟从臂未连接")
        self.faults.before_read()
        with self._j.lock:
            self._j.integrate(gravity_sag=1.0)
            return self._j.read(noise=0.05)

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        if not self._connected:
            raise ConnectionError("模拟从臂未连接")
        with self._j.lock:
            self._j.integrate(gravity_sag=1.0)
            for k, v in action.items():
                m = k.removesuffix(".pos")
                if m in self._j.goal:
                    self._j.goal[m] = float(v)
        return {k: float(v) for k, v in action.items() if k.endswith(".pos")}

    # 真机上对应 robot.bus.disable_torque() / enable_torque()
    def set_torque(self, enabled: bool) -> None:
        with self._j.lock:
            self._j.integrate(gravity_sag=1.0)
            self._j.torque = enabled
            if enabled:
                self._j.goal = dict(self._j.q)

    @property
    def torque_enabled(self) -> bool:
        return self._j.torque

    def disconnect(self) -> None:
        if self.disable_torque_on_disconnect:
            self.set_torque(False)
        self._connected = False


class SimSO101Leader:
    """模拟主臂。接口对齐 lerobot.teleoperators.so_leader.SOLeader。"""

    name = "sim_so101_leader"

    def __init__(self, *, id: str = "sim_leader", script: bool = True, seed: int = 1):
        self.id = id
        self._j = _SimJoints(HOME_POSE, tau_s=0.08, max_speed=120.0, seed=seed)
        self._connected = False
        self.faults = _Faults()
        self.script_enabled = script
        self._script_t0 = time.monotonic()
        self._script_paused_at: float | None = None
        self._jump: dict[str, float] = {}
        # M4：模拟"人手拉主臂"：卸力时按顺序走向这些目标（度/秒限速），走完停在最后一个
        self._hand_goals: list[dict[str, float]] = []
        self._hand_speed = 40.0
        self._hand_t = time.monotonic()

    @property
    def action_features(self) -> dict[str, type]:
        return {f"{m}.pos": float for m in MOTORS}

    @property
    def feedback_features(self) -> dict[str, type]:
        return self.action_features

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = False) -> None:
        self._connected = True
        self._script_t0 = time.monotonic()

    @staticmethod
    def _script_pose(t: float) -> dict[str, float]:
        """一段看起来像"人在拉主臂"的平滑轨迹：几个不可通约频率的正弦叠加。"""
        s = math.sin
        return {
            "shoulder_pan": 35.0 * s(0.31 * t) + 8.0 * s(0.83 * t + 1.0),
            "shoulder_lift": -20.0 + 25.0 * s(0.23 * t + 0.5),
            "elbow_flex": 30.0 - 25.0 * s(0.23 * t + 0.5) + 10.0 * s(0.57 * t),
            "wrist_flex": 40.0 + 20.0 * s(0.41 * t + 2.0),
            "wrist_roll": 45.0 * s(0.19 * t + 0.3),
            "gripper": 50.0 + 45.0 * math.tanh(3.0 * s(0.27 * t)),
        }

    def set_script(self, enabled: bool) -> None:
        now = time.monotonic()
        if enabled and not self.script_enabled and self._script_paused_at is not None:
            self._script_t0 += now - self._script_paused_at
            self._script_paused_at = None
        elif not enabled and self.script_enabled:
            self._script_paused_at = now
        self.script_enabled = enabled

    def inject_jump(self, motor: str = "shoulder_pan", delta: float = 60.0) -> None:
        self._jump[motor] = self._jump.get(motor, 0.0) + delta

    def clear_jump(self) -> None:
        self._jump.clear()

    def set_hand(self, goals: list[dict[str, float]], speed: float = 40.0) -> None:
        """M4：模拟人手把主臂依次拉到 goals（只在卸力时动）。goals 为空 = 松手（停在原地）。"""
        with self._j.lock:
            self._hand_goals = [{k.removesuffix(".pos"): float(v) for k, v in g.items()} for g in goals if g]
            self._hand_speed = max(1.0, float(speed))
            self._hand_t = time.monotonic()
        if goals:
            self.set_script(False)

    @property
    def hand_busy(self) -> bool:
        return bool(self._hand_goals)

    def _hand_step(self) -> None:
        now = time.monotonic()
        dt = min(0.1, now - self._hand_t)
        self._hand_t = now
        if not self._hand_goals:
            return
        goal = self._hand_goals[0]
        step = self._hand_speed * dt
        done = True
        for m, g in goal.items():
            if m not in self._j.q:
                continue
            d = g - self._j.q[m]
            if abs(d) > step:
                self._j.q[m] += step if d > 0 else -step
                done = False
            else:
                self._j.q[m] = g
        self._j.t = now
        if done:
            self._hand_goals.pop(0)

    def get_action(self) -> dict[str, float]:
        if not self._connected:
            raise ConnectionError("模拟主臂未连接")
        self.faults.before_read()
        with self._j.lock:
            if self._j.torque:
                self._j.integrate()
                self._hand_t = time.monotonic()
            elif self._hand_goals:
                self._hand_step()
            elif self.script_enabled:
                t = time.monotonic() - self._script_t0
                self._j.q = self._script_pose(t)
                self._j.t = time.monotonic()
            out = self._j.read(noise=0.05)
        for m, d in self._jump.items():
            out[f"{m}.pos"] += d
        return out

    def enable_torque(self) -> None:
        with self._j.lock:
            self._j.torque = True
            self._j.goal = dict(self._j.q)
            self._j.t = time.monotonic()

    def disable_torque(self) -> None:
        with self._j.lock:
            was_on = self._j.torque
            self._j.torque = False
        # 从"上力矩"切回卸力时，脚本位置和当前位置可能差很多，直接接着走会跳：暂停脚本，等用户手动再开
        if was_on:
            self.set_script(False)

    @property
    def torque_enabled(self) -> bool:
        return self._j.torque

    def send_feedback(self, feedback: dict[str, float]) -> None:
        with self._j.lock:
            for k, v in feedback.items():
                m = k.removesuffix(".pos")
                if m in self._j.goal:
                    self._j.goal[m] = float(v)

    def disconnect(self) -> None:
        self._connected = False


class SimMotorsBus:
    """假舵机总线：塞进真正的 LeRobot SO101Follower / SO101Leader 里用（后端 "fakebus"）。

    和 M0 的 verify_noarm.py 里的 FakeBus 是同一个思路，只是把"理想跟随"换成了上面的一阶 + 限速动力学，
    主臂在卸力时按脚本动。这样真机那条代码路径（连接顺序、标定写入、configure、send_action 的返回值）
    不接臂也能跑一遍；差别只剩真正的串口通信。
    """

    def __init__(
        self, port: str = "", motors: dict | None = None, calibration=None, *, role: str = "follower", **_
    ):
        self.port = port
        self.motors = motors or dict.fromkeys(MOTORS)
        self.calibration = calibration or {}
        self.role = role
        self.is_connected = False
        self.is_calibrated = True
        self.faults = _Faults()
        self._j = _SimJoints(HOME_POSE, tau_s=0.06 if role == "follower" else 0.08, max_speed=240.0, seed=7)
        self._script_t0 = time.monotonic()
        self.script_enabled = role == "leader"

    def _step(self) -> None:
        if self.role == "follower":
            self._j.integrate(gravity_sag=1.0)
        else:
            self._j.integrate(limp_drop=False)

    # ---- 连接 / 力矩 ----
    def connect(self, *a, **k) -> None:
        self.is_connected = True
        self._j.t = time.monotonic()

    def disconnect(self, disable_torque: bool = True, *a, **k) -> None:
        if disable_torque:
            self.disable_torque()
        self.is_connected = False

    def enable_torque(self, *a, **k) -> None:
        with self._j.lock:
            self._step()
            self._j.goal = dict(self._j.q) if not self._j.torque else self._j.goal
            self._j.torque = True

    def disable_torque(self, *a, **k) -> None:
        with self._j.lock:
            self._step()
            self._j.torque = False

    @property
    def torque_enabled(self) -> bool:
        return self._j.torque

    class _TorqueDisabled:
        def __init__(self, bus):
            self.bus = bus

        def __enter__(self):
            self.bus.disable_torque()

        def __exit__(self, *exc):
            self.bus.enable_torque()

    def torque_disabled(self, *a, **k):
        return SimMotorsBus._TorqueDisabled(self)

    # ---- 读写 ----
    def sync_read(self, data_name: str, motors=None, **_) -> dict[str, float]:
        if data_name != "Present_Position":
            return dict.fromkeys(self.motors, 0.0)
        self.faults.before_read()
        with self._j.lock:
            if self.role == "leader" and not self._j.torque and self.script_enabled:
                t = time.monotonic() - self._script_t0
                self._j.q = SimSO101Leader._script_pose(t)
                self._j.t = time.monotonic()
            else:
                self._step()
            return {k.removesuffix(".pos"): v for k, v in self._j.read(noise=0.05).items()}

    def sync_write(self, data_name: str, values: dict, **_) -> None:
        if data_name != "Goal_Position":
            return
        with self._j.lock:
            self._step()
            for m, v in values.items():
                if m in self._j.goal:
                    self._j.goal[m] = float(v)

    # ---- 其余配置类调用（configure_motors、set_operating_mode、write、write_calibration……）一律忽略 ----
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None
