"""MuJoCo 里的 SO-101 从臂：对外接口和模拟臂 SimSO101Follower 一样（也就和 LeRobot SO101Follower 一样）。

键名 "<motor>.pos"、单位度（夹爪 0–100），connect / get_observation / send_action / set_torque / disconnect。
控制进程换成它只是 hardware.py 里多一个分支；推理、接管、点动、急停都不用改。

和纯模拟臂的区别：背后是真的刚体动力学（关节阻尼、摩擦、重力、位置伺服的力矩上限、碰撞、接触），
桌上有方块可以抓，有相机可以给策略看画面。故障注入（读数失败、总线卡顿）沿用模拟臂的那一套。
"""

from __future__ import annotations

from .sim_arm import _Faults


class MujocoSO101Follower:
    name = "mujoco_so101_follower"
    supports_position_hold = True

    def __init__(self, world, *, id: str = "mujoco_follower"):
        self.id = id
        self.world = world
        self.faults = _Faults()
        self.disable_torque_on_disconnect = True
        self._connected = False

    @property
    def action_features(self) -> dict[str, type]:
        from .safety import MOTORS

        return {f"{m}.pos": float for m in MOTORS}

    @property
    def observation_features(self) -> dict[str, type]:
        return self.action_features

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = False) -> None:
        self._connected = True
        self.world.set_torque(True)

    def get_observation(self) -> dict[str, float]:
        if not self._connected:
            raise ConnectionError("仿真从臂未连接")
        self.faults.before_read()
        return self.world.read_arm()

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        if not self._connected:
            raise ConnectionError("仿真从臂未连接")
        self.world.set_arm_goal(action)
        return {k: float(v) for k, v in action.items() if k.endswith(".pos")}

    def set_torque(self, enabled: bool) -> None:
        self.world.set_torque(enabled)

    @property
    def torque_enabled(self) -> bool:
        return self.world.torque

    def disconnect(self) -> None:
        if self.disable_torque_on_disconnect:
            self.world.set_torque(False)
        self._connected = False
