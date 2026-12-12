"""硬件后端：同一套接口，背后是模拟臂或真机（LeRobot 0.7 的 SO101Follower / SO101Leader）。

控制进程只和 Hardware 打交道。真机部分照搬 LeLab teleoperate.py 的连接顺序
（先连总线 → 卸力写标定 → configure），连接失败时报出是哪条臂、哪个端口。
"""

from __future__ import annotations

import logging
from typing import Any

from .profiles import Profile

logger = logging.getLogger(__name__)


class HardwareError(RuntimeError):
    pass


class Hardware:
    """持有从臂（必有）和主臂（可选）。所有方法都只在控制进程的控制线程里调用。"""

    def __init__(self, profile: Profile):
        self.profile = profile
        self.backend = profile.backend
        self.follower: Any = None
        self.leader: Any = None

    # ---------- 连接 ----------
    def connect(self) -> None:
        if self.backend == "sim":
            self._connect_sim()
        elif self.backend == "real":
            self._connect_real()
        elif self.backend == "fakebus":
            self._connect_fakebus()
        else:
            raise HardwareError(f"未知后端 {self.backend!r}")

    def _connect_sim(self) -> None:
        from .sim_arm import SimSO101Follower, SimSO101Leader

        sim = self.profile.sim
        self.follower = SimSO101Follower(id=self.profile.follower.calibration or "sim_follower")
        self.follower.disable_torque_on_disconnect = self.profile.safety.disconnect_torque_off
        self.follower.connect()
        if self.profile.leader is not None:
            self.leader = SimSO101Leader(
                id=self.profile.leader.calibration or "sim_leader", script=sim.leader_script
            )
            self.leader.connect()

    def _connect_fakebus(self) -> None:
        """真 LeRobot 类 + 假总线：走一遍真机代码路径（除了串口和标定文件）。"""
        from unittest.mock import patch

        from .sim_arm import SimMotorsBus

        def factory(role):
            return lambda *a, **k: SimMotorsBus(*a, role=role, **k)

        with (
            patch("lerobot.robots.so_follower.so_follower.SerialMotorsBus", side_effect=factory("follower")),
            patch("lerobot.teleoperators.so_leader.so_leader.SerialMotorsBus", side_effect=factory("leader")),
        ):
            self._connect_real(fake=True)
        if self.leader is not None and not self.profile.sim.leader_script:
            self.leader.bus.script_enabled = False

    def _connect_real(self, fake: bool = False) -> None:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

        from ..utils.config import setup_calibration_files, setup_follower_calibration_file
        from ..utils.devices import safe_disconnect_device

        p = self.profile
        if fake:
            p = p.model_copy(deep=True)
            p.follower.port = p.follower.port or "/dev/fake-follower"
            if p.leader is not None:
                p.leader.port = p.leader.port or "/dev/fake-leader"
        if not p.follower.port:
            raise HardwareError("档案里没有填从臂端口")
        leader_cal = p.leader.calibration if p.leader else None
        if p.leader is not None and not p.leader.port:
            raise HardwareError("档案里没有填主臂端口")

        if not fake and not p.follower.calibration:
            raise HardwareError("档案里没有选从臂标定文件")
        if not fake and p.leader is not None and not leader_cal:
            raise HardwareError("档案里没有选主臂标定文件")
        # setup_calibration_files 需要两份都给；没有主臂时只处理从臂。假总线不碰你的标定目录
        if fake:
            import os

            follower_id = os.path.splitext(p.follower.calibration or "fakebus_follower")[0]
            leader_id = os.path.splitext(leader_cal or "fakebus_leader")[0] if p.leader else None
        elif leader_cal:
            leader_id, follower_id = setup_calibration_files(leader_cal, p.follower.calibration)
        else:
            import os

            follower_id = os.path.splitext(p.follower.calibration)[0]
            leader_id = None
            setup_follower_calibration_file(p.follower.calibration)

        robot = SO101Follower(
            SO101FollowerConfig(
                port=p.follower.port,
                id=follower_id,
                disable_torque_on_disconnect=p.safety.disconnect_torque_off,
            )
        )
        leader = None
        try:
            try:
                robot.bus.connect()
            except Exception as e:
                raise HardwareError(f"连不上从臂（{p.follower.port}）：检查 USB 和电源") from e
            robot.bus.disable_torque()
            robot.bus.write_calibration(robot.calibration)
            robot.configure()

            if p.leader is not None:
                leader = SO101Leader(SO101LeaderConfig(port=p.leader.port, id=leader_id))
                try:
                    leader.bus.connect()
                except Exception as e:
                    raise HardwareError(f"连不上主臂（{p.leader.port}）：检查 USB 和电源") from e
                leader.bus.disable_torque()
                leader.bus.write_calibration(leader.calibration)
                leader.configure()
        except Exception:
            safe_disconnect_device(robot, logger, "connect failure")
            safe_disconnect_device(leader, logger, "connect failure")
            raise
        self.follower = robot
        self.leader = leader

    # ---------- 读写 ----------
    def read_follower(self) -> dict[str, float]:
        obs = self.follower.get_observation()
        return {k: float(v) for k, v in obs.items() if k.endswith(".pos")}

    def read_leader(self) -> dict[str, float] | None:
        if self.leader is None:
            return None
        return {k: float(v) for k, v in self.leader.get_action().items()}

    def send_follower(self, action: dict[str, float]) -> dict[str, float]:
        return self.follower.send_action(action)

    def send_leader(self, action: dict[str, float]) -> None:
        if self.leader is not None:
            self.leader.send_feedback(action)

    def set_follower_torque(self, enabled: bool) -> None:
        if self.backend == "sim":
            self.follower.set_torque(enabled)
        else:  # 真机和假总线走同一段
            bus = self.follower.bus
            if enabled:
                # 先把目标写成当前位置再上力矩，否则舵机会冲向卸力前的旧目标
                present = bus.sync_read("Present_Position")
                bus.sync_write("Goal_Position", present)
                bus.enable_torque()
            else:
                bus.disable_torque()

    def set_leader_torque(self, enabled: bool) -> None:
        if self.leader is None:
            return
        if enabled:
            if self.backend != "sim":  # 同上，防止上力矩瞬间跳
                bus = self.leader.bus
                bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))
            self.leader.enable_torque()
        else:
            self.leader.disable_torque()

    # ---------- 模拟专用 ----------
    def sim_command(self, kind: str, args: dict) -> None:
        if self.backend not in ("sim", "fakebus"):
            raise HardwareError("故障注入只在模拟臂上可用")
        fake = self.backend == "fakebus"
        duration = float(args.get("duration_s", 2.0))
        extra = {k: v for k, v in args.items() if k not in ("kind", "duration_s")}
        if kind in ("read_error", "latency", "clear"):
            (self.follower.bus if fake else self.follower).faults.inject(kind, duration, **extra)
            if kind == "clear" and self.leader is not None and not fake:
                self.leader.clear_jump()
        elif kind == "leader_jump":
            if self.leader is None:
                raise HardwareError("档案没有主臂")
            if fake:
                raise HardwareError("假总线后端不支持主臂跳变注入，请用 sim 后端")
            self.leader.inject_jump(args.get("motor", "shoulder_pan"), float(args.get("delta", 60.0)))
        elif kind == "leader_hand":
            # M4：模拟人手拉主臂（只在 sim 后端；卸力时才会动）
            if self.leader is None:
                raise HardwareError("档案没有主臂")
            if fake:
                raise HardwareError("假总线后端不支持模拟人手，请用 sim 后端")
            self.leader.set_hand(list(args.get("goals") or []), float(args.get("speed", 40.0)))
        elif kind == "leader_script":
            if self.leader is None:
                raise HardwareError("档案没有主臂")
            if fake:
                self.leader.bus.script_enabled = bool(args.get("enabled", True))
            else:
                self.leader.set_script(bool(args.get("enabled", True)))
        else:
            raise HardwareError(f"未知的模拟命令 {kind!r}")

    def extra_status(self) -> dict:
        st: dict[str, Any] = {"backend": self.backend}
        if self.backend == "sim" and self.follower is not None:
            st["follower_torque"] = self.follower.torque_enabled
            if self.leader is not None:
                st["leader_torque"] = self.leader.torque_enabled
                st["leader_script"] = self.leader.script_enabled
        elif self.backend == "fakebus" and self.follower is not None:
            st["follower_torque"] = self.follower.bus.torque_enabled
            if self.leader is not None:
                st["leader_torque"] = self.leader.bus.torque_enabled
                st["leader_script"] = self.leader.bus.script_enabled
        return st

    # ---------- 断开 ----------
    def disconnect(self, keep_torque: bool = False) -> None:
        """keep_torque=True：只关端口不卸力（故障退出时用，从臂停在最后的目标上不会掉）。"""
        from ..utils.devices import safe_disconnect_device

        for dev in (self.leader, self.follower):
            if dev is None:
                continue
            is_follower = dev is self.follower
            if self.backend == "sim":
                try:
                    if keep_torque and is_follower:
                        dev.disable_torque_on_disconnect = False
                    dev.disconnect()
                except Exception as e:  # pragma: no cover
                    logger.warning("模拟臂断开出错：%s", e)
            elif keep_torque and is_follower:
                try:
                    dev.bus.disconnect(disable_torque=False)
                except Exception as e:  # pragma: no cover
                    logger.warning("关闭从臂端口出错：%s", e)
            else:
                safe_disconnect_device(dev, logger, "platform disconnect")
        self.follower = None
        self.leader = None
