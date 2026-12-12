"""硬件后端：同一套接口，背后是模拟臂、MuJoCo 物理仿真或真机（LeRobot 0.7 的 SO101Follower / SO101Leader）。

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
        self.world: Any = None  # mujoco 后端的 MujocoWorld
        self.leader_is_real = False  # mujoco 后端接了真主臂
        self.render_error: str | None = None  # mujoco 后端：渲染不了（没有 OpenGL）时的原因

    # ---------- 连接 ----------
    def connect(self) -> None:
        if self.backend == "sim":
            self._connect_sim()
        elif self.backend == "real":
            self._connect_real()
        elif self.backend == "fakebus":
            self._connect_fakebus()
        elif self.backend == "mujoco":
            self._connect_mujoco()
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

    def _connect_mujoco(self) -> None:
        """从臂 = MuJoCo 里的 SO-101；主臂 = 模拟主臂（端口留空）或真主臂（填了端口）。

        "真主臂 + 仿真从臂"可以在不让真从臂动的情况下练遥操作、录仿真数据、测接管。
        """
        from ..sim import INSTALL_HINT
        from .mujoco_arm import MujocoSO101Follower
        from .sim_arm import SimSO101Leader

        try:
            from ..sim.world import MujocoWorld, set_current_world
        except ImportError as e:  # pragma: no cover - 由 require_mujoco 统一给出中文提示
            raise HardwareError(INSTALL_HINT) from e

        sim = self.profile.sim
        try:
            world = MujocoWorld(sim.scene, seed=sim.seed, randomize=sim.randomize)
        except ImportError as e:
            raise HardwareError(str(e)) from e
        except (FileNotFoundError, ValueError) as e:
            raise HardwareError(f"仿真场景加载失败：{e}") from e
        self.world = world
        set_current_world(world)
        # 泛化热力图：每个结束的回合（方块起始位置、人 / 策略、成败）追加到 JSONL，热力图页面导入
        profile_name = self.profile.name

        def _log_episode(rec: dict) -> None:
            from ..genmap.simlog import append_sim_episode

            append_sim_episode(profile_name, rec)

        world.on_episode_end = _log_episode
        # 先把渲染器建好：建 OpenGL 上下文会卡住整个进程零点几秒，放在控制循环开始前做
        self.render_error = world.warmup(640, 480) or world.warmup(320, 240)
        if self.render_error:
            logger.warning("仿真画面不可用：%s", self.render_error)
        follower = MujocoSO101Follower(world, id=self.profile.follower.calibration or "mujoco_follower")
        follower.disable_torque_on_disconnect = self.profile.safety.disconnect_torque_off
        follower.connect()
        self.follower = follower

        ld = self.profile.leader
        if ld is None:
            return
        try:
            if ld.port:
                self.leader = self._connect_real_leader(ld.port, ld.calibration)
                self.leader_is_real = True
            else:
                self.leader = SimSO101Leader(id=ld.calibration or "sim_leader", script=sim.leader_script)
                self.leader.connect()
        except Exception:
            world.close()
            self.follower = None
            raise

    def _connect_real_leader(self, port: str, calibration: str):
        """只连一条真主臂（mujoco 档案里填了主臂端口时）。"""
        import os

        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

        from ..utils.config import LEADER_CONFIG_PATH
        from ..utils.devices import safe_disconnect_device

        if not calibration:
            raise HardwareError("档案里填了主臂端口，但没有选主臂标定文件")
        if not os.path.exists(os.path.join(LEADER_CONFIG_PATH, calibration)):
            raise HardwareError(f"找不到主臂标定文件 {calibration}（应在 {LEADER_CONFIG_PATH}）")
        leader = SO101Leader(SO101LeaderConfig(port=port, id=os.path.splitext(calibration)[0]))
        try:
            try:
                leader.bus.connect()
            except Exception as e:
                raise HardwareError(f"连不上主臂（{port}）：检查 USB 和电源") from e
            leader.bus.disable_torque()
            leader.bus.write_calibration(leader.calibration)
            leader.configure()
        except Exception:
            safe_disconnect_device(leader, logger, "connect failure")
            raise
        return leader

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
        if self.backend in ("sim", "mujoco"):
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

    def _leader_on_bus(self) -> bool:
        """主臂是不是真 LeRobot 类（真机、假总线、mujoco 档案接了真主臂）。"""
        return self.backend in ("real", "fakebus") or self.leader_is_real

    def set_leader_torque(self, enabled: bool) -> None:
        if self.leader is None:
            return
        if enabled:
            if self._leader_on_bus():  # 同上，防止上力矩瞬间跳
                bus = self.leader.bus
                bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))
            self.leader.enable_torque()
        else:
            self.leader.disable_torque()

    # ---------- 模拟专用 ----------
    def sim_command(self, kind: str, args: dict) -> dict | None:
        if self.backend not in ("sim", "fakebus", "mujoco"):
            raise HardwareError("故障注入只在模拟臂上可用")
        if kind in ("scene_reset", "place_cube"):
            return self._scene_command(kind, args)
        if self.backend == "mujoco" and kind.startswith("leader") and self.leader_is_real:
            raise HardwareError("接的是真主臂：模拟主臂的命令不可用")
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
        return None

    def _scene_command(self, kind: str, args: dict) -> dict:
        if self.world is None:
            raise HardwareError("只有 MuJoCo 仿真档案能重置场景")
        if kind == "scene_reset":
            seed = args.get("seed")
            randomize = args.get("randomize")
            at = None
            if args.get("x") is not None and args.get("y") is not None:
                at = (float(args["x"]), float(args["y"]))
            try:
                return self.world.reset_objects(
                    seed=int(seed) if seed is not None else None,
                    randomize=bool(randomize) if randomize is not None else None,
                    at=at,
                )
            except ValueError as e:
                raise HardwareError(str(e)) from e
        # place_cube：测试 / 演示用，把方块直接放到某处（例如目标区，用来验证"成功"判定）
        if args.get("where") == "target":
            from ..sim.scenes import TARGET_CENTER

            x, y = TARGET_CENTER
        else:
            x, y = float(args["x"]), float(args["y"])
        try:
            self.world.place_cube(x, y)
        except ValueError as e:
            raise HardwareError(str(e)) from e
        return {"cube": [x, y]}

    def note_driver(self, driver: str, dt: float, label: str | None = None) -> None:
        """控制循环每帧告诉仿真世界：这一帧从臂是人在开还是策略在开（泛化热力图按这个分示教 / 测试）。"""
        if self.world is not None:
            self.world.note_driver(driver, dt, label)

    def sim_frame(
        self, camera: str, width: int, height: int, quality: int = 75, hide_cube: bool = False
    ) -> bytes:
        if self.world is None:
            raise HardwareError("只有 MuJoCo 仿真档案有仿真画面")
        from ..sim.world import SimRenderError

        try:
            return self.world.render_jpeg(camera, width, height, quality, hide_cube=hide_cube)
        except SimRenderError as e:
            raise HardwareError(str(e)) from e

    def extra_status(self) -> dict:
        st: dict[str, Any] = {"backend": self.backend}
        if self.backend == "mujoco" and self.world is not None:
            st["follower_torque"] = self.world.torque
            st["sim"] = self.world.status()
            if self.render_error:
                st["sim"]["render_error"] = self.render_error
            st["leader_real"] = self.leader_is_real
            if self.leader is not None and not self.leader_is_real:
                st["leader_torque"] = self.leader.torque_enabled
                st["leader_script"] = self.leader.script_enabled
        elif self.backend == "sim" and self.follower is not None:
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
            if self.backend == "sim" or (
                self.backend == "mujoco" and (is_follower or not self.leader_is_real)
            ):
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
        if self.world is not None:
            self.world.close()
            self.world = None
        self.follower = None
        self.leader = None
