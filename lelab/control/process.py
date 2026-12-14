"""控制进程：每个会话一个，独占硬件，崩溃不拖垮网页。

启动：python -m lelab.control.process --host 127.0.0.1 --port <p> --token <t>
（由 manager.py 拉起，连回服务器开的本地端口。）

控制循环每帧做的事（顺序就是优先级）：
1. 处理服务器发来的命令和心跳；
2. 看门狗：服务器心跳超时 → 暂停；浏览器心跳断（operator_ok=False）且当前模式要求有人 → 暂停；
   服务器彻底失联超过 orphan_timeout_s → 断开硬件并退出；
3. 读从臂（失败或太慢计数，到阈值暂停 / 故障）、读主臂；
4. 只有 ACTIVE 才让模式出目标 → SafetyGuard → 下发；PAUSED / ESTOP 时保持；
5. 按 telemetry_hz 发遥测。
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import math
import os
import queue
import signal
import socket
import sys
import threading
import time
from collections import deque

from .hardware import Hardware, HardwareError
from .kinematics import ee_position
from .modes import ControlContext, ControlMode, HoldMode, get_mode
from .profiles import Profile
from .protocol import PROTOCOL_VERSION, Channel
from .safety import MOTORS, SafetyConfig, SafetyGuard
from .state import ControlState, PauseReason, Phase, TransitionError

try:  # M0 约定：控制循环一律用 LeRobot 的 precise_sleep（macOS 上纯 time.sleep 会多睡 2–3 ms）
    from lerobot.utils.robot_utils import precise_sleep
except Exception:  # pragma: no cover - 没装 lerobot 时退回

    def precise_sleep(seconds: float) -> None:
        end = time.perf_counter() + seconds
        if seconds > 0.006:
            time.sleep(seconds - 0.005)
        while time.perf_counter() < end:
            pass


logger = logging.getLogger("lelab.control.process")


def _strip(d: dict[str, float] | None) -> dict[str, float] | None:
    if d is None:
        return None
    return {k.removesuffix(".pos"): round(float(v), 3) for k, v in d.items()}


class Controller:
    def __init__(self, profile: Profile, send, *, clock=time.monotonic):
        self.profile = profile
        self.send = send
        self.clock = clock
        self.state = ControlState()
        self.guard = SafetyGuard(SafetyConfig.from_dict(profile.safety.model_dump()))
        # M2：主臂也有守卫。主臂减速比低、保持力小，每帧限速取从臂的 2/3
        leader_cfg = SafetyConfig.from_dict(profile.safety.model_dump())
        leader_cfg.max_step = {k: v * 2.0 / 3.0 for k, v in leader_cfg.max_step.items()}
        self.leader_guard = SafetyGuard(leader_cfg)
        self.leader_last_sent: dict[str, float] | None = None
        self.leader_guard_flags: dict = {"limit": [], "step": [], "rejected": None}
        self.hw = Hardware(profile)
        self.mode: ControlMode = HoldMode()
        self.pending_mode_args: dict | None = None

        now = clock()
        self.last_server_hb = now
        self.channel_open = True
        self.operator_ok = False
        self.running = True
        self.exit_code = 0

        self.last_sent: dict[str, float] | None = None
        self.follower_q: dict[str, float] = {}
        self.leader_q: dict[str, float] | None = None
        self.leader_torque_on = False
        self.follower_torque_on = True
        self.read_fail = 0
        self.leader_fail = 0
        self.last_read_ms = 0.0
        self.last_guard: dict = {"limit": [], "step": [], "rejected": None}
        self.tick_n = 0
        self.periods: deque[float] = deque(maxlen=90)
        self.overruns = 0
        self.ctx = ControlContext(profile=profile, hardware=self.hw)
        self._last_telemetry = 0.0

    # ------------------------------------------------------------ 生命周期
    def connect(self) -> None:
        self.hw.connect()
        self.follower_q = self.hw.read_follower()
        self.leader_q = self.hw.read_leader()
        self.last_sent = dict(self.follower_q)
        # 服务器只在收到 ready 之后才开始发心跳：连接硬件（真机几秒、仿真加载场景约 1 s）的时间不算失联
        self.last_server_hb = self.clock()
        label = {"sim": "模拟臂", "fakebus": "假总线", "mujoco": "MuJoCo 仿真", "real": "真机"}.get(
            self.profile.backend, self.profile.backend
        )
        if self.profile.backend == "mujoco" and self.hw.leader_is_real:
            label += " + 真主臂"
        self._event("info", f"已连接（{label}），进入保持")
        if self.hw.render_error:
            self._event("warn", f"仿真画面不可用（物理仿真照常）：{self.hw.render_error}")

    def shutdown(self) -> None:
        with contextlib.suppress(Exception):
            self.mode.on_exit(self.ctx)
        try:
            # 正常断开按档案的 disconnect_torque_off；故障 / 失联退出一律不卸力（卸力臂会掉）
            self.hw.disconnect(keep_torque=self.exit_code != 0)
        except Exception as e:  # pragma: no cover
            logger.warning("断开硬件出错：%s", e)

    # ------------------------------------------------------------ 消息
    def _event(self, level: str, msg: str) -> None:
        self.send({"type": "event", "level": level, "msg": msg, "t": time.time()})

    def handle_message(self, msg: dict) -> None:
        t = msg.get("type")
        if t == "heartbeat":
            self.last_server_hb = self.clock()
            self.operator_ok = bool(msg.get("operator_ok"))
        elif t == "cmd":
            cid = msg.get("id")
            try:
                result = self.dispatch(msg.get("cmd", ""), msg.get("args") or {})
                self.send({"type": "ack", "id": cid, "ok": True, "error": None, "result": result})
            except (TransitionError, HardwareError, KeyError, ValueError) as e:
                self.send({"type": "ack", "id": cid, "ok": False, "error": str(e).strip("'\"")})
            except Exception as e:  # pragma: no cover - 防御
                logger.exception("命令出错")
                self.send({"type": "ack", "id": cid, "ok": False, "error": f"{type(e).__name__}: {e}"})
        elif t == "channel_closed":
            self.channel_open = False

    def dispatch(self, cmd: str, args: dict):
        if cmd == "estop":
            self.do_estop(args.get("reason", "user"))
        elif cmd == "reset_estop":
            self.do_reset_estop()
        elif cmd == "pause":
            self.do_pause(PauseReason.USER)
        elif cmd == "resume":
            self.do_resume()
        elif cmd == "set_mode":
            self.do_set_mode(args.get("mode", ""), args.get("args") or {})
        elif cmd == "mode_cmd":
            return self.do_mode_cmd(args)
        elif cmd == "leader_torque":
            self.do_leader_torque(bool(args.get("enabled")))
        elif cmd == "sim":
            kind = args.get("kind", "")
            res = self.hw.sim_command(kind, args)
            if kind == "leader_hand":
                n = len(args.get("goals") or [])
                self._event("info", f"模拟人手：把主臂拉向 {n} 个目标" if n else "模拟人手：松手")
            elif kind == "scene_reset":
                where = (res or {}).get("cube")
                self._event(
                    "info",
                    f"仿真场景重置：第 {res['episode']} 回合" + (f"，方块在 {where}" if where else ""),
                )
            elif kind == "place_cube":
                self._event("info", f"仿真：方块放到 {(res or {}).get('cube')}")
            else:
                self._event("warn", f"模拟故障注入：{kind}")
            if res is not None:
                return {**self.state.snapshot(), "sim": res}
        elif cmd == "sim_frame":
            # 正常运行时这条命令在 _reader 里就被分走了（不进控制线程，见 _offloop）；这里给同进程测试用
            return sim_frame_result(self.hw, args)
        elif cmd == "shutdown":
            self.running = False
        elif cmd == "ping":
            return {"t": time.time()}
        else:
            raise ValueError(f"未知命令 {cmd!r}")
        return self.state.snapshot()

    # ------------------------------------------------------------ 状态转移的副作用
    def _server_ok(self) -> bool:
        timeout = self.profile.safety.server_timeout_ms / 1000.0
        return self.channel_open and (self.clock() - self.last_server_hb) < timeout

    def _operator_ok(self) -> bool:
        return self.operator_ok or not self.profile.safety.require_operator

    def _hold_here(self) -> None:
        """冻结在当前实测位置（不是上一帧目标：目标可能还在前面，停在实测处最快停下）。"""
        if self.follower_q and self.follower_torque_on:
            try:
                self.last_sent = self.hw.send_follower(dict(self.follower_q))
            except Exception as e:
                self._event("error", f"保持指令下发失败：{e}")
        if self.leader_torque_on and self.leader_q:
            with contextlib.suppress(Exception):
                self.hw.send_leader(dict(self.leader_q))
                self.leader_last_sent = dict(self.leader_q)

    def do_estop(self, reason: str) -> None:
        if not self.state.estop(reason):
            return
        self.ctx.estop_reason = reason
        with contextlib.suppress(Exception):
            self.mode.on_exit(self.ctx)
        self.ctx.estop_reason = None
        self.mode = HoldMode()
        if self.profile.safety.estop_action == "torque_off":
            try:
                self.hw.set_follower_torque(False)
                self.follower_torque_on = False
                self._event("error", f"急停（{reason}）：从臂已卸力")
            except Exception as e:
                self._event("error", f"急停卸力失败，改为保持：{e}")
                self._hold_here()
        else:
            self._hold_here()
            self._event("error", f"急停（{reason}）：已停止下发并原地保持")

    def do_reset_estop(self) -> None:
        self.state.reset_estop()
        if not self.follower_torque_on:
            self.hw.set_follower_torque(True)
            self.follower_torque_on = True
            self.follower_q = self.hw.read_follower()
        self.last_sent = dict(self.follower_q)
        self._event("info", "已解除急停，进入保持")

    def do_pause(self, reason: PauseReason) -> None:
        if self.state.pause(reason):
            with contextlib.suppress(Exception):
                self.mode.on_pause(self.ctx)
            self._apply_ctx_requests()
            self._hold_here()
            label = {
                PauseReason.USER: "已暂停",
                PauseReason.OPERATOR_LOST: "浏览器心跳断开，已自动暂停并保持",
                PauseReason.SERVER_LOST: "服务器心跳断开，已自动暂停并保持",
                PauseReason.OBS_FAILED: "从臂读数失败 / 过期，已自动暂停并保持",
                PauseReason.MODE_REQUEST: "模式请求暂停",
            }[reason]
            self._event("warn" if reason != PauseReason.USER else "info", label)

    def do_resume(self) -> None:
        target_mode = self.state.resume_to or self.state.mode
        cls = get_mode(target_mode)
        if cls.needs_leader and self.hw.leader is None:
            raise TransitionError("这个模式需要主臂，但档案里没有主臂")
        if self.read_fail:
            raise TransitionError("从臂读数还没恢复，不能继续")
        self.state.resume(operator_ok=self._operator_ok(), server_ok=self._server_ok())
        self.last_sent = dict(self.follower_q)
        if self.pending_mode_args is not None or type(self.mode) is not cls:
            self._activate(cls, self.pending_mode_args or {})
        else:
            with contextlib.suppress(Exception):
                self._refresh_ctx(self.clock(), 0.0)
                self.mode.on_resume(self.ctx)
            self._apply_ctx_requests()
        self.pending_mode_args = None
        self._event("info", f"继续：{cls.label or cls.name}")

    def do_set_mode(self, name: str, args: dict) -> None:
        cls = get_mode(name)
        if cls.needs_leader and self.hw.leader is None:
            raise TransitionError("这个模式需要主臂，但档案里没有主臂")
        if self.state.phase == Phase.ACTIVE and cls.requires_operator and not self._operator_ok():
            raise TransitionError("没有检测到控制台页面的心跳，不能进入会动的模式")
        if self.state.phase != Phase.ESTOP:
            cls.check(args, self.ctx)  # 参数不对时状态机不变
        self.state.set_mode(name)  # ESTOP 时这里会抛错
        if self.state.phase == Phase.PAUSED:
            self.pending_mode_args = args
            self._event("info", f"暂停中：继续后将进入「{cls.label or name}」")
            return
        self._activate(cls, args)
        self._event("info", f"模式：{cls.label or name}")

    def do_mode_cmd(self, args: dict):
        """M2：模式运行中的按钮 / 滑块。只在 ACTIVE 时接受，并核对是发给当前模式的。"""
        expect = args.get("mode")
        if self.state.phase == Phase.ESTOP:
            raise TransitionError("急停中，先解除急停")
        if self.state.phase == Phase.PAUSED:
            raise TransitionError("暂停中，先点继续")
        if expect and expect != self.state.mode:
            raise TransitionError(f"当前模式是「{self.mode.label or self.state.mode}」，不是 {expect}")
        if self.mode.requires_operator and not self._operator_ok():
            raise TransitionError("没有检测到控制台页面的心跳")
        self._refresh_ctx(self.clock(), 0.0)
        result = self.mode.command(str(args.get("name", "")), args.get("args") or {}, self.ctx)
        self._apply_ctx_requests()
        self._flush_ctx_events()
        return {"state": self.state.snapshot(), "result": result}

    def do_leader_torque(self, enabled: bool) -> None:
        """M2：手动切主臂力矩（例如"冻结"之后想用手拉主臂）。只在不驱动主臂的模式下允许。"""
        if self.hw.leader is None:
            raise TransitionError("档案没有主臂")
        if type(self.mode).manages_leader_torque:
            raise TransitionError(f"「{self.mode.label}」按阶段自动管主臂力矩，不能手动切")
        if (
            self.state.phase == Phase.ACTIVE
            and type(self.mode).leader_torque is not None
            and (type(self.mode).leader_torque != enabled)
        ):
            raise TransitionError(f"「{self.mode.label}」模式固定了主臂力矩，先切到“保持”")
        self.hw.set_leader_torque(enabled)
        self.leader_torque_on = enabled
        self.leader_last_sent = dict(self.leader_q) if (enabled and self.leader_q) else None
        self._event("info", "主臂已上力矩（保持当前位置）" if enabled else "主臂已卸力（可以用手拉）")

    def _apply_ctx_requests(self) -> None:
        """M4：执行模式提出的主臂力矩切换。"""
        req = self.ctx.leader_torque_request
        if req is None:
            return
        self.ctx.leader_torque_request = None
        if self.hw.leader is None or req == self.leader_torque_on:
            return
        try:
            self.hw.set_leader_torque(req)
            self.leader_torque_on = req
            # 上力矩那一刻的实测位置作为主臂守卫的参考点（hardware 先把目标写成当前位置再上力矩）
            self.leader_last_sent = dict(self.leader_q) if (req and self.leader_q) else None
            self.ctx.leader_torque_on = req
            self.ctx.leader_last_sent = self.leader_last_sent
        except Exception as e:
            self._event("error", f"主臂力矩切换失败：{e}")

    def _activate(self, cls: type[ControlMode], args: dict) -> None:
        with contextlib.suppress(Exception):
            self.mode.on_exit(self.ctx)
        self.ctx.leader_torque_request = None  # 旧模式留下的请求不带进新模式
        self.mode = cls(args)
        if cls.leader_torque is not None and self.hw.leader is not None:
            try:
                self.hw.set_leader_torque(cls.leader_torque)
                self.leader_torque_on = cls.leader_torque
            except Exception as e:
                self._event("error", f"主臂力矩切换失败：{e}")
            # 主臂守卫的参考点：上力矩那一刻的实测位置（hardware 也是先把目标写成当前位置再上力矩）
            self.leader_last_sent = dict(self.leader_q) if self.leader_q else None
        self._refresh_ctx(self.clock(), 0.0)
        self.mode.on_enter(self.ctx)
        self._apply_ctx_requests()
        self._flush_ctx_events()

    # ------------------------------------------------------------ 每帧
    def _refresh_ctx(self, now: float, dt: float) -> None:
        c = self.ctx
        c.follower_q = self.follower_q
        c.leader_q = self.leader_q
        c.last_sent = self.last_sent
        c.leader_last_sent = self.leader_last_sent
        c.leader_torque_on = self.leader_torque_on
        c.now = now
        c.dt = dt
        c.tick = self.tick_n

    def _flush_ctx_events(self) -> None:
        for level, msg in self.ctx.events:
            self._event(level, msg)
        self.ctx.events.clear()

    def _watchdogs(self, now: float) -> None:
        s = self.profile.safety
        if not self._server_ok():
            self.do_pause(PauseReason.SERVER_LOST)
            if not self.channel_open and now - self.last_server_hb > s.orphan_timeout_s:
                self._event("error", "服务器失联超时，断开硬件并退出")
                self.running = False
                self.exit_code = 4
            return
        if self.state.phase == Phase.ACTIVE and self.mode.requires_operator and not self._operator_ok():
            self.do_pause(PauseReason.OPERATOR_LOST)

    def _read(self) -> None:
        s = self.profile.safety
        t0 = time.perf_counter()
        try:
            q = self.hw.read_follower()
            self.last_read_ms = (time.perf_counter() - t0) * 1000.0
            if self.last_read_ms > s.obs_stale_ms:
                raise TimeoutError(f"读数耗时 {self.last_read_ms:.0f} ms，超过 {s.obs_stale_ms} ms")
            if not all(math.isfinite(v) for v in q.values()):
                raise ValueError("读数含 NaN")
            self.follower_q = q
            if self.read_fail:
                self._event("info", f"从臂读数恢复（之前连续失败 {self.read_fail} 帧）")
            self.read_fail = 0
        except Exception as e:
            self.last_read_ms = (time.perf_counter() - t0) * 1000.0
            self.read_fail += 1
            if self.read_fail == s.read_fail_pause:
                self._event("warn", f"从臂读数连续失败 {self.read_fail} 帧：{e}")
                self.do_pause(PauseReason.OBS_FAILED)
            if self.read_fail >= s.read_fail_fault:
                self.send({"type": "fault", "error": f"从臂读数连续失败 {self.read_fail} 帧：{e}"})
                self.running = False
                self.exit_code = 3

        if self.hw.leader is not None:
            try:
                self.leader_q = self.hw.read_leader()
                self.leader_fail = 0
            except Exception as e:
                self.leader_fail += 1
                self.leader_q = None
                if self.leader_fail == s.read_fail_pause:
                    self._event("warn", f"主臂读数连续失败：{e}")
                    if self.mode.needs_leader:
                        self.do_pause(PauseReason.OBS_FAILED)

    def _command(self) -> None:
        if self.state.phase != Phase.ACTIVE:
            return
        target = self.mode.step(self.ctx)
        self._apply_ctx_requests()
        if self.ctx.pause_request:
            reason = self.ctx.pause_request
            self.ctx.pause_request = None
            self._event("warn", f"模式请求暂停：{reason}")
            self.do_pause(PauseReason.MODE_REQUEST)
            return
        if target is not None:
            ref = self.last_sent or self.follower_q
            res = self.guard.filter(target, ref)
            self.last_guard = res.flags
            if res.action is None:
                self._event("error", f"守卫拒绝了这一帧：{res.rejected}")
                self.do_pause(PauseReason.MODE_REQUEST)
                return
            try:
                self.last_sent = self.hw.send_follower(res.action)
            except Exception as e:
                self._event("error", f"下发失败：{e}")
            else:
                self._note_driver()
        else:
            self.last_guard = {"limit": [], "step": [], "rejected": None}
        lt = self.mode.leader_target(self.ctx)
        if lt is not None and self.leader_torque_on:
            ref = self.leader_last_sent or self.leader_q
            if not ref:
                return
            res = self.leader_guard.filter(lt, ref)
            self.leader_guard_flags = res.flags
            if res.action is None:
                self._event("error", f"主臂守卫拒绝了这一帧：{res.rejected}")
                self.do_pause(PauseReason.MODE_REQUEST)
                return
            try:
                self.hw.send_leader(res.action)
                self.leader_last_sent = res.action
            except Exception as e:
                self._event("error", f"主臂下发失败：{e}")
        else:
            self.leader_guard_flags = {"limit": [], "step": [], "rejected": None}

    def _note_driver(self) -> None:
        """仿真里记下这一帧是人还是策略在开从臂（泛化热力图用；只有 mujoco 后端有仿真世界）。"""
        if getattr(self.hw, "world", None) is None:
            return
        try:
            info = self.mode.drive_info()
            if info is not None:
                self.hw.note_driver(info[0], self.ctx.dt, info[1])
        except Exception as e:  # pragma: no cover - 记录失败不影响控制
            logger.debug("记录驾驶者失败：%s", e)

    def _telemetry(self, now: float) -> None:
        hz = self.profile.telemetry_hz
        if now - self._last_telemetry < 1.0 / hz:
            return
        self._last_telemetry = now
        periods = sorted(self.periods)
        mean = sum(periods) / len(periods) if periods else 0.0
        p95 = periods[int(0.95 * (len(periods) - 1))] if periods else 0.0
        tracking = None
        if self.last_sent and self.follower_q:
            tracking = {
                m: round(self.last_sent[f"{m}.pos"] - self.follower_q.get(f"{m}.pos", 0.0), 2) for m in MOTORS
            }
        self.send(
            {
                "type": "telemetry",
                "v": PROTOCOL_VERSION,
                "t": time.time(),
                "tick": self.tick_n,
                "state": self.state.snapshot(),
                "follower": _strip(self.follower_q),
                "leader": _strip(self.leader_q),
                "target": _strip(self.last_sent),
                "tracking_error": tracking,
                "guard": self.last_guard,
                # M2：主臂目标、力矩、主臂守卫、两条臂末端位置（米，base_link 坐标）
                "leader_target": _strip(self.leader_last_sent) if self.leader_torque_on else None,
                "leader_guard": self.leader_guard_flags,
                "torque": {"follower": self.follower_torque_on, "leader": self.leader_torque_on},
                "ee": {"follower": ee_position(self.follower_q), "leader": ee_position(self.leader_q)},
                "loop": {
                    "fps_target": self.profile.fps,
                    "hz": round(1.0 / mean, 1) if mean > 0 else 0.0,
                    "period_p95_ms": round(p95 * 1000.0, 2),
                    "read_ms": round(self.last_read_ms, 2),
                    "overruns": self.overruns,
                    "read_fail": self.read_fail,
                },
                "watchdog": {
                    "operator_ok": self._operator_ok(),
                    "operator_required": self.profile.safety.require_operator,
                    "server_ok": self._server_ok(),
                    "server_hb_age_ms": round((self.clock() - self.last_server_hb) * 1000.0, 1),
                },
                "hw": self.hw.extra_status(),
                "extra": self.ctx.telemetry_extra,
            }
        )

    def step(self, inbox: queue.Queue) -> None:
        now = self.clock()
        while True:
            try:
                self.handle_message(inbox.get_nowait())
            except queue.Empty:
                break
        self._watchdogs(now)
        if not self.running:
            return
        self._read()
        if not self.running:
            return
        self._refresh_ctx(now, self.profile and 1.0 / self.profile.fps)
        self._command()
        if self.state.phase != Phase.ACTIVE:
            # 暂停 / 急停时模式不出动作，但可以更新自己的遥测（M3：加载进度、失败原因）
            bg = getattr(self.mode, "background", None)
            if bg is not None:
                try:
                    bg(self.ctx)
                except Exception as e:  # pragma: no cover - 防御
                    logger.warning("模式后台更新出错：%s", e)
        self._flush_ctx_events()
        self._telemetry(now)
        self.tick_n += 1

    def run(self, inbox: queue.Queue) -> None:
        period = 1.0 / self.profile.fps
        next_t = time.perf_counter()
        last = next_t
        while self.running:
            self.step(inbox)
            next_t += period
            now = time.perf_counter()
            self.periods.append(now - last if self.tick_n > 1 else period)
            last = now
            delay = next_t - now
            if delay > 0:
                precise_sleep(delay)
            else:
                self.overruns += 1
                if delay < -0.5:  # 卡了很久（比如系统休眠），重新对齐节拍，别补帧
                    next_t = time.perf_counter()


def sim_frame_result(hw: Hardware, args: dict) -> dict:
    """控制台的仿真画面：JPEG 用 base64 走 JSON 行（640x480 约 40–80 KB）。"""
    import base64

    jpg = hw.sim_frame(
        str(args.get("camera", "overview")),
        int(args.get("width", 640)),
        int(args.get("height", 480)),
        int(args.get("quality", 75)),
        hide_cube=bool(args.get("hide_cube", False)),
    )
    return {"jpeg_b64": base64.b64encode(jpg).decode("ascii")}


# 这些命令很慢（渲染）又不改控制状态：不进控制线程，免得拖慢 30 Hz 的控制循环
OFFLOOP_CMDS = {"sim_frame"}


class _Offloop:
    """一个后台线程依次处理 OFFLOOP_CMDS；排队超过 2 条直接回"忙"（页面会跳过这一帧）。"""

    def __init__(self, ch: Channel):
        self.ch = ch
        self.q: queue.Queue = queue.Queue(maxsize=2)
        self.hw: Hardware | None = None
        threading.Thread(target=self._run, daemon=True, name="control-offloop").start()

    def submit(self, msg: dict) -> None:
        try:
            self.q.put_nowait(msg)
        except queue.Full:
            self.ch.send(
                {"type": "ack", "id": msg.get("id"), "ok": False, "error": "仿真画面渲染忙，跳过这一帧"}
            )

    def _run(self) -> None:
        while True:
            msg = self.q.get()
            cid = msg.get("id")
            try:
                if self.hw is None:
                    raise HardwareError("还没有连接")
                result = sim_frame_result(self.hw, msg.get("args") or {})
                self.ch.send({"type": "ack", "id": cid, "ok": True, "error": None, "result": result})
            except (HardwareError, ValueError, KeyError) as e:
                self.ch.send({"type": "ack", "id": cid, "ok": False, "error": str(e).strip("'\"")})
            except Exception as e:  # pragma: no cover - 防御
                logger.exception("仿真画面出错")
                self.ch.send({"type": "ack", "id": cid, "ok": False, "error": f"{type(e).__name__}: {e}"})


def _reader(ch: Channel, inbox: queue.Queue, offloop: _Offloop | None = None) -> None:
    for msg in ch:
        if offloop is not None and msg.get("type") == "cmd" and msg.get("cmd") in OFFLOOP_CMDS:
            offloop.submit(msg)
            continue
        inbox.put(msg)
    inbox.put({"type": "channel_closed"})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SO101 平台控制进程（由服务器拉起，不要手动运行）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--token", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[control] %(levelname)s %(message)s")

    sock = socket.create_connection((a.host, a.port), timeout=10)
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    ch = Channel(sock)
    ch.send({"type": "hello", "token": a.token, "pid": os.getpid(), "v": PROTOCOL_VERSION})

    inbox: queue.Queue = queue.Queue()
    offloop = _Offloop(ch)
    threading.Thread(target=_reader, args=(ch, inbox, offloop), daemon=True, name="control-reader").start()

    try:
        init = inbox.get(timeout=15)
    except queue.Empty:
        return 2
    if init.get("type") != "init" or init.get("token") != a.token:
        ch.send({"type": "fatal", "error": "握手失败"})
        return 2

    try:
        profile = Profile.model_validate(init["profile"])
        ctl = Controller(profile, ch.send)
        ctl.connect()
        offloop.hw = ctl.hw
    except Exception as e:
        ch.send({"type": "fatal", "error": str(e)})
        logger.error("连接失败：%s", e)
        with contextlib.suppress(Exception):
            ctl.hw.disconnect()  # type: ignore[possibly-undefined]
        return 2

    def _term(_signo, _frame):
        ctl.running = False

    with contextlib.suppress(ValueError, AttributeError):
        signal.signal(signal.SIGTERM, _term)

    ch.send({"type": "ready", "pid": os.getpid()})
    try:
        ctl.run(inbox)
    except Exception as e:  # pragma: no cover - 防御：循环本身出错时也要尝试保持并断开
        logger.exception("控制循环异常")
        ch.send({"type": "fault", "error": f"控制循环异常：{type(e).__name__}: {e}"})
        with contextlib.suppress(Exception):
            ctl._hold_here()
        ctl.exit_code = 3
    finally:
        ctl.shutdown()
        ch.send({"type": "bye", "code": ctl.exit_code})
        ch.close()
    return ctl.exit_code


if __name__ == "__main__":
    sys.exit(main())
