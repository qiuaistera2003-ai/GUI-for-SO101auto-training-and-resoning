"""会话管理器（服务器进程里，全局一个）：全局只有一个"硬件所有者"。

职责：
- 拉起 / 停止控制进程（每个会话一个子进程），转发按钮命令并等回执；
- 心跳：每 100 ms 给控制进程发一次 {operator_ok}，operator_ok 来自浏览器的 pong（见 api.py）；
- 收遥测、事件，存最新一帧和事件环形缓冲，供 WebSocket 推给浏览器；
- 急停：最快路径发给控制进程；控制进程 0.5 s 内没回执就直接杀掉它
  （杀进程后舵机保持最后一个目标位置，效果等于"保持"）；同时停掉 LeLab 原有功能（遥操作、录制、回放、推理）。
- 和 LeLab 原有功能互斥：原功能在跑时不能开会话；会话在跑时原功能也开不了（见 utils/devices.py）。
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .profiles import Profile, load_profile
from .protocol import Channel
from .state import Lifecycle, combined_state

logger = logging.getLogger(__name__)

HEARTBEAT_PERIOD_S = 0.1


class SessionError(RuntimeError):
    def __init__(self, message: str, status_code: int = 409):
        super().__init__(message)
        self.status_code = status_code


def legacy_owner() -> str | None:
    """LeLab 原有功能里谁在占用从臂（没有返回 None）。延迟导入，避免循环依赖。"""
    try:
        from .. import record as _record, replay as _replay, rollout as _rollout, teleoperate as _teleop
    except Exception:  # pragma: no cover
        return None
    if _teleop.teleoperation_active:
        return "teleoperation"
    if _record.recording_active:
        return "recording"
    if _replay.replay_active:
        return "replay"
    if _rollout.inference_active:
        return "inference"
    return None


def stop_legacy_features() -> list[str]:
    """急停时停掉 LeLab 原有的所有会动臂的功能。返回停了哪些。"""
    stopped: list[str] = []
    try:
        from .. import record as _record, replay as _replay, rollout as _rollout, teleoperate as _teleop
    except Exception:  # pragma: no cover
        return stopped
    for name, active, stop in (
        ("teleoperation", lambda: _teleop.teleoperation_active, _teleop.handle_stop_teleoperation),
        ("replay", lambda: _replay.replay_active, _replay.handle_stop_replay),
        ("inference", lambda: _rollout.inference_active, _rollout.handle_stop_inference),
        ("recording", lambda: _record.recording_active, _record.handle_stop_recording),
    ):
        try:
            if active():
                stop()
                stopped.append(name)
        except Exception as e:  # pragma: no cover
            logger.error("急停时停止 %s 出错：%s", name, e)
    return stopped


class SessionManager:
    def __init__(self, *, python: str | None = None):
        self.python = python or sys.executable
        self._lock = threading.RLock()
        self.lifecycle = Lifecycle.IDLE
        self.profile: Profile | None = None
        self.proc: subprocess.Popen | None = None
        self.channel: Channel | None = None
        self.fault: str | None = None
        self.started_at: float | None = None

        self._ids = itertools.count(1)
        self._pending: dict[int, dict] = {}
        self._pending_cv = threading.Condition()

        # 遥测与事件
        self.telemetry: dict | None = None
        self.telemetry_seq = 0
        # 控制进程最新的状态快照：遥测和命令回执都会更新（通道有序，后到的一定更新）
        self.control_state: dict | None = None
        self.events: deque[dict] = deque(maxlen=500)
        self._event_seq = itertools.count(1)
        self.status_seq = 0

        # 浏览器心跳：client_id -> 最近一次 pong 的 monotonic 时间
        self._operators: dict[str, float] = {}
        self._operator_rtt_ms: float | None = None
        self._was_operator_ok = False

        self._hb_thread: threading.Thread | None = None
        self._stop_hb = threading.Event()
        self._stderr_tail: deque[str] = deque(maxlen=60)

        # 给 LeLab 原来的三维视图（/ws/joint-data）推从臂关节角：server.py 注入
        self.legacy_joint_sink: Callable[[dict], None] | None = None

    # ================================================================ 状态
    def _set_lifecycle(self, lc: Lifecycle) -> None:
        self.lifecycle = lc
        self.status_seq += 1

    def add_event(self, level: str, msg: str, source: str = "server") -> dict:
        ev = {"seq": next(self._event_seq), "t": time.time(), "level": level, "msg": msg, "source": source}
        self.events.append(ev)
        log = {"error": logger.error, "warn": logger.warning}.get(level, logger.info)
        log("[platform] %s", msg)
        return ev

    def owns_hardware(self) -> bool:
        return self.lifecycle in (Lifecycle.STARTING, Lifecycle.RUNNING, Lifecycle.STOPPING)

    def operator_ok(self) -> bool:
        if not self.profile:
            return False
        timeout = self.profile.safety.operator_timeout_ms / 1000.0
        now = time.monotonic()
        return any(now - t < timeout for t in self._operators.values())

    def note_operator(self, client_id: str, rtt_ms: float | None = None) -> None:
        self._operators[client_id] = time.monotonic()
        if rtt_ms is not None:
            self._operator_rtt_ms = rtt_ms

    def drop_operator(self, client_id: str) -> None:
        self._operators.pop(client_id, None)

    def status(self) -> dict:
        control = self.control_state if self.lifecycle == Lifecycle.RUNNING else None
        return {
            "lifecycle": self.lifecycle.value,
            "state": combined_state(self.lifecycle, control),
            "control": control,
            "profile": self.profile.model_dump(mode="json") if self.profile else None,
            "fault": self.fault,
            "pid": self.proc.pid if self.proc else None,
            "started_at": self.started_at,
            "legacy_owner": legacy_owner(),
            "operator": {
                "ok": self.operator_ok(),
                "clients": len(self._operators),
                "rtt_ms": self._operator_rtt_ms,
            },
            "status_seq": self.status_seq,
        }

    # ================================================================ 启动 / 停止
    def start(self, profile_name: str, *, timeout_s: float = 30.0) -> dict:
        with self._lock:
            if self.lifecycle != Lifecycle.IDLE:
                raise SessionError(f"已有会话（{self.lifecycle.value}），先断开或复位")
            owner = legacy_owner()
            if owner:
                raise SessionError(f"LeLab 原有功能「{owner}」正在占用机械臂，先停掉它")
            try:
                profile = load_profile(profile_name)
            except FileNotFoundError as e:
                raise SessionError(str(e), 404) from e
            self.profile = profile
            self.fault = None
            self.telemetry = None
            self.control_state = None
            self._stderr_tail.clear()
            self._set_lifecycle(Lifecycle.STARTING)
            self.add_event("info", f"开始连接：档案「{profile.name}」（{profile.backend}）")

        try:
            self._spawn(profile, timeout_s)
        except Exception as e:
            with self._lock:
                self._kill_proc()
                self.fault = str(e)
                self._set_lifecycle(Lifecycle.FAULT)
                self.add_event("error", f"连接失败：{e}")
            raise SessionError(f"连接失败：{e}", 500) from e

        with self._lock:
            self.started_at = time.time()
            self._set_lifecycle(Lifecycle.RUNNING)
            self.add_event("info", "已连接，从臂处于保持状态")
        return self.status()

    def _spawn(self, profile: Profile, timeout_s: float) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv.settimeout(timeout_s)
        port = srv.getsockname()[1]
        token = secrets.token_hex(16)

        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        # Windows 上子进程默认按 GBK/cp1252 写 stderr，中文日志会乱码；统一 UTF-8
        env["PYTHONIOENCODING"] = "utf-8"
        # 子进程要能 import 到当前这份 lelab（可编辑安装或源码目录都行）
        root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        cmd = [self.python, "-m", "lelab.control.process", "--port", str(port), "--token", token]
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            env=env,
            creationflags=creationflags,
        )
        threading.Thread(target=self._pump_stderr, args=(self.proc,), daemon=True).start()

        try:
            conn, _ = srv.accept()
        except TimeoutError as e:
            raise RuntimeError(f"控制进程 {timeout_s:.0f} 秒内没有连回来。{self._tail()}") from e
        finally:
            srv.close()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(None)
        ch = Channel(conn)
        it = iter(ch)

        hello = next(it, None)
        if not hello or hello.get("type") != "hello" or hello.get("token") != token:
            ch.close()
            raise RuntimeError("控制进程握手失败")
        ch.send({"type": "init", "token": token, "profile": profile.model_dump(mode="json")})

        # 等 ready / fatal（连接硬件在子进程里做，可能要几秒）
        deadline = time.monotonic() + timeout_s
        conn.settimeout(max(1.0, timeout_s))
        while True:
            if time.monotonic() > deadline:
                ch.close()
                raise RuntimeError("连接硬件超时")
            msg = next(it, None)
            if msg is None:
                ch.close()
                raise RuntimeError(f"控制进程退出了。{self._tail()}")
            t = msg.get("type")
            if t == "ready":
                break
            if t == "fatal":
                ch.close()
                raise RuntimeError(msg.get("error", "未知错误"))
            if t == "event":
                self.add_event(msg.get("level", "info"), msg.get("msg", ""), "control")
        conn.settimeout(None)

        self.channel = ch
        self._stop_hb.clear()
        threading.Thread(target=self._reader, args=(ch, it), daemon=True, name="platform-reader").start()
        self._hb_thread = threading.Thread(
            target=self._heartbeat_loop, daemon=True, name="platform-heartbeat"
        )
        self._hb_thread.start()

    def _pump_stderr(self, proc: subprocess.Popen) -> None:
        if proc.stderr is None:
            return
        for raw in proc.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self._stderr_tail.append(line)
                logger.info("[control-proc] %s", line)

    def _tail(self, n: int = 8) -> str:
        lines = list(self._stderr_tail)[-n:]
        return ("最后的输出：\n" + "\n".join(lines)) if lines else ""

    def stop(self, timeout_s: float = 8.0) -> dict:
        with self._lock:
            if self.lifecycle in (Lifecycle.IDLE,):
                return self.status()
            if self.lifecycle == Lifecycle.FAULT:
                return self.reset_fault()
            self._set_lifecycle(Lifecycle.STOPPING)
            self.add_event("info", "正在断开")
        with contextlib.suppress(Exception):
            self._send_cmd("shutdown", {}, timeout_s=2.0)
        proc = self.proc
        if proc is not None:
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self.add_event("warn", "控制进程没有按时退出，强制结束")
        with self._lock:
            self._teardown()
            self._set_lifecycle(Lifecycle.IDLE)
            self.add_event("info", "已断开")
        return self.status()

    def reset_fault(self) -> dict:
        with self._lock:
            if self.lifecycle != Lifecycle.FAULT:
                raise SessionError("当前没有故障")
            self._teardown()
            self.fault = None
            self._set_lifecycle(Lifecycle.IDLE)
            self.add_event("info", "故障已复位")
        return self.status()

    def _teardown(self) -> None:
        self._stop_hb.set()
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        self._kill_proc()
        self.telemetry = None
        with self._pending_cv:
            for slot in self._pending.values():
                slot.setdefault("ack", {"ok": False, "error": "会话已结束"})
            self._pending_cv.notify_all()

    def _kill_proc(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        if proc.poll() is None:
            with contextlib.suppress(Exception):
                proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    proc.kill()

    def shutdown(self) -> None:
        """服务器退出时调用。"""
        if self.lifecycle not in (Lifecycle.IDLE,):
            with contextlib.suppress(Exception):
                self.stop(timeout_s=5.0)

    # ================================================================ 后台线程
    def _reader(self, ch: Channel, it) -> None:
        for msg in it:
            t = msg.get("type")
            if t == "telemetry":
                self.telemetry = msg
                self.telemetry_seq += 1
                self._set_control_state(msg.get("state"))
                if self.legacy_joint_sink is not None and msg.get("follower"):
                    self._forward_legacy(msg)
            elif t == "ack":
                res = msg.get("result")
                if isinstance(res, dict) and "phase" in res:
                    self._set_control_state(res)
                with self._pending_cv:
                    slot = self._pending.get(msg.get("id"))
                    if slot is not None:
                        slot["ack"] = msg
                        self._pending_cv.notify_all()
            elif t == "event":
                self.add_event(msg.get("level", "info"), msg.get("msg", ""), "control")
            elif t == "fault":
                self.fault = msg.get("error")
                self.add_event("error", f"控制进程报告故障：{self.fault}", "control")
        # 通道断了
        self._on_channel_closed(ch)

    def _set_control_state(self, st: dict | None) -> None:
        if st and st != self.control_state:
            self.control_state = st
            self.status_seq += 1

    def _forward_legacy(self, msg: dict) -> None:
        import math

        joints = {}
        for k, v in msg["follower"].items():
            # LeLab 三维视图：关节角度 → 弧度；夹爪 0–100 直接当弧度用（LeLab 原样处理）
            joints[k] = v * math.pi / 180.0
        with contextlib.suppress(Exception):
            self.legacy_joint_sink({"type": "joint_update", "joints": joints, "timestamp": msg.get("t")})

    def _on_channel_closed(self, ch: Channel) -> None:
        with self._lock:
            if self.channel is not ch:
                return  # 已经是正常断开流程在处理
            if self.lifecycle == Lifecycle.STOPPING:
                return
            code = None
            if self.proc is not None:
                with contextlib.suppress(Exception):
                    code = self.proc.wait(timeout=2)
            self.fault = self.fault or f"控制进程意外退出（退出码 {code}）。{self._tail()}"
            self._stop_hb.set()
            self.channel = None
            self._kill_proc()
            self._set_lifecycle(Lifecycle.FAULT)
            self.add_event("error", self.fault)

    def _heartbeat_loop(self) -> None:
        while not self._stop_hb.wait(HEARTBEAT_PERIOD_S):
            ch = self.channel
            if ch is None:
                return
            ok = self._send_heartbeat(ch)
            if ok != self._was_operator_ok:
                self._was_operator_ok = ok
                self.status_seq += 1
                if not ok and self.lifecycle == Lifecycle.RUNNING:
                    self.add_event("warn", "控制台页面心跳断开")
            # 顺便检查进程是否还活着（通道没断但进程僵死的情况）
            proc = self.proc
            if proc is not None and proc.poll() is not None and self.lifecycle == Lifecycle.RUNNING:
                self._on_channel_closed(ch)
                return

    def _send_heartbeat(self, ch: Channel) -> bool:
        ok = self.operator_ok()
        ch.send({"type": "heartbeat", "operator_ok": ok, "t": time.time()})
        return ok

    # ================================================================ 命令
    def _send_cmd(self, cmd: str, args: dict, timeout_s: float = 2.0) -> dict:
        ch = self.channel
        if ch is None or self.lifecycle != Lifecycle.RUNNING and cmd != "shutdown":
            raise SessionError("没有正在运行的会话")
        if ch is None:
            raise SessionError("没有正在运行的会话")
        cid = next(self._ids)
        slot: dict[str, Any] = {}
        with self._pending_cv:
            self._pending[cid] = slot
        try:
            # 命令前先补一次心跳：刚打开页面就点按钮时，控制进程也已经知道"有人在"
            self._send_heartbeat(ch)
            if not ch.send({"type": "cmd", "id": cid, "cmd": cmd, "args": args}):
                raise SessionError("控制进程通道已断开", 500)
            deadline = time.monotonic() + timeout_s
            with self._pending_cv:
                while "ack" not in slot:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise SessionError(f"控制进程 {timeout_s:.1f} 秒内没有回应「{cmd}」", 504)
                    self._pending_cv.wait(left)
            ack = slot["ack"]
            if not ack.get("ok"):
                raise SessionError(ack.get("error") or "命令失败")
            return ack.get("result") or {}
        finally:
            with self._pending_cv:
                self._pending.pop(cid, None)

    def command(self, cmd: str, args: dict | None = None) -> dict:
        self._send_cmd(cmd, args or {})
        return self.status()

    def request(self, cmd: str, args: dict | None = None, timeout_s: float = 2.0) -> dict:
        """和 command 一样，但返回控制进程的结果（例如仿真画面），不是会话状态。"""
        return self._send_cmd(cmd, args or {}, timeout_s=timeout_s)

    def estop(self, reason: str = "user") -> dict:
        """永远不抛错：能停的都停。"""
        t0 = time.monotonic()
        result: dict[str, Any] = {"control": None, "legacy_stopped": []}
        if self.lifecycle == Lifecycle.RUNNING and self.channel is not None:
            try:
                self._send_cmd("estop", {"reason": reason}, timeout_s=0.5)
                result["control"] = "estop"
            except Exception as e:
                # 控制进程不响应：直接杀掉。舵机保持最后一个目标，效果等于"保持"
                self.add_event("error", f"控制进程急停无回应（{e}），强制结束控制进程")
                with self._lock:
                    self.fault = "急停时控制进程无回应，已强制结束"
                    self._stop_hb.set()
                    ch = self.channel
                    self.channel = None
                    if ch:
                        ch.close()
                    self._kill_proc()
                    self._set_lifecycle(Lifecycle.FAULT)
                result["control"] = "killed"
        # LeLab 原有功能：放到后台线程停，免得录制收尾拖慢急停接口
        if legacy_owner():
            self.add_event("error", "急停：停止 LeLab 原有功能")
            threading.Thread(target=stop_legacy_features, daemon=True, name="estop-legacy").start()
            result["legacy_stopped"] = [legacy_owner()]
        result["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        result["status"] = self.status()
        return result


session_manager = SessionManager()
