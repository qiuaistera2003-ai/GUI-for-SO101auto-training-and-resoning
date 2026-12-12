"""显式状态机（纯逻辑，无 I/O，可单测）。

两层：
1. 会话生命周期（服务器进程里，manager.py 用）：
       IDLE ─start─► STARTING ─ready─► RUNNING ─stop─► STOPPING ─► IDLE
       任意 ─子进程崩溃/启动失败─► FAULT ─reset─► IDLE
2. 控制相位（控制进程里，process.py 用；只在 RUNNING 时有意义）：
       ACTIVE(mode) ⇄ PAUSED(resume_to=mode)
       ACTIVE/PAUSED ─estop─► ESTOP ─reset_estop─► ACTIVE("hold")
   ACTIVE 时由当前模式出目标；PAUSED / ESTOP 时一律"保持"，不出新目标。

界面看到的状态 = 生命周期（非 RUNNING 时）或控制相位（RUNNING 时），见 combined_state()。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum


class Lifecycle(StrEnum):
    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    FAULT = "fault"


class Phase(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    ESTOP = "estop"


# 暂停原因：界面按原因给不同提示；看门狗类原因恢复前要求心跳已经回来。
class PauseReason(StrEnum):
    USER = "user"  # 用户点了暂停
    OPERATOR_LOST = "operator_lost"  # 浏览器心跳断了
    SERVER_LOST = "server_lost"  # 服务器心跳断了（网页后端卡死或崩溃）
    OBS_FAILED = "obs_failed"  # 从臂读数连续失败 / 过期
    MODE_REQUEST = "mode_request"  # 模式自己要求暂停（M4 的 DAgger 会用）


WATCHDOG_REASONS = frozenset({PauseReason.OPERATOR_LOST, PauseReason.SERVER_LOST})


class TransitionError(RuntimeError):
    """非法状态转移。消息直接给界面看，所以写成人话。"""


@dataclass
class ControlState:
    phase: Phase = Phase.ACTIVE
    mode: str = "hold"
    resume_to: str | None = None
    pause_reason: PauseReason | None = None
    estop_reason: str | None = None
    changed_at: float = field(default_factory=time.monotonic)
    history: list[tuple[float, str]] = field(default_factory=list)

    # ---- 查询 ----
    @property
    def commanding(self) -> bool:
        """当前是否由模式出目标（只有 ACTIVE 才会）。"""
        return self.phase == Phase.ACTIVE

    def snapshot(self) -> dict:
        return {
            "phase": self.phase.value,
            "mode": self.mode,
            "resume_to": self.resume_to,
            "pause_reason": self.pause_reason.value if self.pause_reason else None,
            "estop_reason": self.estop_reason,
        }

    # ---- 转移 ----
    def _record(self, what: str) -> None:
        self.changed_at = time.monotonic()
        self.history.append((self.changed_at, what))
        if len(self.history) > 200:
            del self.history[:100]

    def set_mode(self, mode: str) -> None:
        if self.phase == Phase.ESTOP:
            raise TransitionError("急停中不能切换模式，请先解除急停")
        if self.phase == Phase.PAUSED:
            # 暂停时切模式：只改"恢复后去哪"，不立即动
            self.resume_to = mode
            self._record(f"paused:resume_to={mode}")
            return
        self.mode = mode
        self._record(f"mode={mode}")

    def pause(self, reason: PauseReason) -> bool:
        """返回是否真的发生了转移（重复暂停不算）。"""
        if self.phase == Phase.ESTOP:
            return False
        if self.phase == Phase.PAUSED:
            # 已暂停：看门狗原因优先级更高，覆盖"用户暂停"，让界面提示更准确
            if reason in WATCHDOG_REASONS and self.pause_reason not in WATCHDOG_REASONS:
                self.pause_reason = reason
                self._record(f"pause_reason={reason}")
            return False
        self.phase = Phase.PAUSED
        self.resume_to = self.mode
        self.pause_reason = reason
        self._record(f"paused:{reason}")
        return True

    def resume(self, *, operator_ok: bool, server_ok: bool) -> None:
        if self.phase == Phase.ESTOP:
            raise TransitionError("急停中不能继续，请先解除急停")
        if self.phase == Phase.ACTIVE:
            return
        if not server_ok:
            raise TransitionError("与服务器的心跳未恢复，不能继续")
        if not operator_ok:
            raise TransitionError("浏览器心跳未恢复（控制台页面没开或网络断了），不能继续")
        self.phase = Phase.ACTIVE
        self.mode = self.resume_to or "hold"
        self.resume_to = None
        self.pause_reason = None
        self._record(f"resumed:mode={self.mode}")

    def estop(self, reason: str = "user") -> bool:
        if self.phase == Phase.ESTOP:
            return False
        self.phase = Phase.ESTOP
        self.estop_reason = reason
        self.resume_to = None
        self.pause_reason = None
        self._record(f"estop:{reason}")
        return True

    def reset_estop(self) -> None:
        if self.phase != Phase.ESTOP:
            raise TransitionError("当前不在急停状态")
        # 解除急停后一律回到"保持"，绝不自动恢复之前的模式
        self.phase = Phase.ACTIVE
        self.mode = "hold"
        self.estop_reason = None
        self._record("estop_reset")


def combined_state(lifecycle: Lifecycle, control: dict | None) -> str:
    """给界面的一个词：idle / starting / stopping / fault / active / paused / estop。"""
    if lifecycle != Lifecycle.RUNNING or not control:
        return lifecycle.value
    return control.get("phase", "active")
