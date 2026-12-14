"""M3 推理模式：在 M1 的模式注册表里登记 "policy"。

和 M1 状态机的关系（M1 已经保证的事这里不重复做）：
- 只有 ACTIVE 时控制循环才调用 step()；暂停 / 急停时根本不会出动作；
- step() 给出的目标一律先过 SafetyGuard（关节限位 + 每帧限速）再下发；
- 浏览器心跳断开 → M1 看门狗暂停 → on_pause()：撤销异步推理的动作，模型留在内存里；
- 继续 → on_resume()：默认清掉旧动作块（旧块是按暂停前的画面算的），从新画面重新推理；
- 急停 / 切到别的模式 → on_exit()：后台停引擎、关相机，控制循环不等。
推理引擎出故障（超时、断连、动作耗尽）→ 请求暂停并保持，"继续"时自动重新加载。
"""

from __future__ import annotations

import collections
import threading
from typing import ClassVar

from ..control.commands import register_command_builder
from ..control.modes import ControlContext, ControlMode, register_mode


@register_mode
class PolicyMode(ControlMode):
    name = "policy"
    label = "策略推理"
    description = "从臂由策略驱动：本机（同步 / RTC）或远程推理服务器；动作先过安全守卫再下发"
    needs_leader = False
    requires_operator = True
    leader_torque = None
    module: ClassVar[str] = "M3"

    def __init__(self, args: dict | None = None):
        super().__init__(args)
        self.session = None
        self._events: collections.deque[tuple[str, str]] = collections.deque(maxlen=100)
        self._failed_reported = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------ 内部
    def _emit(self, level: str, msg: str) -> None:
        # 加载线程也会调用：先放进队列，控制线程每帧取出
        self._events.append((level, msg))

    def _settings(self, ctx: ControlContext):
        from .settings import InferenceSettings, load_settings

        raw = self.args.get("settings")
        if raw:
            return InferenceSettings.model_validate(raw)
        p = ctx.profile
        return load_settings(p.name, p.backend, p.extensions)

    def _new_session(self, ctx: ControlContext) -> None:
        from .session import InferenceSession

        settings = self._settings(ctx)
        self.session = InferenceSession(
            settings, fps=ctx.profile.fps, backend=ctx.profile.backend, emit=self._emit
        )
        self._failed_reported = False
        self.session.start()

    def _flush(self, ctx: ControlContext) -> None:
        while self._events:
            level, msg = self._events.popleft()
            ctx.emit(level, msg)
        if self.session is not None:
            ctx.telemetry_extra["inference"] = self.session.telemetry()

    # ------------------------------------------------------------ 模式接口
    def on_enter(self, ctx: ControlContext) -> None:
        self._new_session(ctx)
        ctx.emit("info", "进入策略推理：后台加载中，期间从臂保持不动")
        self._flush(ctx)

    def step(self, ctx: ControlContext) -> dict[str, float] | None:
        sess = self.session
        if sess is None:
            return None
        try:
            target = sess.tick(ctx.follower_q)
        except Exception as e:
            # 相机读不到画面（线松了、仿真渲染跟不上）：暂停并保持，别让整个控制循环报故障
            ctx.pause_request = f"读取观测失败：{e}"
            self._flush(ctx)
            return None
        if sess.phase == "failed" and not self._failed_reported:
            self._failed_reported = True
            ctx.pause_request = f"推理失败：{sess.error}"
        self._flush(ctx)
        return target

    def drive_info(self) -> tuple[str, str | None] | None:
        return ("policy", self.model_label())

    def model_label(self) -> str | None:
        sess = self.session
        settings = getattr(sess, "settings", None)
        ckpt = str(getattr(settings, "checkpoint", "") or "")
        if not ckpt:
            return "演示模型" if sess is not None else None
        parts = [p for p in ckpt.replace("\\", "/").split("/") if p]
        if "pretrained_model" in parts:
            i = parts.index("pretrained_model")
            return "/".join(parts[max(0, i - 3) : i])
        return parts[-1] if parts else None

    def background(self, ctx: ControlContext) -> None:
        """暂停时控制循环也会调用（见 process.py）：让加载进度、失败信息照常出现在遥测里。"""
        self._flush(ctx)

    def on_pause(self, ctx: ControlContext) -> None:
        if self.session is not None:
            self.session.pause()

    def on_resume(self, ctx: ControlContext) -> None:
        sess = self.session
        if sess is None or sess.phase in ("failed", "closed"):
            if sess is not None:
                sess.close()
            ctx.emit("info", "推理之前失败了，重新加载")
            self._new_session(ctx)
            return
        sess.resume()

    def on_exit(self, ctx: ControlContext) -> None:
        if self.session is not None:
            self.session.close()
        ctx.telemetry_extra.pop("inference", None)

    def command(self, name: str, args: dict, ctx: ControlContext) -> dict:
        """运行中改任务、重新开始一段（不重新加载模型）。"""
        sess = self.session
        if sess is None:
            raise ValueError("推理还没开始")
        if name == "set_task":
            task = str(args.get("task", ""))
            changed = sess.set_task(task)
            ctx.emit("info", f"任务改为：{task}" if changed else "任务没有变化")
            return {"changed": changed}
        if name == "reset":
            sess.pause()
            sess.resume()
            ctx.emit("info", "清空动作块，从当前画面重新推理")
            return {}
        raise ValueError(f"推理模式不认识命令 {name!r}")


@register_command_builder("policy")
def _policy_command(profile) -> dict:
    from .commands import rollout_argv
    from .settings import load_settings

    s = load_settings(profile.name, profile.backend, profile.extensions)
    f = profile.follower
    import os

    fid = os.path.splitext(f.calibration)[0] if f.calibration else ""
    notes = [
        "平台在下发前多一层安全守卫（关节限位 + 每帧限速）和浏览器心跳看门狗，命令行里没有。",
        "推理中心页面「等价命令」里还有服务器端 server.yaml 和 SSH 隧道命令。",
    ]
    return {"argv": rollout_argv(s, fps=profile.fps, follower_port=f.port, follower_id=fid), "notes": notes}
