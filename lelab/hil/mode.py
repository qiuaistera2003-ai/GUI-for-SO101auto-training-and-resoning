"""M4 接管续训：在 M1 的模式注册表里登记 "hil"（DAgger 人在回路采集）。

和 LeRobot `lerobot-rollout --strategy.type=dagger` 的对应关系：
- 三个阶段、四条转移和 LeRobot 的 DAggerPhase / _DAGGER_TRANSITIONS 完全一样（测试逐条核对）：
      自主 AUTONOMOUS ─暂停/继续─► 暂停 PAUSED ─开始/结束纠正─► 纠正 CORRECTING ─开始/结束纠正─► 暂停
      暂停 ─暂停/继续─► 自主
  LeRobot 用键盘（空格 / Tab）或脚踏触发；这里是网页按钮（页面上空格 / Tab 也能按），就是方案里说的"api 输入源"。
- 每次转移做的事和 LeRobot 的 _apply_transition 一致：
      自主 → 暂停：推理引擎暂停，从臂保持；主臂上力矩，平滑开到从臂位置（对齐）
      暂停 → 纠正：主臂卸力，人拉主臂，从臂跟随；这段的帧 intervention=True
      纠正 → 暂停：主臂重新上力矩保持；只录纠正时，这段纠正存成一条 episode
      暂停 → 自主：主臂卸力，推理引擎清空旧动作块、从当前画面重新推理
- 两处有意的不同（都更保守）：
  1. 主臂对齐到从臂的**实测**位置（LeRobot 对齐到最后一帧指令；从臂有负载时两者差几度，见 1 号文件第 3 节）；
  2. 主臂没对齐（误差 > align_tolerance_deg）时不许开始纠正，界面上直接显示还差几度。
- 推理本身完全复用 M3 的「策略推理」模式（同一个 InferenceSession：本机 sync / RTC、远程、云端都能用）；
  所有动作照常先过 M1 的安全守卫再下发；浏览器心跳断、急停、读数失败都走 M1 的状态机。

M1 平台暂停（看门狗 / 用户点顶栏暂停）和 DAgger 的"暂停"是两回事：
- 平台暂停时控制循环根本不调用模式，两条臂原地保持；正在进行的纠正段作废（不存，避免录进"从臂冻住、人还在拉"的帧）；
- 平台继续后一律回到 DAgger 的"暂停"并重新对齐主臂，绝不自动回到自主或纠正。
"""

from __future__ import annotations

import collections
import contextlib
import threading
import time
from typing import Any, ClassVar

from ..control.commands import register_command_builder
from ..control.modes import ControlContext, ControlMode, register_mode

AUTONOMOUS = "autonomous"
PAUSED = "paused"
CORRECTING = "correcting"

# 和 lerobot.rollout.strategies.dagger._DAGGER_TRANSITIONS 一致（tests/test_hil_m4.py 逐条比对）。
# 不直接 import：那个模块会连带加载 torch（十几秒），而模式对象是在控制线程里建的。
TRANSITIONS: dict[tuple[str, str], str] = {
    (AUTONOMOUS, "pause_resume"): PAUSED,
    (PAUSED, "pause_resume"): AUTONOMOUS,
    (PAUSED, "correction"): CORRECTING,
    (CORRECTING, "correction"): PAUSED,
}

PHASE_LABEL = {AUTONOMOUS: "自主", PAUSED: "暂停", CORRECTING: "纠正"}
TRACE_HZ = 5.0
TRACE_MAX = 3000
SEGMENTS_IN_TELEMETRY = 60
SAVE_RECORD_EVERY_S = 20.0


def _q6(q: dict[str, float] | None) -> list[float] | None:
    if not q:
        return None
    from .recorder import STATE_NAMES

    return [round(float(q.get(k, 0.0)), 1) for k in STATE_NAMES]


@register_mode
class HilMode(ControlMode):
    name = "hil"
    label = "接管续训（DAgger）"
    description = "策略自主运行，随时暂停、主臂对齐后人工接管纠正；纠正段录成带 intervention 标记的数据集"
    needs_leader = True
    requires_operator = True
    leader_torque = None
    manages_leader_torque = True
    module: ClassVar[str] = "M4"

    def __init__(self, args: dict | None = None):
        super().__init__(args)
        from ..inference.mode import PolicyMode
        from .store import HilSettings

        self.hil = HilSettings.model_validate(self.args.get("hil") or {})
        self.policy = PolicyMode({"settings": self.args.get("settings")} if self.args.get("settings") else {})
        self.phase = AUTONOMOUS
        self.finished = False
        self.finish_reason: str | None = None
        self.recorder = None
        self._hold: dict[str, float] | None = None
        self._leader_tracker = None
        self._follow_tracker = None
        self._align_err: tuple[float, str] | None = None
        self._lock = threading.Lock()
        self._saved_q: collections.deque[dict] = collections.deque()
        self._events: collections.deque[tuple[str, str]] = collections.deque(maxlen=100)

        # 时间线与统计
        self.session_id: str = str(self.args.get("session_id") or f"hil-{int(time.time())}")
        self.started_at = time.time()
        self.segments: list[dict] = []
        self._seq = 0
        self._cur: dict | None = None
        self._trace_t = 0.0
        self.auto_active_s = 0.0
        self.correction_s = 0.0
        self.interventions = 0
        self.discarded = 0
        self.saves_requested = 0
        self.episode_started_at: float | None = None
        self._correction_started: float | None = None
        self._last_record_save = 0.0
        self.task = ""

    # ================================================================ 小工具
    def _emit(self, ctx: ControlContext, level: str, msg: str) -> None:
        ctx.emit(level, msg)

    def _open_segment(self, kind: str, note: str | None = None) -> None:
        now = time.time()
        if self._cur is not None:
            self._close_segment(now)
        self._seq += 1
        self._cur = {
            "seq": self._seq,
            "kind": kind,
            "t0": now,
            "t1": None,
            "dur": 0.0,
            "episode": None,
            "saved": None,
            "note": note,
            "trace": {"t": [], "follower": [], "leader": []},
        }
        self.segments.append(self._cur)

    def _close_segment(self, now: float | None = None) -> None:
        cur = self._cur
        if cur is None:
            return
        cur["t1"] = now or time.time()
        cur["dur"] = round(cur["t1"] - cur["t0"], 2)
        self._cur = None

    def _trace(self, ctx: ControlContext) -> None:
        cur = self._cur
        if cur is None:
            return
        now = time.time()
        if now - self._trace_t < 1.0 / TRACE_HZ:
            return
        self._trace_t = now
        tr = cur["trace"]
        if len(tr["t"]) >= TRACE_MAX:
            return
        tr["t"].append(round(now - cur["t0"], 2))
        tr["follower"].append(_q6(ctx.follower_q))
        tr["leader"].append(_q6(ctx.leader_q))

    def _err_to(self, q: dict[str, float] | None, ref: dict[str, float] | None) -> tuple[float, str]:
        if not q or not ref:
            return (float("inf"), "?")
        return max((abs(q[k] - ref.get(k, q[k])), k.removesuffix(".pos")) for k in q)

    # ================================================================ 录制
    def _start_recorder(self, ctx: ControlContext) -> None:
        from pathlib import Path

        from .recorder import EpisodeRecorder

        s = self.policy._settings(ctx)
        self.task = s.task or ""
        repo_id = self.args.get("dataset_repo_id")
        root = self.args.get("dataset_root")
        if not repo_id or not root:
            raise ValueError("缺少数据集名（请从「接管续训」页面开始会话）")
        shapes = {c.name: (int(c.height), int(c.width)) for c in s.cameras}
        self.recorder = EpisodeRecorder(
            repo_id,
            Path(root),
            fps=int(ctx.profile.fps),
            camera_shapes=shapes,
            emit=lambda lv, m: self._events.append((lv, m)),
            on_saved=self._saved_q.append,
        )
        self.recorder.start()

    def _record(
        self, ctx: ControlContext, action: dict[str, float], obs: dict | None, *, intervention: bool
    ) -> None:
        rec = self.recorder
        if rec is None or obs is None or self.finished:
            return
        images = {k: v for k, v in obs.items() if not k.endswith(".pos")}
        rec.add(ctx.follower_q, action, images, intervention=intervention, task=self.task)

    def _save_episode(self, reason: str) -> bool:
        rec = self.recorder
        if rec is None:
            return False
        seg = self._cur["seq"] if self._cur else None
        if rec.save({"reason": reason, "segment": seg}):
            self.saves_requested += 1
            self.episode_started_at = time.time()
            return True
        return False

    def _drain_saved(self) -> None:
        while self._saved_q:
            info = self._saved_q.popleft()
            seg_no = info.get("segment")
            for s in reversed(self.segments):
                if s["seq"] == seg_no:
                    s["episode"] = info.get("episode_index")
                    s["saved"] = True
                    break
            self._events.append(
                (
                    "info",
                    f"已保存第 {info.get('episode_index', 0) + 1} 条（{info.get('frames')} 帧，写盘 {info.get('save_s')} s）",
                )
            )

    # ================================================================ 模式接口
    def on_enter(self, ctx: ControlContext) -> None:
        self._start_recorder(ctx)
        self.policy.on_enter(ctx)
        self.phase = AUTONOMOUS
        self.episode_started_at = time.time()
        self._open_segment(AUTONOMOUS)
        ctx.leader_torque_request = False  # 自主阶段主臂卸力（和 LeRobot 一样：主臂空闲不动）
        ctx.emit(
            "info",
            f"接管续训开始：数据集 {self.recorder.repo_id}；"
            + (
                "只录人工纠正段"
                if self.hil.record_mode == "corrections"
                else "全程录制（intervention 列区分）"
            )
            + f"，目标 {self.hil.num_episodes} 条",
        )
        self._publish(ctx)

    def drive_info(self) -> tuple[str, str | None] | None:
        """自主段算策略在开，纠正段算人在开（泛化热力图里"有人接管"的测试回合）。"""
        if self.finished:
            return None
        if self.phase == AUTONOMOUS:
            return ("policy", self.policy.model_label())
        if self.phase == CORRECTING:
            return ("human", None)
        return None

    def step(self, ctx: ControlContext) -> dict[str, float] | None:
        self._drain_saved()
        self._trace(ctx)
        if self.finished:
            self.policy.background(ctx)
            self._publish(ctx)
            return dict(self._hold) if self._hold else None
        sess = self.policy.session
        target: dict[str, float] | None
        if self.phase == AUTONOMOUS:
            target = self.policy.step(ctx)
            if target is not None:
                self.auto_active_s += ctx.dt
                if self.hil.record_mode == "all":
                    self._record(ctx, target, sess.last_observation() if sess else None, intervention=False)
            self._rotate_episode()
        elif self.phase == PAUSED:
            self.policy.background(ctx)
            target = dict(self._hold) if self._hold else None
        else:  # CORRECTING
            self.policy.background(ctx)
            target = self._correction_target(ctx)
            if ctx.leader_q is not None:
                try:
                    obs = sess.observe(ctx.follower_q) if sess is not None else None
                except Exception as e:  # 相机读不到：暂停，不让控制循环报故障
                    ctx.pause_request = f"读取观测失败：{e}"
                    self._publish(ctx)
                    return target
                self._record(ctx, dict(ctx.leader_q), obs, intervention=True)
                self.correction_s += ctx.dt
            self._rotate_episode()
        self._check_target_reached(ctx)
        self._publish(ctx)
        return target

    def leader_target(self, ctx: ControlContext) -> dict[str, float] | None:
        if self.phase != PAUSED and not self.finished:
            return None
        tr = self._leader_tracker
        if tr is None:
            return None
        out = tr.step(ctx.dt or 1.0 / 30)
        return out

    def background(self, ctx: ControlContext) -> None:
        self._drain_saved()
        self.policy.background(ctx)
        self._publish(ctx)

    def on_pause(self, ctx: ControlContext) -> None:
        """M1 平台暂停（看门狗、顶栏暂停、守卫拒绝、推理失败）。"""
        if self.finished:
            return
        if self.phase == AUTONOMOUS:
            self.policy.on_pause(ctx)
        elif self.phase == CORRECTING:
            self._end_correction(ctx, save=False, why="平台暂停打断了纠正，这一段不保存")
        self.phase = PAUSED
        self._leader_tracker = None
        self._open_segment("hold", note="平台暂停")
        if ctx.leader_q is not None:
            ctx.leader_torque_request = True  # 主臂原地保持（不卸力，人手里的主臂不会掉）

    def on_resume(self, ctx: ControlContext) -> None:
        """M1 平台继续：一律回到 DAgger 暂停，并重新把主臂对齐到从臂。"""
        if self.finished:
            return
        self._enter_paused(ctx, note="平台继续：回到暂停，主臂重新对齐")
        ctx.emit("info", "已回到「暂停」：主臂重新对齐到从臂。要继续自主点「继续自主」，要接管点「开始纠正」")

    def on_exit(self, ctx: ControlContext) -> None:
        if ctx.estop_reason and not self.finished:
            # 急停：进行中的这段多半是出了状况，不当示教数据；已存的条数照常收尾
            if self.phase == CORRECTING:
                self._end_correction(ctx, save=False, why="急停：进行中的这段纠正已丢弃")
                self.phase = PAUSED
            self._finish(ctx, reason=f"急停（{ctx.estop_reason}）", switching=True, save_pending=False)
        else:
            self._finish(ctx, reason="退出接管模式", switching=True)
        self.policy.on_exit(ctx)
        ctx.telemetry_extra.pop("hil", None)

    # ================================================================ 转移
    def _enter_paused(self, ctx: ControlContext, note: str | None = None) -> None:
        from ..control.motion import SmoothTracker

        self.phase = PAUSED
        self._hold = dict(ctx.follower_q)
        self._follow_tracker = None
        if ctx.leader_q is not None:
            tr = SmoothTracker(ctx.leader_q, speed_scale=self.hil.align_speed)
            tr.set_goal(self._hold)
            self._leader_tracker = tr
            ctx.leader_torque_request = True
        self._open_segment(PAUSED, note=note)

    def _transition(self, event: str, ctx: ControlContext) -> dict:
        key = (self.phase, event)
        if key not in TRANSITIONS:
            raise ValueError(f"「{PHASE_LABEL[self.phase]}」时不能做这个操作")
        new = TRANSITIONS[key]
        old = self.phase
        if old == AUTONOMOUS and new == PAUSED:
            self.policy.on_pause(ctx)
            self._enter_paused(ctx)
            ctx.emit("info", "暂停：从臂停住，主臂上力矩并平滑对齐到从臂")
        elif old == PAUSED and new == CORRECTING:
            self._start_correction(ctx)
        elif old == CORRECTING and new == PAUSED:
            self._end_correction(ctx, save=True)
            self._enter_paused(ctx, note=None)
        elif old == PAUSED and new == AUTONOMOUS:
            ctx.leader_torque_request = False
            self._leader_tracker = None
            self.phase = AUTONOMOUS
            self.policy.on_resume(ctx)  # 清空旧动作块，从当前画面重新推理（失败过就重新加载）
            self._open_segment(AUTONOMOUS)
            ctx.emit("info", "继续自主：主臂卸力，策略从当前状态重新推理")
        return {"phase": self.phase, "from": old}

    def _start_correction(self, ctx: ControlContext) -> None:
        if ctx.leader_q is None:
            raise ValueError("读不到主臂，不能接管")
        err = self._err_to(ctx.leader_q, self._hold)
        if err[0] > self.hil.align_tolerance_deg:
            raise ValueError(
                f"主臂还没对齐到从臂（{err[1]} 差 {err[0]:.1f}，要小于 {self.hil.align_tolerance_deg:g}）：等对齐完成再开始纠正"
            )
        sess = self.policy.session
        if sess is None or not sess.cameras_ready:
            raise ValueError("相机还没就绪（推理还在加载或加载失败），现在接管录不到画面")
        from ..control.motion import SmoothTracker

        # 主从还有一点差：从臂先按平滑轨迹追上主臂，再直接跟随（和镜像遥操作的软启动一样）
        ref = ctx.last_sent or ctx.follower_q
        self._follow_tracker = (
            SmoothTracker(ref, speed_scale=0.5) if self._err_to(ctx.leader_q, ref)[0] > 1.0 else None
        )
        self._leader_tracker = None
        ctx.leader_torque_request = False
        self.phase = CORRECTING
        self._correction_started = time.time()
        self._open_segment(CORRECTING)
        ctx.emit("warn", "开始纠正：主臂已卸力，从臂跟随主臂。这段录为人工介入数据")

    def _correction_target(self, ctx: ControlContext) -> dict[str, float] | None:
        if ctx.leader_q is None:
            return dict(self._hold) if self._hold else None
        tr = self._follow_tracker
        if tr is None:
            return dict(ctx.leader_q)
        tr.set_goal(ctx.leader_q)
        out = tr.step(ctx.dt or 1.0 / 30)
        if max(abs(out[k] - ctx.leader_q[k]) for k in ctx.leader_q) < 1.0:
            self._follow_tracker = None
        return out

    def _end_correction(self, ctx: ControlContext, *, save: bool, why: str | None = None) -> None:
        dur = time.time() - (self._correction_started or time.time())
        self._correction_started = None
        too_short = dur < self.hil.min_correction_s
        if not too_short:
            self.interventions += 1
        cur = self._cur
        if self.hil.record_mode == "corrections":
            if save and not too_short:
                self._save_episode("correction")
            else:
                if self.recorder is not None:
                    self.recorder.discard()
                if cur is not None:
                    cur["saved"] = False
                self.discarded += 1
                ctx.emit("warn", why or f"纠正只有 {dur:.1f} s，当作误触，不保存")
        ctx.leader_torque_request = True

    def _rotate_episode(self) -> None:
        if self.hil.record_mode != "all" or self.phase == CORRECTING or self.episode_started_at is None:
            return
        if time.time() - self.episode_started_at >= self.hil.episode_time_s and self._save_episode("rotate"):
            self._events.append(("info", f"到达每条时长 {self.hil.episode_time_s:g} s，自动分条"))

    def _check_target_reached(self, ctx: ControlContext) -> None:
        if self.finished or self.phase == CORRECTING:
            return
        if self.saves_requested >= self.hil.num_episodes:
            self._finish(ctx, reason=f"已录满 {self.hil.num_episodes} 条")

    def _finish(
        self, ctx: ControlContext, *, reason: str, switching: bool = False, save_pending: bool | None = None
    ) -> None:
        if self.finished:
            return
        if self.phase == CORRECTING:
            self._end_correction(ctx, save=True)
        if self.phase == AUTONOMOUS:
            self.policy.on_pause(ctx)
        if save_pending is None:
            save_pending = self.hil.record_mode == "all"
        if self.recorder is not None:
            if save_pending and self.recorder.frames_in_buffer > 0:
                self.saves_requested += 1
            self.recorder.close(save_pending=save_pending)
        self.finished = True
        self.finish_reason = reason
        self._hold = dict(ctx.follower_q) if ctx.follower_q else self._hold
        self._close_segment()
        if not switching and ctx.leader_q is not None:
            # 收尾后两条臂都原地保持；主臂上力矩，免得人一松手主臂掉下来
            from ..control.motion import SmoothTracker

            self._leader_tracker = SmoothTracker(ctx.leader_q, speed_scale=self.hil.align_speed)
            ctx.leader_torque_request = True
        self.policy.on_pause(ctx)
        ctx.emit("info", f"本次接管会话结束：{reason}。数据集正在收尾（写完前别关程序）")
        self._save_record(ctx, force=True)

    # ================================================================ 按钮
    def command(self, name: str, args: dict, ctx: ControlContext) -> dict:
        if name == "trace":
            seq = int(args.get("seq", 0))
            for s in self.segments:
                if s["seq"] == seq:
                    return dict(s)
            raise ValueError(f"没有第 {seq} 段")
        if self.finished and name != "status":
            raise ValueError("本次会话已结束：点「新会话」再开始")
        if name in ("pause_resume", "correction"):
            res = self._transition(name, ctx)
        elif name == "discard":
            res = self._discard(ctx)
        elif name == "save_episode":
            if self.hil.record_mode != "all":
                raise ValueError("只录纠正时，每段纠正结束自动存一条，不需要手动保存")
            if self.phase == CORRECTING:
                raise ValueError("纠正中不能分条：先结束纠正")
            if not self._save_episode("manual"):
                raise ValueError("这一条还没有录到帧")
            res = {"saved": True}
        elif name == "finish":
            self._finish(ctx, reason="手动结束")
            res = {"finished": True}
        elif name == "status":
            res = {}
        else:
            raise ValueError(f"接管模式不认识命令 {name!r}")
        self._publish(ctx)
        return res

    def _discard(self, ctx: ControlContext) -> dict:
        if self.hil.record_mode == "corrections":
            if self.phase != CORRECTING:
                raise ValueError("只有纠正进行中才能放弃这一段")
            self._correction_started = None
            if self.recorder is not None:
                self.recorder.discard()
            if self._cur is not None:
                self._cur["saved"] = False
                self._cur["note"] = "已放弃"
            self.discarded += 1
            ctx.emit("warn", "已放弃这段纠正（不保存，不计入干预次数）")
            self._enter_paused(ctx)
            return {"discarded": True}
        n = self.recorder.discard() if self.recorder is not None else 0
        self.discarded += 1
        self.episode_started_at = time.time()
        ctx.emit("warn", f"已放弃当前这一条（{n} 帧）")
        return {"discarded": n}

    # ================================================================ 遥测 / 落盘
    def stats(self) -> dict[str, Any]:
        auto = self.auto_active_s
        corr = self.correction_s
        n = self.interventions
        return {
            "interventions": n,
            "correction_s": round(corr, 1),
            "auto_s": round(auto, 1),
            # 平均干预间隔：策略平均能自主跑多久才需要人接管一次（越长越好）
            "mtbi_s": round(auto / n, 1) if n else None,
            "autonomy": round(auto / (auto + corr), 3) if (auto + corr) > 0 else None,
            "discarded": self.discarded,
            "episodes": self.recorder.episodes_saved if self.recorder else 0,
            "episodes_requested": self.saves_requested,
        }

    def _publish(self, ctx: ControlContext) -> None:
        while self._events:
            lv, msg = self._events.popleft()
            ctx.emit(lv, msg)
        if self.phase == PAUSED and self._hold and ctx.leader_q:
            self._align_err = self._err_to(ctx.leader_q, self._hold)
        else:
            self._align_err = None
        cur_ep_s = time.time() - self.episode_started_at if self.episode_started_at else None
        segs = [{k: v for k, v in s.items() if k != "trace"} for s in self.segments[-SEGMENTS_IN_TELEMETRY:]]
        if self._cur is not None and segs:
            segs[-1]["dur"] = round(time.time() - self._cur["t0"], 2)
        ctx.telemetry_extra["hil"] = {
            "session_id": self.session_id,
            "phase": self.phase,
            "finished": self.finished,
            "finish_reason": self.finish_reason,
            "align": (
                {
                    "err": round(self._align_err[0], 2),
                    "joint": self._align_err[1],
                    "ok": self._align_err[0] <= self.hil.align_tolerance_deg,
                    "tolerance": self.hil.align_tolerance_deg,
                }
                if self._align_err
                else None
            ),
            "settings": self.hil.model_dump(mode="json"),
            "task": self.task,
            "round": self.args.get("round"),
            "checkpoint": self.args.get("checkpoint"),
            "recorder": self.recorder.status() if self.recorder else None,
            "episode_elapsed_s": round(cur_ep_s, 1) if cur_ep_s is not None else None,
            "correction_elapsed_s": round(time.time() - self._correction_started, 1)
            if self._correction_started
            else None,
            "stats": self.stats(),
            "segments": segs,
            "started_at": self.started_at,
        }
        if time.time() - self._last_record_save > SAVE_RECORD_EVERY_S:
            self._save_record(ctx)

    def _save_record(self, ctx: ControlContext, *, force: bool = False) -> None:
        self._last_record_save = time.time()
        from .store import save_session

        rec = {
            "id": self.session_id,
            "profile": ctx.profile.name,
            "backend": ctx.profile.backend,
            "round": self.args.get("round"),
            "checkpoint": self.args.get("checkpoint"),
            "dataset": self.recorder.repo_id if self.recorder else None,
            "dataset_root": str(self.recorder.root) if self.recorder else None,
            "record_mode": self.hil.record_mode,
            "task": self.task,
            "started_at": self.started_at,
            "ended_at": time.time() if self.finished else None,
            "finished": self.finished,
            "finish_reason": self.finish_reason,
            "stats": self.stats(),
            "segments": self.segments,
        }
        with contextlib.suppress(Exception):
            save_session(rec)


@register_command_builder("hil")
def _hil_command(profile) -> dict:
    from .commands import dagger_argv

    return dagger_argv(profile)
