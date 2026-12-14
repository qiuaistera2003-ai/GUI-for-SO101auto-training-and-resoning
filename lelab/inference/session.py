"""推理会话：在控制进程里，用 LeRobot 自己的代码建推理上下文，每帧喂观测、取动作。

和 lerobot-rollout 的关系（尽量一行不改地复用）：
- build_rollout_context()：加载检查点、对齐关节顺序、建处理器、建 sync / rtc / remote 引擎、远程准入；
- 每帧走 lerobot.rollout.strategies.core.send_next_action()：权限检查、取动作、插值、保持、提交，
  和 lerobot-rollout --strategy.type=base 的那一帧是同一段代码；
- 唯一的区别：机器人是 PlatformProxyRobot（proxy_robot.py），动作交回平台过安全守卫再下发。

线程：
- 加载在后台线程（模型加载可能几十秒），期间控制循环照常 30 Hz 保持，界面显示"加载中"；
- tick() / pause() / resume() 只在控制线程调用；
- close() 把 engine.stop() 放到后台线程，急停时不卡控制循环。
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from typing import Any

from .settings import JOINTS, STATE_NAMES, InferenceSettings

logger = logging.getLogger(__name__)

# 学案第 5 课的量都按"步"算：d（延迟步数）、s（每隔几步发起一次推理）、H（块长）
LATENCY_WINDOW_S = 15.0
FUTURE_MAX_ROWS = 60  # 遥测 30 Hz 发给页面，块太长会占带宽（Tailscale 远程看）
SEAM_KEEP = 40
JUMP_WINDOW = 300
HEAVY_TELEMETRY_PERIOD_S = 0.1

# 支持 RTC 引导的策略类型（LeRobot 0.7 源码里实现了 supports_rtc 的）
RTC_POLICY_TYPES = {"smolvla", "pi0", "pi05", "groot", "evo1", "molmoact2", "lingbot_vla_v2", "lelab_demo"}


def _round_rows(t, rows: int | None = None) -> list[list[float]]:
    if t is None:
        return []
    arr = t[:rows] if rows else t
    return [[round(float(v), 1) for v in row[:6]] for row in arr.tolist()]


class InferenceSession:
    def __init__(
        self,
        settings: InferenceSettings,
        *,
        fps: int,
        backend: str,
        emit: Callable[[str, str], None],
    ):
        self.settings = settings
        self.fps = fps
        self.backend = backend
        self.emit = emit
        self.phase = "idle"  # idle → loading → ready → (failed | closed)
        self.message = ""
        self.error: str | None = None
        self.created = time.monotonic()
        self.loaded_in_s: float | None = None

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._shutdown = threading.Event()
        self._cameras: dict[str, Any] = {}
        self._camera_error: str | None = None
        self._cams_ready = False

        # 推理上下文（加载完成后才有）
        import uuid

        from .proxy_robot import SLOTS, FeedSlot

        self.ctx = None
        self.engine = None
        self.feed_key = uuid.uuid4().hex
        self.slot = FeedSlot()
        SLOTS[self.feed_key] = self.slot
        self.interpolator = None
        self.runtime = None  # ChunkRuntime（rtc / remote 才有）
        self.policy_info: dict[str, Any] = {}
        self.remote_info: dict[str, Any] = {}

        # 运行时状态
        self._motion_started = False
        self._cached_obs = None
        self._ticks_active = 0
        self._starved = 0
        self._dispatched = 0
        self._last_cmd: dict[str, float] | None = None
        self._jumps: deque[float] = deque(maxlen=JUMP_WINDOW)
        self._seams: deque[dict] = deque(maxlen=SEAM_KEEP)
        self._last_seam: dict | None = None
        self._seam_seq = 0
        self._chunks = 0
        self._sync_prev_queue = 0
        self._heavy_cache: dict[str, Any] = {}
        self._heavy_t = 0.0

    # ================================================================ 生命周期
    def start(self) -> None:
        self.phase = "loading"
        self.message = "正在加载"
        self._cams_ready = False
        self._thread = threading.Thread(target=self._load, daemon=True, name="inference-loader")
        self._thread.start()

    def _open_cameras(self) -> None:
        """在加载线程里开相机（真相机 connect 要预热一两秒，不能卡控制线程）。"""
        from .cameras import make_camera

        for spec in self.settings.cameras:
            try:
                cam = make_camera(spec, self.backend)
                cam.connect()
                self._cameras[spec.name] = cam
            except Exception as e:
                self._camera_error = f"相机 {spec.name}（{spec.index_or_path}）打不开：{e}"
                logger.warning(self._camera_error)
                for c in self._cameras.values():
                    with contextlib.suppress(Exception):
                        c.disconnect()
                self._cameras.clear()
                break
        self._cams_ready = True

    def _build_config(self):
        import lelab.inference.demo  # noqa: F401 - 注册 lelab_demo 策略类型
        from lerobot.configs import PreTrainedConfig
        from lerobot.inference import RemoteInferenceConfig, RTCInferenceConfig, SyncInferenceConfig
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        from lerobot.rollout.configs import RolloutConfig

        from .proxy_robot import PlatformProxyRobotConfig

        s = self.settings
        robot = PlatformProxyRobotConfig(
            id="lelab_platform",
            camera_shapes={c.name: [c.height, c.width] for c in s.cameras},
            feed_key=self.feed_key,
        )
        common = {
            "robot": robot,
            "fps": float(self.fps),
            "task": s.task,
            "rename_map": dict(s.rename_map),
            "return_to_initial_position": False,
            "status_interval_s": 0.0,
            "play_sounds": False,
        }
        if s.is_remote:
            r = s.remote
            blend_components = [f"{j}.pos" for j in JOINTS[:5]] if r.blend_steps > 0 else []
            inference = RemoteInferenceConfig(
                endpoint=s.effective_endpoint(),
                deployment=r.deployment,
                mode=r.mode,
                semantics=r.semantics,
                refill_seconds=r.refill_seconds,
                chunk_merge=r.chunk_merge if r.mode == "chunk" else "append",
                blend_steps=r.blend_steps if r.mode == "chunk" else 0,
                blend_weight=r.blend_weight,
                blend_components=blend_components if r.mode == "chunk" else [],
                encoding=r.encoding,
                jpeg_quality=r.jpeg_quality,
                handshake_timeout_s=r.handshake_timeout_s,
                action_timeout_s=r.action_timeout_s,
                startup_timeout_s=r.startup_timeout_s,
                max_observation_age_s=s.max_observation_age_s,
                action_starvation_grace_s=s.action_starvation_grace_s,
            )
            return RolloutConfig(inference=inference, **common)

        if not s.checkpoint:
            raise ValueError("还没有选模型（检查点）")
        policy_cfg = PreTrainedConfig.from_pretrained(s.checkpoint)
        policy_cfg.pretrained_path = s.checkpoint
        # 精度开关：大模型改参数存储类型（policy.dtype），小模型只能开 AMP（policy.use_amp）。
        # 和命令行的 --policy.dtype / --policy.use_amp 是同一个字段，见 lelab/precision.py
        plan = s.precision_plan(policy_cfg.type)
        if plan.dtype:
            import torch

            policy_cfg.dtype = getattr(torch, plan.dtype)
        if plan.use_amp is not None:
            policy_cfg.use_amp = plan.use_amp
        if s.engine == "sync":
            inference = SyncInferenceConfig()
        else:
            rtc = RTCConfig(
                enabled=s.rtc.enabled,
                execution_horizon=s.rtc.execution_horizon,
                max_guidance_weight=s.rtc.max_guidance_weight,
            )
            from lerobot.configs.types import RTCAttentionSchedule

            rtc.prefix_attention_schedule = RTCAttentionSchedule[s.rtc.prefix_attention_schedule]
            inference = RTCInferenceConfig(
                rtc=rtc,
                queue_threshold=s.rtc.queue_threshold,
                max_observation_age_s=s.max_observation_age_s,
                action_starvation_grace_s=s.action_starvation_grace_s,
            )
        return RolloutConfig(policy=policy_cfg, inference=inference, device=s.resolved_device(), **common)

    def _load(self) -> None:
        t0 = time.monotonic()
        try:
            self.message = "打开相机…"
            self._open_cameras()
            if self._camera_error:
                raise RuntimeError(self._camera_error)
            from lerobot.rollout.context import build_rollout_context
            from lerobot.utils.action_interpolator import ActionInterpolator

            s = self.settings
            where = {
                "local": "本机进程内",
                "local_server": "本机推理服务",
                "cloud": "云端（SSH 隧道）",
                "lan": "局域网主机",
            }[s.location]
            self.message = f"{where}：{'连接服务器' if s.is_remote else '加载模型'}…"
            cfg = self._build_config()
            # 等第一帧观测喂进来（build_rollout_context 连接时会读一次）
            deadline = time.monotonic() + 5.0
            while self.slot.obs is None and time.monotonic() < deadline:
                time.sleep(0.02)
            ctx = build_rollout_context(cfg, self._shutdown)
            engine = ctx.policy.inference
            engine.latency.configure(LATENCY_WINDOW_S)
            self.interpolator = ActionInterpolator(multiplier=1)
            engine.reset()
            engine.start()
            self.ctx = ctx
            self.engine = engine
            self.runtime = getattr(engine, "runtime", None) or getattr(engine, "_runtime", None)
            if self.runtime is not None:
                self._hook_runtime(self.runtime)
            self._describe(ctx, cfg)
            if self._shutdown.is_set():
                raise RuntimeError("加载期间推理已被停止")
            self.loaded_in_s = round(time.monotonic() - t0, 2)
            self.phase = "ready"
            self.message = f"已就绪（{self.loaded_in_s:.1f} s）"
            self.emit("info", f"推理已就绪：{self._summary()}，用时 {self.loaded_in_s:.1f} s")
        except Exception as e:
            self.error = _friendly_error(e, self.settings)
            self.phase = "failed"
            self.message = self.error
            logger.error("推理加载失败：%s\n%s", e, traceback.format_exc())
            self.emit("error", f"推理加载失败：{self.error}")
            self._stop_engine()

    def _describe(self, ctx, cfg) -> None:
        s = self.settings
        pol = ctx.policy.policy
        info: dict[str, Any] = {"engine": "remote" if s.is_remote else s.engine, "location": s.location}
        if pol is not None:
            c = pol.config
            info.update(
                type=c.type,
                chunk_size=int(getattr(c, "chunk_size", 0) or getattr(c, "n_action_steps", 1) or 1),
                n_action_steps=int(getattr(c, "n_action_steps", 0) or 0),
                device=str(cfg.device),
                path=s.checkpoint,
                supports_rtc=bool(getattr(pol, "supports_rtc", lambda: False)()),
                precision={
                    **s.precision_plan(c.type).to_dict(),
                    **_param_precision(pol),
                    # LeRobot 只在同步引擎、CUDA 上按 use_amp 开 autocast
                    "use_amp_active": bool(getattr(c, "use_amp", False))
                    and str(cfg.device).startswith("cuda")
                    and s.engine == "sync",
                },
            )
        if s.is_remote and self.runtime is not None:
            client = getattr(self.engine, "client", None)
            desc = getattr(client, "descriptor", None) or {}
            caps = getattr(client, "capabilities", None)
            steps = getattr(caps, "execution_steps", None)
            rtype = _descriptor_policy_type(desc) or _local_policy_type(s.server.checkpoint or s.checkpoint)
            info.update(
                type=rtype,
                chunk_size=int(caps.prediction_steps) if caps else None,
                n_action_steps=int(steps) if steps else None,
                device="远程",
                path=s.server.checkpoint or s.checkpoint,
                supports_rtc=bool(caps and any(m.value.startswith("rtc") for m in caps.modes)),
                precision=s.precision_plan(rtype).to_dict(),
            )
            self.remote_info = {
                "endpoint": s.effective_endpoint(),
                "deployment": s.remote.deployment,
                "instance": desc.get("instance_id") if isinstance(desc, dict) else None,
                "modes": [m.value for m in getattr(caps, "modes", ())] if caps else [],
                "execution_steps": steps,
                "action_interval_s": getattr(caps, "action_interval", None),
            }
        self.policy_info = info

    def _summary(self) -> str:
        p = self.policy_info
        s = self.settings
        how = (
            "远程 " + s.remote.mode
            if s.is_remote
            else ("同步" if s.engine == "sync" else ("RTC" if s.rtc.enabled else "异步分块（无 RTC）"))
        )
        return f"{p.get('type') or '?'} · {how} · H={p.get('chunk_size') or '?'}"

    def close(self) -> None:
        """退出推理：停引擎、关相机。放后台线程做，控制线程立刻返回。"""
        self._shutdown.set()
        self.phase = "closed" if self.phase != "failed" else self.phase
        threading.Thread(target=self._close_bg, daemon=True, name="inference-close").start()

    def _close_bg(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=60)
        self._stop_engine()
        for cam in self._cameras.values():
            with contextlib.suppress(Exception):
                cam.disconnect()
        self._cameras.clear()
        from .proxy_robot import SLOTS

        SLOTS.pop(self.feed_key, None)

    def _stop_engine(self) -> None:
        eng = self.engine
        if eng is not None:
            try:
                eng.stop()
            except Exception as e:  # pragma: no cover
                logger.warning("停止推理引擎出错：%s", e)
        ctx = self.ctx
        if ctx is not None:
            with contextlib.suppress(Exception):
                ctx.hardware.robot_wrapper.inner.disconnect()

    # ================================================================ 每帧（控制线程）
    def _observation(self, follower_q: dict[str, float]) -> dict[str, Any]:
        obs: dict[str, Any] = {k: float(follower_q.get(k, 0.0)) for k in STATE_NAMES}
        for name, cam in self._cameras.items():
            cam.set_joints(follower_q)
            obs[name] = cam.read()
        return obs

    def _feed(self, follower_q: dict[str, float]) -> None:
        obs = self._observation(follower_q)
        with self.slot.lock:
            self.slot.obs = obs

    # ---- M4：接管录制要在"非推理"阶段也拿到相机画面 ----
    @property
    def cameras_ready(self) -> bool:
        return self._cams_ready and self._camera_error is None and self.phase not in ("closed",)

    def observe(self, follower_q: dict[str, float]) -> dict[str, Any] | None:
        """读一帧观测（关节 + 相机）并喂给代理机器人。相机还没打开时返回 None。"""
        if not self.cameras_ready:
            return None
        obs = self._observation(follower_q)
        with self.slot.lock:
            self.slot.obs = obs
        return obs

    def last_observation(self) -> dict[str, Any] | None:
        """本帧 tick() 喂给策略的那份观测（录制自主段时用，避免同一帧读两次相机）。"""
        with self.slot.lock:
            return dict(self.slot.obs) if self.slot.obs is not None else None

    def _take_sent(self) -> dict[str, float] | None:
        with self.slot.lock:
            sent, self.slot.sent = self.slot.sent, None
            return sent

    def tick(self, follower_q: dict[str, float]) -> dict[str, float] | None:
        if self.phase != "ready":
            if self.phase == "loading" and self._cams_ready:
                # 加载期间也要喂：build_rollout_context 连接时会读一次观测
                with contextlib.suppress(Exception):
                    self._feed(follower_q)
            return None
        from lerobot.rollout.strategies.core import send_next_action

        ctx, engine, interp = self.ctx, self.engine, self.interpolator
        self._feed(follower_q)
        wrapper = ctx.hardware.robot_wrapper
        obs_raw = wrapper.get_observation()
        if not self._motion_started:
            engine.resume()
            self._motion_started = True
        if self._cached_obs is None or interp.needs_new_action():
            obs_processed = ctx.processors.robot_observation_processor(obs_raw)
            engine.notify_observation(obs_processed)
            self._cached_obs = obs_processed
        obs_processed = self._cached_obs
        self._ticks_active += 1
        step = send_next_action(obs_processed, obs_raw, ctx, interp)
        engine.pump_query(obs_processed)
        sent = self._take_sent()
        if step is None:
            self._starved += 1 if self._ticks_active > self.fps else 0  # 第一秒等首块不算
        else:
            self._dispatched += 1
        if sent is not None:
            self._note_command(sent)
            if self.runtime is None:
                self._note_sync_queue()
        if engine.failed:
            self.phase = "failed"
            tb = engine.failure_traceback or "推理引擎故障"
            self.error = _last_line(tb)
            self.message = self.error
            self.emit("error", f"推理引擎故障：{self.error}")
            self._stop_engine()
            return None
        return sent

    def _note_command(self, cmd: dict[str, float]) -> None:
        if self._last_cmd is not None:
            jump = max(abs(cmd[k] - self._last_cmd.get(k, cmd[k])) for k in STATE_NAMES[:5])
            self._jumps.append(jump)
        self._last_cmd = cmd

    def _note_sync_queue(self) -> None:
        pol = self.ctx.policy.policy if self.ctx else None
        if pol is None:
            return
        q = int(pol.count_queued_actions())
        if q > self._sync_prev_queue:  # 队列变长 = 刚算完一块
            self._chunks += 1
            jump = self._jumps[-1] if self._jumps else 0.0
            lat = self.engine.latency.recent(time.monotonic())
            self._add_seam(
                {
                    "latency_ms": round(lat[-1] * 1000.0, 1) if lat else None,
                    "jump": round(jump, 2),
                    "delay_steps": None,
                    "kind": "sync",
                }
            )
        self._sync_prev_queue = q

    def pause(self) -> None:
        """平台暂停（用户 / 看门狗）：撤销异步动作，清插值，等继续。"""
        eng = self.engine
        if eng is not None and self.phase == "ready":
            with contextlib.suppress(Exception):
                eng.pause()
        if self.interpolator is not None:
            self.interpolator.reset()
        self._cached_obs = None
        self._motion_started = False

    def resume(self) -> None:
        eng = self.engine
        if eng is None or self.phase != "ready":
            return
        if self.settings.reset_on_resume:
            with contextlib.suppress(Exception):
                eng.reset()
        if self.interpolator is not None:
            self.interpolator.reset()
        self._cached_obs = None
        self._ticks_active = 0
        # 真正的 engine.resume() 在下一帧 tick 里做（先喂一帧新观测）

    def set_task(self, task: str) -> bool:
        self.settings.task = task
        if self.engine is not None:
            return bool(self.engine.set_task(task))
        return False

    # ================================================================ 接缝记录
    def _hook_runtime(self, runtime) -> None:
        orig = runtime.accept

        def accept(request, chunk, *, task_version):
            before = runtime.queue.snapshot()
            ok = orig(request, chunk, task_version=task_version)
            try:
                if ok:
                    self._record_seam(before, runtime.queue.snapshot(), dict(runtime.last_accept), request)
            except Exception:  # 记录失败不能影响推理
                logger.debug("记录接缝失败", exc_info=True)
            return ok

        runtime.accept = accept

    def _record_seam(self, before, after, last_accept: dict, request) -> None:
        import torch

        old = before.canonical_actions
        new = after.canonical_actions
        if new is None or len(new) == 0:
            return
        shift = max(0, after.cursor - before.cursor) if after.generation == before.generation else 0
        if old is not None and shift:
            old = old[shift:]
        jump = 0.0
        joint = None
        kind = "replace"
        if old is not None and len(old) > 0:
            n = min(len(old), len(new))
            if n and torch.allclose(old[:n], new[:n]):
                # 追加：接缝在旧块末尾
                kind = "append"
                if len(new) > len(old):
                    d = (new[len(old)] - old[-1])[:5].abs()
                    jump, j = float(d.max()), int(d.argmax())
                    joint = JOINTS[j]
            else:
                d = (new[0] - old[0])[:5].abs()
                jump, j = float(d.max()), int(d.argmax())
                joint = JOINTS[j]
        lat = (time.monotonic() - request.submitted_at) if hasattr(request, "submitted_at") else None
        interval = 1.0 / self.fps
        rec = {
            "seq": self._seam_seq + 1,
            "t": time.time(),
            "kind": kind,
            "latency_ms": round(lat * 1000.0, 1) if lat is not None else None,
            "delay_steps": int(math.ceil(lat / interval)) if lat else None,
            "trimmed": last_accept.get("trimmed_actions"),
            "overlap": last_accept.get("overlap_steps"),
            "blended": last_accept.get("blended_steps"),
            "jump": round(jump, 2),
            "joint": joint,
        }
        with self._lock:
            self._seam_seq += 1
            self._chunks += 1
            self._last_seam = {
                **rec,
                "old": _round_rows(old, 60),
                "new": _round_rows(new, 60),
            }
        self._add_seam(rec)

    def _add_seam(self, rec: dict) -> None:
        with self._lock:
            self._seams.append(rec)

    # ================================================================ 遥测
    def telemetry(self) -> dict[str, Any]:
        now = time.monotonic()
        out: dict[str, Any] = {
            "phase": self.phase,
            "message": self.message,
            "error": self.error,
            "location": self.settings.location,
            "engine": "remote" if self.settings.is_remote else self.settings.engine,
            "rtc_enabled": (self.settings.remote.mode == "rtc_guided")
            if self.settings.is_remote
            else (self.settings.engine == "rtc" and self.settings.rtc.enabled),
            "task": self.settings.task,
            "policy": self.policy_info,
            "remote": self.remote_info,
            "loaded_in_s": self.loaded_in_s,
            "fps": self.fps,
            "cameras": list(self._cameras),
        }
        if self.phase != "ready":
            return out
        if now - self._heavy_t >= HEAVY_TELEMETRY_PERIOD_S:
            self._heavy_t = now
            self._heavy_cache = self._heavy(now)
        out.update(self._heavy_cache)
        out["counters"] = {
            "dispatched": self._dispatched,
            "starved": self._starved,
            "chunks": self._chunks,
        }
        return out

    def _heavy(self, now: float) -> dict[str, Any]:
        eng = self.engine
        interval = 1.0 / self.fps
        lat = sorted(eng.latency.recent(now)) if eng is not None else []
        latency = None
        if lat:
            latency = {
                "n": len(lat),
                "last_ms": round(eng.latency.recent(now)[-1] * 1000.0, 1),
                "p50_ms": round(lat[len(lat) // 2] * 1000.0, 1),
                "p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))] * 1000.0, 1),
                "max_ms": round(lat[-1] * 1000.0, 1),
            }
        h = self.policy_info.get("chunk_size")
        sched: dict[str, Any] = {"H": h, "interval_s": interval}
        future: list[list[float]] = []
        if self.runtime is not None:
            rt = self.runtime
            snap = rt.queue.snapshot()
            queue = 0 if snap.canonical_actions is None else len(snap.canonical_actions)
            future = _round_rows(snap.canonical_actions, FUTURE_MAX_ROWS)
            turnaround = rt.turnaround
            refill_steps = rt.effective_refill / interval
            sched.update(
                queue=queue,
                turnaround_ms=round(turnaround * 1000.0, 1) if turnaround else None,
                d=int(math.ceil(turnaround / interval)) if turnaround else None,
                refill_steps=round(refill_steps, 1),
                configured_refill_steps=round(rt.refill_seconds / interval, 1),
                s=round(h - refill_steps, 1) if h else None,
                pending=rt.pending is not None,
                held=bool(rt.held),
            )
        else:
            pol = self.ctx.policy.policy if self.ctx else None
            q = int(pol.count_queued_actions()) if pol is not None else 0
            n_steps = self.policy_info.get("n_action_steps") or h
            d = int(math.ceil(lat[-1] / interval)) if lat else None
            sched.update(queue=q, d=d, s=n_steps, refill_steps=0, sync=True)
        jumps = sorted(self._jumps)
        jump = None
        if jumps:
            jump = {
                "p95": round(jumps[min(len(jumps) - 1, int(0.95 * len(jumps)))], 2),
                "max": round(jumps[-1], 2),
                "mean": round(sum(jumps) / len(jumps), 2),
            }
        with self._lock:
            seams = list(self._seams)[-20:]
            last_seam = self._last_seam
        return {
            "latency": latency,
            "schedule": sched,
            "future": future,
            "jump": jump,
            "seams": seams,
            "last_seam": last_seam,
        }


def _param_precision(policy) -> dict:
    """模型参数实际是什么类型：占参数量最多的 dtype 和它的占比（大模型 bf16 时会留少数层在 32 位）。"""
    counts: dict[str, int] = {}
    try:
        for prm in policy.parameters():
            k = str(prm.dtype).removeprefix("torch.")
            counts[k] = counts.get(k, 0) + prm.numel()
    except Exception:
        return {}
    total = sum(counts.values())
    if not total:
        return {}
    main = max(counts, key=counts.__getitem__)
    return {"params_dtype": main, "params_share": round(counts[main] / total, 3)}


def _descriptor_policy_type(desc) -> str | None:
    if not isinstance(desc, dict):
        return None
    for key in ("policy_type", "policy", "model_type"):
        v = desc.get(key)
        if isinstance(v, str):
            return v
    art = desc.get("artifact_identity")
    if isinstance(art, dict):
        for key in ("policy_type", "type"):
            if isinstance(art.get(key), str):
                return art[key]
    return None


def _local_policy_type(path: str | None) -> str | None:
    """远程服务不报策略类型时，若本机恰好有同一个 checkpoint，就从它的 config.json 读。"""
    if not path:
        return None
    try:
        from .checkpoints import inspect as inspect_ckpt

        return inspect_ckpt(path).get("type")
    except Exception:
        return None


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in str(text).strip().splitlines() if ln.strip()]
    return lines[-1] if lines else str(text)


def _friendly_error(e: Exception, s: InferenceSettings) -> str:
    msg = f"{type(e).__name__}: {e}"
    low = msg.lower()
    hints = []
    if "rtc inference is not supported" in low:
        hints.append("这个模型不支持 RTC 引导（例如 ACT）：改用「关闭 RTC（对照）」或「同步」")
    if "cannot open remote connection" in low or "did not answer discovery" in low:
        if s.location == "cloud":
            hints.append("连不上云端：先点「打开隧道」并确认云端服务器已就绪")
        elif s.location == "local_server":
            hints.append("连不上本机推理服务：先点「启动服务器」，等状态变成「就绪」")
        else:
            hints.append("连不上推理服务器：检查地址、端口、服务器是否已就绪")
    if "visual feature mismatch" in low or "observation features differ" in low:
        hints.append("相机名 / 尺寸和模型训练时不一致：在「相机」里改名或用 rename_map 映射")
    if "no such file" in low or "not found" in low and s.checkpoint:
        hints.append(f"找不到检查点：{s.checkpoint}")
    if "unknown policy name" in low or "unregistered" in low:
        hints.append("检查点的策略类型 LeRobot 0.7 不认识（openpi/JAX 格式不能直接加载，见模型检查）")
    if "cuda" in low and ("out of memory" in low or "not available" in low):
        hints.append("显卡显存不够或没有 CUDA：换 cpu，或把大模型放到云端")
    if hints:
        return "；".join(hints) + f"（原始错误：{_last_line(msg)[:300]}）"
    return _last_line(msg)[:500]
