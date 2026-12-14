import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  ArrowLeft,
  ArrowRight,
  Brain,
  Database,
  FlaskConical,
  GitMerge,
  Hand,
  Pause,
  Play,
  Plug,
  PlugZap,
  Rocket,
  Save,
  Square,
  Trash2,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import DualArmViewer from "@/components/platform/DualArmViewer";
import SimScenePanel from "@/components/platform/SimScenePanel";
import { isMujocoSession } from "@/lib/platformApi";
import EstopButton from "@/components/platform/EstopButton";
import StateBanner from "@/components/platform/StateBanner";
import { C, LineChart, Stat } from "@/components/inference/Charts";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import { usePlatform } from "@/hooks/usePlatform";
import { getJobMetricsHistory } from "@/lib/jobsApi";
import {
  MOTORS,
  MOTOR_LABELS,
  platformApi,
  type ModeInfo,
  type Profile,
} from "@/lib/platformApi";
import {
  inferenceApi,
  type InferenceSettings,
  type InferenceTelemetry,
} from "@/lib/inferenceCenterApi";
import {
  DEMO_WAYPOINTS,
  PHASE_META,
  hilApi,
  type DatasetInfo,
  type HilSettings,
  type HilTelemetry,
  type LoopView,
  type Round,
  type Segment,
} from "@/lib/hilApi";
import type { TelemetryM2 } from "@/lib/m2Api";
import { cn } from "@/lib/utils";
import {
  PRECISION_HINT,
  PRECISION_OPTIONS,
  type Precision,
  useTrainingPrecisionPlan,
} from "@/lib/precision";

// ------------------------------------------------------------------ 小部件
const Panel: React.FC<{
  title: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  right?: React.ReactNode;
  testId?: string;
}> = ({ title, children, className, right, testId }) => (
  <section
    className={cn(
      "bg-gray-900 border border-gray-800 rounded-lg p-3",
      className,
    )}
    data-testid={testId}
  >
    <div className="flex items-center justify-between mb-2 gap-2">
      <h3 className="text-sm font-semibold text-gray-200">{title}</h3>
      {right}
    </div>
    {children}
  </section>
);

const NumberInput: React.FC<{
  label: string;
  value: number;
  onChange: (v: number) => void;
  step?: number;
  min?: number;
  max?: number;
  hint?: string;
  disabled?: boolean;
  testId?: string;
}> = ({
  label,
  value,
  onChange,
  step = 1,
  min,
  max,
  hint,
  disabled,
  testId,
}) => {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  return (
    <label className="block text-xs text-gray-400" title={hint}>
      <span className="block mb-0.5">{label}</span>
      <Input
        className="h-8 bg-gray-800 border-gray-700 text-sm"
        type="number"
        step={step}
        min={min}
        max={max}
        value={text}
        disabled={disabled}
        data-testid={testId}
        onChange={(e) => setText(e.target.value)}
        onBlur={() => {
          const v = Number(text);
          if (text !== "" && Number.isFinite(v)) onChange(v);
          else setText(String(value));
        }}
      />
    </label>
  );
};

const fmtS = (s: number | null | undefined) => {
  if (s === null || s === undefined) return "—";
  if (s < 60) return `${s.toFixed(1)} s`;
  const m = Math.floor(s / 60);
  return `${m} 分 ${Math.round(s - m * 60)} 秒`;
};

const shortPath = (p: string | null | undefined) => {
  if (!p) return "—";
  const parts = p.replace(/\\/g, "/").split("/").filter(Boolean);
  const i = parts.lastIndexOf("pretrained_model");
  if (i >= 2) return `${parts[i - 3] ?? ""}/${parts[i - 1]}`.replace(/^\//, "");
  return parts.slice(-1)[0] ?? p;
};

const JOB_STATE: Record<string, string> = {
  running: "训练中",
  done: "完成",
  failed: "失败",
  interrupted: "中断",
};

const BACKEND_LABEL: Record<string, string> = {
  sim: "模拟臂",
  fakebus: "假总线",
  real: "真机",
  mujoco: "MuJoCo 仿真",
};

// ------------------------------------------------------------------ 大状态灯 + 三个大按钮
const PhaseLight: React.FC<{
  hil: HilTelemetry | null;
  platformPaused: boolean;
  loading: string | null;
}> = ({ hil, platformPaused, loading }) => {
  let key = hil ? hil.phase : "none";
  if (hil && platformPaused) key = "hold";
  const meta = PHASE_META[key];
  const title = !hil
    ? "未开始"
    : hil.finished
      ? "已结束"
      : loading
        ? "加载中"
        : meta.label;
  const color = !hil || hil.finished ? "#4b5563" : meta.color;
  return (
    <div className="flex items-center gap-3" data-testid="hil-phase">
      <div
        className={cn(
          "h-14 w-14 rounded-full border-4 border-gray-900 shadow-inner",
          hil && !hil.finished && "animate-[pulse_2s_ease-in-out_infinite]",
        )}
        style={{ background: color, boxShadow: `0 0 24px ${color}88` }}
        aria-hidden
      />
      <div>
        <div
          className="text-2xl font-bold tracking-wide"
          data-testid="hil-phase-label"
        >
          {title}
        </div>
        <div className="text-xs text-gray-400 max-w-[18rem]">
          {!hil
            ? "连接后点「开始接管会话」"
            : hil.finished
              ? hil.finish_reason
              : (loading ?? meta.hint)}
        </div>
      </div>
    </div>
  );
};

// ------------------------------------------------------------------ 时间线
const SEG_COLOR: Record<string, string> = {
  autonomous: PHASE_META.autonomous.color,
  paused: PHASE_META.paused.color,
  correcting: PHASE_META.correcting.color,
  hold: PHASE_META.hold.color,
};

const Timeline: React.FC<{
  segments: Segment[];
  selected: number | null;
  onSelect: (seq: number) => void;
}> = ({ segments, selected, onSelect }) => {
  if (!segments.length)
    return <div className="text-xs text-gray-500 py-4">还没有时间线</div>;
  const total = segments.reduce((a, s) => a + Math.max(s.dur, 0.05), 0);
  let acc = 0;
  return (
    <div data-testid="hil-timeline">
      <div className="flex h-9 w-full overflow-hidden rounded border border-gray-800 bg-gray-950">
        {segments.map((s) => {
          const w = (Math.max(s.dur, 0.05) / total) * 100;
          acc += s.dur;
          return (
            <button
              key={s.seq}
              title={`${PHASE_META[s.kind]?.label ?? s.kind} · ${fmtS(s.dur)}${
                s.episode !== null ? ` · 第 ${s.episode + 1} 条` : ""
              }${s.saved === false ? " · 未保存" : ""}${s.note ? ` · ${s.note}` : ""}`}
              onClick={() => onSelect(s.seq)}
              className={cn(
                "relative h-full border-r border-black/60 transition-opacity hover:opacity-100",
                selected === s.seq
                  ? "opacity-100 ring-2 ring-white ring-inset"
                  : "opacity-80",
              )}
              style={{
                width: `${w}%`,
                background: SEG_COLOR[s.kind] ?? "#555",
              }}
              data-testid={`seg-${s.kind}`}
            >
              {s.kind === "correcting" && s.saved && (
                <Save className="absolute right-0.5 top-0.5 h-3 w-3 text-white/90" />
              )}
              {s.kind === "correcting" && s.saved === false && (
                <Trash2 className="absolute right-0.5 top-0.5 h-3 w-3 text-white/70" />
              )}
            </button>
          );
        })}
      </div>
      <div className="mt-1 flex justify-between text-[10px] text-gray-500 tabular-nums">
        <span>0</span>
        <span>{fmtS(acc)}</span>
      </div>
      <div className="mt-1 flex flex-wrap gap-3 text-[11px] text-gray-400">
        {(["autonomous", "paused", "correcting", "hold"] as const).map((k) => (
          <span key={k} className="flex items-center gap-1">
            <span
              className="inline-block h-2.5 w-2.5 rounded-sm"
              style={{ background: SEG_COLOR[k] }}
            />
            {PHASE_META[k].label}
          </span>
        ))}
        <span className="flex items-center gap-1">
          <Save className="h-3 w-3" /> 已存成一条
        </span>
        <span className="flex items-center gap-1">
          <Trash2 className="h-3 w-3" /> 放弃 / 太短
        </span>
      </div>
    </div>
  );
};

// ------------------------------------------------------------------ 版本关系图
const Node: React.FC<{
  kind: "model" | "data" | "merge" | "train";
  title: string;
  sub?: React.ReactNode;
  active?: boolean;
  testId?: string;
}> = ({ kind, title, sub, active, testId }) => {
  const icon = {
    model: <Brain className="h-3.5 w-3.5" />,
    data: <Database className="h-3.5 w-3.5" />,
    merge: <GitMerge className="h-3.5 w-3.5" />,
    train: <FlaskConical className="h-3.5 w-3.5" />,
  }[kind];
  const border = {
    model: "border-blue-500/60",
    data: "border-gray-600",
    merge: "border-purple-500/60",
    train: "border-orange-500/60",
  }[kind];
  return (
    <div
      className={cn(
        "min-w-[7.5rem] max-w-[11rem] rounded-md border bg-gray-950 px-2 py-1",
        border,
        active && "ring-1 ring-white/50",
      )}
      data-testid={testId}
    >
      <div className="flex items-center gap-1 text-[11px] font-medium text-gray-200">
        {icon}
        <span className="truncate" title={title}>
          {title}
        </span>
      </div>
      {sub && (
        <div className="text-[10px] text-gray-500 leading-tight">{sub}</div>
      )}
    </div>
  );
};

const Arrow = () => <ArrowRight className="h-4 w-4 shrink-0 text-gray-600" />;

const Lineage: React.FC<{ loop: LoopView | null }> = ({ loop }) => {
  if (!loop || !loop.rounds.length)
    return (
      <div className="text-xs text-gray-500">
        还没有记录：开始第一次接管会话后这里会画出版本关系。
      </div>
    );
  return (
    <div className="space-y-2" data-testid="hil-lineage">
      {loop.rounds.map((r, i) => {
        const last = i === loop.rounds.length - 1;
        const tr = r.train;
        const pct =
          tr?.metrics?.current_step && tr?.metrics?.total_steps
            ? Math.round(
                (100 * tr.metrics.current_step) / tr.metrics.total_steps,
              )
            : null;
        return (
          <div
            key={r.index}
            className="flex flex-wrap items-center gap-1.5 border-b border-gray-800 pb-2 last:border-0"
          >
            <span className="w-10 shrink-0 text-[11px] text-gray-400">
              第 {r.index} 轮
            </span>
            <Node
              kind="model"
              title={shortPath(r.checkpoint)}
              sub={r.checkpoint_type ?? ""}
              active={last}
              testId={`node-model-${r.index}`}
            />
            <Arrow />
            <div className="flex flex-col gap-1">
              {r.sessions.length ? (
                r.sessions
                  .slice(-3)
                  .map((s) => (
                    <Node
                      key={s.id}
                      kind="data"
                      title={(s.dataset ?? s.id).replace(/^local\//, "")}
                      sub={`纠正 ${s.stats?.interventions ?? 0} 次 · ${s.stats?.episodes ?? 0} 条`}
                    />
                  ))
              ) : (
                <Node kind="data" title="（还没有接管会话）" />
              )}
              {r.sessions.length > 3 && (
                <span className="text-[10px] text-gray-500">
                  另有 {r.sessions.length - 3} 次会话
                </span>
              )}
            </div>
            <Arrow />
            <Node
              kind="merge"
              title={
                r.merged
                  ? r.merged.repo_id.replace(/^local\//, "")
                  : "（未合并）"
              }
              sub={
                r.merged
                  ? `${r.merged.episodes} 条 · 纠正帧 ${r.merged.intervention_frames}`
                  : undefined
              }
              testId={`node-merge-${r.index}`}
            />
            <Arrow />
            <Node
              kind="train"
              title={tr?.job_id ? `微调 ${tr.steps ?? ""} 步` : "（未微调）"}
              sub={
                tr?.job_id
                  ? `${JOB_STATE[tr.state ?? ""] ?? tr.state ?? ""}${pct !== null ? ` · ${pct}%` : ""}${
                      tr.metrics?.current_loss != null
                        ? ` · loss ${tr.metrics.current_loss.toFixed(3)}`
                        : ""
                    }`
                  : undefined
              }
              testId={`node-train-${r.index}`}
            />
            {r.next_checkpoint && (
              <>
                <Arrow />
                <Node
                  kind="model"
                  title={shortPath(r.next_checkpoint)}
                  sub={`→ 第 ${r.index + 1} 轮`}
                />
              </>
            )}
          </div>
        );
      })}
    </div>
  );
};

// 每轮的干预频率：策略有没有进步
const RoundsChart: React.FC<{ loop: LoopView | null }> = ({ loop }) => {
  const rows = (loop?.rounds ?? []).filter((r) => r.summary.auto_s > 0);
  if (!rows.length) return null;
  const maxV = Math.max(...rows.map((r) => r.summary.per_min ?? 0), 0.1);
  return (
    <div data-testid="rounds-chart">
      <div className="text-[11px] text-gray-400 mb-1">
        每分钟自主运行需要人接管几次（越少越好）· 平均干预间隔
      </div>
      <div className="space-y-1">
        {rows.map((r) => (
          <div key={r.index} className="flex items-center gap-2 text-[11px]">
            <span className="w-10 text-gray-400">第 {r.index} 轮</span>
            <div className="h-3 flex-1 rounded bg-gray-950">
              <div
                className="h-3 rounded"
                style={{
                  width: `${Math.max(2, (100 * (r.summary.per_min ?? 0)) / maxV)}%`,
                  background: C.s1,
                }}
              />
            </div>
            <span className="w-36 text-right tabular-nums text-gray-300">
              {r.summary.per_min ?? 0} 次/分 ·{" "}
              {r.summary.mtbi_s != null ? fmtS(r.summary.mtbi_s) : "无干预"}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
};

// =========================================================================================
const HilLoop: React.FC = () => {
  const navigate = useNavigate();
  const { toast } = useToast();
  const { baseUrl: b, fetchWithHeaders: f } = useApi();
  const { connected, status, telemetry, events } = usePlatform("operator");

  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [selected, setSelected] = useState("sim-default");
  const [modes, setModes] = useState<ModeInfo[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [hs, setHs] = useState<HilSettings | null>(null);
  const [inf, setInf] = useState<InferenceSettings | null>(null);
  const [loop, setLoop] = useState<LoopView | null>(null);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [segSel, setSegSel] = useState<number | null>(null);
  const [segDetail, setSegDetail] = useState<Segment | null>(null);
  const [traceJoint, setTraceJoint] = useState("wrist_flex");
  const [mergeSel, setMergeSel] = useState<string[]>([]);
  const [trainSteps, setTrainSteps] = useState(2000);
  const [trainBatch, setTrainBatch] = useState(8);
  const [trainPrecision, setTrainPrecision] = useState<Precision>("auto");
  const [trainWhere, setTrainWhere] = useState<"local" | "cloud">("local");
  const [lossPts, setLossPts] = useState<[number, number][]>([]);
  const [lastSession, setLastSession] = useState<{
    session_id: string;
    segments: Segment[];
    stats: HilTelemetry["stats"];
    dataset: string | null;
  } | null>(null);
  const [cmds, setCmds] = useState<{
    dagger: { shell: string };
    merge?: string[];
    train?: string;
  } | null>(null);

  const lifecycle = status?.lifecycle ?? "idle";
  const running = lifecycle === "running";
  const mode = status?.control?.mode;
  const platformPaused = status?.control?.phase === "paused";
  const activeProfile =
    status?.profile ?? profiles.find((p) => p.name === selected) ?? null;
  const profileName = status?.profile?.name ?? selected;
  const isSim = activeProfile?.backend !== "real";
  const hilActive =
    running && (mode === "hil" || status?.control?.resume_to === "hil");
  const hil = hilActive
    ? ((telemetry?.extra?.hil as HilTelemetry | undefined) ?? null)
    : null;
  const viewId = hil?.session_id ?? lastSession?.session_id ?? null;
  const infTel = hilActive
    ? ((telemetry?.extra?.inference as InferenceTelemetry | undefined) ?? null)
    : null;
  const loading =
    infTel && infTel.phase === "loading"
      ? `推理加载中：${infTel.message}`
      : infTel?.phase === "failed"
        ? `推理失败：${infTel.error}`
        : null;
  const curRound = loop?.rounds.length
    ? loop.rounds[loop.rounds.length - 1]
    : null;

  const modeLabel = useCallback(
    (m: string) => modes.find((x) => x.name === m)?.label || m,
    [modes],
  );

  const run = useCallback(
    async <T,>(label: string, fn: () => Promise<T>): Promise<T | undefined> => {
      setBusy(label);
      try {
        return await fn();
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        toast({
          title: `${label}失败`,
          description: msg.replace(/^.*failed: /, ""),
          variant: "destructive",
        });
        return undefined;
      } finally {
        setBusy(null);
      }
    },
    [toast],
  );

  // ------------------------------------------------------------------ 加载
  useEffect(() => {
    platformApi
      .profiles(b, f)
      .then((r) => setProfiles(r.profiles))
      .catch(() => {});
    platformApi
      .modes(b, f)
      .then((r) => setModes(r.modes))
      .catch(() => {});
  }, [b, f]);
  useEffect(() => {
    if (status?.profile?.name) setSelected(status.profile.name);
  }, [status?.profile?.name]);
  useEffect(() => {
    if (!profileName) return;
    hilApi
      .settings(b, f, profileName)
      .then(setHs)
      .catch(() => setHs(null));
    inferenceApi
      .settings(b, f, profileName)
      .then((r) => setInf(r.settings))
      .catch(() => setInf(null));
  }, [b, f, profileName]);

  const refreshLoop = useCallback(() => {
    if (!profileName) return;
    hilApi
      .loop(b, f, profileName)
      .then(setLoop)
      .catch(() => {});
  }, [b, f, profileName]);
  const refreshDatasets = useCallback(() => {
    hilApi
      .datasets(b, f)
      .then((r) => setDatasets(r.datasets))
      .catch(() => {});
  }, [b, f]);
  useEffect(() => {
    refreshLoop();
    refreshDatasets();
  }, [refreshLoop, refreshDatasets]);
  // 合并、训练在跑时 2 秒刷新一次；平时 6 秒
  const pipelineBusy =
    loop?.merge_job?.state === "running" ||
    (curRound?.train?.job_id &&
      !["done", "failed", "interrupted"].includes(
        String(curRound.train.state),
      ));
  useEffect(() => {
    const id = setInterval(refreshLoop, pipelineBusy ? 2000 : 6000);
    return () => clearInterval(id);
  }, [refreshLoop, pipelineBusy]);
  // 会话结束（finished）后刷新一次，时间线和版本图里就有了这次会话
  const finished = hil?.finished;
  useEffect(() => {
    if (finished) {
      const t = setTimeout(() => {
        refreshLoop();
        refreshDatasets();
      }, 1500);
      return () => clearTimeout(t);
    }
  }, [finished, refreshLoop, refreshDatasets]);

  useEffect(() => {
    const t = setTimeout(
      () =>
        hilApi
          .command(b, f, profileName)
          .then(setCmds)
          .catch(() => setCmds(null)),
      500,
    );
    return () => clearTimeout(t);
  }, [
    b,
    f,
    profileName,
    hs,
    inf,
    loop?.rounds.length,
    curRound?.merged?.repo_id,
  ]);

  // 默认的合并来源：原示教集 + 到这一轮为止所有接管数据集（DAgger 的数据聚合：
  // 旧轮次的纠正也一起留着，免得新模型忘掉上一轮学会的）
  useEffect(() => {
    if (!curRound || !loop) return;
    const srcs = [
      ...(loop.base_dataset ? [loop.base_dataset] : []),
      ...loop.rounds
        .filter((r) => r.index <= curRound.index)
        .flatMap((r) => r.sessions)
        .filter((s) => s.dataset && (s.stats?.episodes ?? 0) > 0)
        .map((s) => s.dataset as string),
    ];
    setMergeSel(srcs);
  }, [loop?.base_dataset, curRound?.index, curRound?.sessions.length]); // eslint-disable-line react-hooks/exhaustive-deps

  // loss 曲线
  const jobId = curRound?.train?.job_id;
  useEffect(() => {
    if (!jobId) {
      setLossPts([]);
      return;
    }
    let alive = true;
    const tick = () =>
      getJobMetricsHistory(b, f, jobId)
        .then((pts) => {
          if (alive)
            setLossPts(
              pts
                .filter((p) => p.loss != null)
                .map((p) => [p.step, p.loss as number] as [number, number]),
            );
        })
        .catch(() => {});
    tick();
    const id = setInterval(tick, 2500);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [b, f, jobId]);

  // 没有进行中的会话时，载入本配置最近一次会话（退出后时间线不消失）
  useEffect(() => {
    if (hilActive || !profileName) return;
    let alive = true;
    hilApi
      .sessions(b, f, profileName)
      .then((r) => {
        const last = r.sessions[r.sessions.length - 1];
        if (alive && last)
          setLastSession({
            session_id: last.id,
            segments: last.segments,
            stats: last.stats,
            dataset: last.dataset,
          });
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [b, f, hilActive, profileName]);

  // 段详情（带关节轨迹）：会话进行中从控制进程取，结束后从会话记录取
  useEffect(() => {
    if (segSel === null) return;
    let alive = true;
    const load = async () => {
      try {
        if (hilActive && hil && !hil.finished) {
          const r = await hilApi.event(b, f, "trace", { seq: segSel });
          if (alive) setSegDetail(r.result as unknown as Segment);
        } else if (viewId) {
          const r = await hilApi.session(b, f, viewId);
          if (alive)
            setSegDetail(r.segments.find((s) => s.seq === segSel) ?? null);
        }
      } catch {
        /* 段可能还没落盘 */
      }
    };
    load();
    const id = setInterval(load, 2000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [b, f, segSel, hilActive, viewId, hil?.finished]); // eslint-disable-line react-hooks/exhaustive-deps

  // ------------------------------------------------------------------ 操作
  const saveHs = (patch: Partial<HilSettings>) => {
    if (!hs) return;
    const next = { ...hs, ...patch };
    setHs(next);
    hilApi.saveSettings(b, f, profileName, next).catch(() => {});
  };
  const connect = () => run("连接", () => platformApi.start(b, f, selected));
  const disconnect = () => {
    if (
      activeProfile?.backend === "real" &&
      activeProfile.safety.disconnect_torque_off &&
      !window.confirm(
        "断开后从臂会卸力掉下来。请先扶住从臂或让它停在安全姿态，确定断开？",
      )
    )
      return;
    run("断开", () => platformApi.stop(b, f));
  };
  const startSession = async () => {
    if (!hs) return;
    const r = await run("开始接管会话", () =>
      hilApi.start(b, f, profileName, hs),
    );
    if (r) {
      setSegSel(null);
      setSegDetail(null);
      toast({
        title: `第 ${r.round} 轮 · 新会话`,
        description: `数据集 ${r.dataset}`,
      });
      refreshLoop();
    }
  };
  const stopSession = () =>
    run("退出接管", () => hilApi.stop(b, f)).then(() =>
      setTimeout(refreshLoop, 1500),
    );
  const ev = useCallback(
    (name: string, label: string, args: Record<string, unknown> = {}) =>
      run(label, () => hilApi.event(b, f, name, args)),
    [run, b, f],
  );
  const pauseResume = useCallback(
    () => ev("pause_resume", hil?.phase === "autonomous" ? "暂停" : "继续自主"),
    [ev, hil?.phase],
  );
  const correction = useCallback(
    () =>
      ev("correction", hil?.phase === "correcting" ? "结束纠正" : "开始纠正"),
    [ev, hil?.phase],
  );

  // 键盘：空格 = 暂停/继续，Tab = 开始/结束纠正（和 lerobot-rollout 的 DAgger 键位一样）
  useEffect(() => {
    if (!hil || hil.finished) return;
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (
        t &&
        (t.tagName === "INPUT" ||
          t.tagName === "TEXTAREA" ||
          t.isContentEditable)
      )
        return;
      if (e.code === "Space") {
        e.preventDefault();
        if (hil.phase !== "correcting") pauseResume();
      } else if (e.key === "Tab") {
        e.preventDefault();
        if (hil.phase !== "autonomous") correction();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [hil, pauseResume, correction]);

  const hand = (pose: number[] | null, label: string) => {
    const goals = pose
      ? [Object.fromEntries(MOTORS.map((m, i) => [`${m}.pos`, pose[i]]))]
      : [];
    return run(label, () =>
      platformApi.sim(b, f, "leader_hand", 0, { goals, speed: 35 }),
    );
  };
  const handFixFlaw = () => {
    const q = telemetry?.leader;
    if (!q) return;
    const pose = MOTORS.map((m) => (m === "wrist_flex" ? q[m] - 12 : q[m]));
    return hand(pose, "模拟人手");
  };

  const makeFlawed = () =>
    run("生成有缺陷的演示模型", () =>
      hilApi.demoFlawed(b, f, profileName),
    ).then((r) => {
      if (r) {
        toast({
          title: "当前模型换成了「腕俯仰偏 12°」的演示模型",
          description: shortPath(r.checkpoint),
        });
        inferenceApi
          .settings(b, f, profileName)
          .then((x) => setInf(x.settings))
          .catch(() => {});
        refreshLoop();
      }
    });
  const makeDemoBase = () =>
    run("生成演示示教集", () => hilApi.demoDataset(b, f, profileName, 6)).then(
      (r) => {
        if (r) {
          toast({
            title: "原示教集已生成",
            description: `${r.repo_id} · ${r.episodes} 条 · ${r.seconds} s`,
          });
          refreshDatasets();
          refreshLoop();
        }
      },
    );
  const doMerge = () =>
    curRound &&
    run("合并", () =>
      hilApi.merge(b, f, profileName, curRound.index, mergeSel),
    ).then(() => {
      refreshLoop();
      setTimeout(refreshDatasets, 3000);
    });
  const trainPlan = useTrainingPrecisionPlan(
    b,
    f,
    curRound?.checkpoint_type,
    trainPrecision,
    trainWhere === "cloud" ? "ssh_cloud" : "local",
  );
  const doTrain = () =>
    curRound &&
    run("开始微调", () =>
      hilApi.train(b, f, {
        profile: profileName,
        round: curRound.index,
        steps: trainSteps,
        batch_size: trainBatch,
        num_workers: 2,
        device: null,
        precision: trainPrecision,
        where: trainWhere,
      }),
    ).then(refreshLoop);
  const doDeploy = () =>
    curRound &&
    run("部署新模型", () =>
      hilApi.deploy(b, f, profileName, curRound.index),
    ).then((r) => {
      if (r) {
        toast({
          title: `已部署，开始第 ${r.round} 轮`,
          description: shortPath(r.checkpoint),
        });
        inferenceApi
          .settings(b, f, profileName)
          .then((x) => setInf(x.settings))
          .catch(() => {});
        refreshLoop();
      }
    });

  // ------------------------------------------------------------------ 派生
  // 会话结束、退出后仍显示最近一次会话的时间线和计数
  const view = hil
    ? {
        session_id: hil.session_id,
        segments: hil.segments,
        stats: hil.stats,
        dataset: hil.recorder?.repo_id ?? null,
      }
    : lastSession;
  const st = view?.stats;
  const segs = view?.segments ?? [];
  const align = hil?.align;
  const canCorrectStart =
    !!hil &&
    !hil.finished &&
    hil.phase === "paused" &&
    !!align?.ok &&
    !platformPaused;
  const traceSeries = useMemo(() => {
    const tr = segDetail?.trace;
    if (!tr) return [];
    const j = MOTORS.indexOf(traceJoint as (typeof MOTORS)[number]);
    const fl = tr.t
      .map((t, i) => [t, tr.follower[i]?.[j]] as [number, number | undefined])
      .filter((p) => p[1] !== undefined) as [number, number][];
    const ld = tr.t
      .map((t, i) => [t, tr.leader[i]?.[j]] as [number, number | undefined])
      .filter((p) => p[1] !== undefined) as [number, number][];
    return [
      { name: "从臂", color: C.s1, points: fl },
      { name: "主臂", color: C.s2, dash: "4 3", points: ld },
    ];
  }, [segDetail, traceJoint]);
  const baseOptions = datasets.filter((d) => !d.has_intervention);
  const hilOptions = datasets.filter((d) => d.has_intervention);
  const trainDone =
    !!curRound?.train?.checkpoints?.length &&
    String(curRound?.train?.state) === "done";
  const trainPct =
    curRound?.train?.metrics?.current_step && curRound.train.metrics.total_steps
      ? Math.min(
          100,
          (100 * curRound.train.metrics.current_step) /
            curRound.train.metrics.total_steps,
        )
      : 0;
  const lastEvents = events.slice(-8).reverse();

  // ------------------------------------------------------------------ 页面
  return (
    <div className="min-h-screen bg-black text-white flex flex-col">
      <header className="sticky top-0 z-30 border-b border-gray-800 bg-black/95 px-4 py-2 flex items-center gap-4">
        <Button
          variant="ghost"
          size="icon"
          onClick={() => navigate("/")}
          className="text-gray-400 hover:text-white hover:bg-gray-800"
        >
          <ArrowLeft className="h-5 w-5" />
        </Button>
        <div className="text-sm text-gray-400 hidden md:block">
          接管续训 <span className="text-gray-600">· M4 DAgger</span>
        </div>
        <div className="flex-1 min-w-0">
          <StateBanner status={status} modeLabel={modeLabel} />
        </div>
        <div className="flex flex-col items-end text-xs text-gray-400">
          <span className={cn(connected ? "text-green-400" : "text-red-400")}>
            {connected ? "● 已连上服务器" : "● 未连上服务器"}
          </span>
          <Link
            to="/inference-center"
            className="text-blue-400 hover:underline"
          >
            推理中心 →
          </Link>
        </div>
        <EstopButton size="lg" />
      </header>

      {/* 状态灯 + 三个大按钮 */}
      <div className="border-b border-gray-800 bg-gray-950 px-4 py-3 flex flex-wrap items-center gap-4">
        <PhaseLight
          hil={hil}
          platformPaused={!!platformPaused}
          loading={loading}
        />
        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="lg"
            className={cn(
              "h-14 min-w-[10rem] text-lg",
              hil?.phase === "autonomous"
                ? "bg-yellow-500 hover:bg-yellow-400 text-black"
                : "bg-green-700 hover:bg-green-600",
            )}
            disabled={
              !hil ||
              hil.finished ||
              hil.phase === "correcting" ||
              !!busy ||
              !!platformPaused
            }
            onClick={pauseResume}
            data-testid="btn-pause-resume"
          >
            {hil?.phase === "autonomous" ? (
              <Pause className="mr-2 h-5 w-5" />
            ) : (
              <Play className="mr-2 h-5 w-5" />
            )}
            {hil?.phase === "autonomous" ? "暂停" : "继续自主"}
            <kbd className="ml-2 rounded bg-black/30 px-1 text-xs">空格</kbd>
          </Button>
          <Button
            size="lg"
            className={cn(
              "h-14 min-w-[11rem] text-lg",
              hil?.phase === "correcting"
                ? "bg-gray-200 text-black hover:bg-white"
                : "bg-red-700 hover:bg-red-600",
            )}
            disabled={
              !hil ||
              hil.finished ||
              !!busy ||
              (hil.phase !== "correcting" && !canCorrectStart)
            }
            onClick={correction}
            data-testid="btn-correction"
            title={
              hil?.phase === "paused" && align && !align.ok
                ? `主臂还在对齐：${MOTOR_LABELS[align.joint] ?? align.joint} 差 ${align.err.toFixed(1)}`
                : undefined
            }
          >
            <Hand className="mr-2 h-5 w-5" />
            {hil?.phase === "correcting" ? "结束纠正" : "开始纠正"}
            <kbd className="ml-2 rounded bg-black/30 px-1 text-xs">Tab</kbd>
          </Button>
          <Button
            size="lg"
            variant="outline"
            className="h-14 border-gray-600 bg-gray-900 text-gray-100 hover:bg-gray-800"
            disabled={!hil || hil.finished || !!busy}
            onClick={() => ev("finish", "结束会话")}
            data-testid="btn-finish"
          >
            <Square className="mr-2 h-4 w-4" /> 结束会话
          </Button>
          <div className="flex flex-col gap-1">
            <Button
              size="sm"
              variant="ghost"
              className="h-6 text-xs text-gray-300 hover:bg-gray-800"
              disabled={
                !hil ||
                hil.finished ||
                (hil.settings.record_mode === "corrections" &&
                  hil.phase !== "correcting")
              }
              onClick={() => ev("discard", "放弃")}
              data-testid="btn-discard"
            >
              <Trash2 className="mr-1 h-3 w-3" />
              {hil?.settings.record_mode === "all"
                ? "放弃当前这一条"
                : "放弃这段纠正"}
            </Button>
            {hil?.settings.record_mode === "all" && (
              <Button
                size="sm"
                variant="ghost"
                className="h-6 text-xs text-gray-300 hover:bg-gray-800"
                disabled={hil.finished || hil.phase === "correcting"}
                onClick={() => ev("save_episode", "保存本条")}
                data-testid="btn-save-episode"
              >
                <Save className="mr-1 h-3 w-3" /> 保存本条并开新一条
              </Button>
            )}
          </div>
        </div>
        {/* 对齐提示 */}
        <div className="min-w-[14rem] text-sm" data-testid="hil-align">
          {hil?.phase === "paused" && align && (
            <div
              className={cn(
                "rounded px-2 py-1",
                align.ok
                  ? "bg-green-900/50 text-green-200"
                  : "bg-yellow-900/40 text-yellow-200",
              )}
            >
              {align.ok
                ? `主臂已对齐（最大差 ${align.err.toFixed(1)}），可以开始纠正`
                : `主臂对齐中：${MOTOR_LABELS[align.joint] ?? align.joint} 还差 ${align.err.toFixed(1)}（要 < ${align.tolerance}）`}
            </div>
          )}
          {hil?.phase === "correcting" && (
            <div className="rounded bg-red-900/50 px-2 py-1 text-red-200">
              纠正中 {fmtS(hil.correction_elapsed_s)} · 已录{" "}
              {hil.recorder?.buffer ?? 0} 帧
            </div>
          )}
          {platformPaused && hilActive && (
            <div className="rounded bg-gray-800 px-2 py-1 text-gray-200">
              平台已暂停（顶栏）：点顶栏「继续」后回到「暂停」并重新对齐主臂
            </div>
          )}
        </div>
      </div>

      <div className="flex-1 grid grid-cols-1 xl:grid-cols-[19rem_minmax(0,1fr)_26rem] gap-3 p-3">
        {/* ===================== 左栏：设置 ===================== */}
        <div className="space-y-3">
          <Panel title="① 连接">
            <div className="flex gap-2">
              <Select
                value={selected}
                onValueChange={setSelected}
                disabled={running}
              >
                <SelectTrigger
                  className="h-8 bg-gray-800 border-gray-700 text-sm"
                  data-testid="profile-select"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {profiles.map((p) => (
                    <SelectItem key={p.name} value={p.name}>
                      {p.name}（{BACKEND_LABEL[p.backend] ?? p.backend}）
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              {running ? (
                <Button
                  size="sm"
                  variant="outline"
                  className="h-8 border-gray-600 bg-gray-900"
                  onClick={disconnect}
                  disabled={!!busy}
                >
                  <PlugZap className="mr-1 h-4 w-4" /> 断开
                </Button>
              ) : (
                <Button
                  size="sm"
                  className="h-8 bg-blue-600 hover:bg-blue-500"
                  onClick={connect}
                  disabled={!!busy || lifecycle !== "idle"}
                  data-testid="btn-connect"
                >
                  <Plug className="mr-1 h-4 w-4" /> 连接
                </Button>
              )}
            </div>
            {activeProfile && !activeProfile.leader && (
              <div className="mt-1 text-xs text-red-300">
                这个档案没有主臂，不能接管
              </div>
            )}
          </Panel>

          <Panel
            title="② 模型（推理设置）"
            right={
              <Link
                to="/inference-center"
                className="text-xs text-blue-400 hover:underline"
              >
                去推理中心改
              </Link>
            }
          >
            {inf ? (
              <div className="space-y-1 text-xs text-gray-300">
                <div>
                  模型：
                  <span className="text-gray-100" title={inf.checkpoint}>
                    {shortPath(inf.checkpoint)}
                  </span>
                </div>
                <div>
                  在哪跑：
                  {
                    {
                      local: "本机",
                      local_server: "本机服务",
                      cloud: "云端 AutoDL",
                      lan: "局域网",
                    }[inf.location]
                  }{" "}
                  · 怎么跑：
                  {inf.location === "local" || inf.location === "local_server"
                    ? inf.engine === "sync"
                      ? "同步"
                      : inf.rtc.enabled
                        ? "RTC"
                        : "异步不引导"
                    : inf.remote.mode}
                </div>
                <div>任务：{inf.task || "（空）"}</div>
                <div>
                  相机：
                  {inf.cameras
                    .map((c) => `${c.name} ${c.width}×${c.height}`)
                    .join("、") || "（没有，不能录）"}
                </div>
                {curRound && (
                  <div className="text-gray-500">
                    当前是第 {curRound.index} 轮
                  </div>
                )}
              </div>
            ) : (
              <div className="text-xs text-gray-500">读不到推理设置</div>
            )}
            {isSim && (
              <Button
                size="sm"
                variant="outline"
                className="mt-2 h-7 w-full border-gray-700 bg-gray-950 text-xs"
                onClick={makeFlawed}
                disabled={!!busy || hilActive}
                data-testid="btn-flawed"
                title="模拟臂演示：生成一个每个动作的腕俯仰都偏 12° 的演示模型，并设为当前模型。接管纠正、合并、微调后，这个偏差会被学掉。"
              >
                <FlaskConical className="mr-1 h-3.5 w-3.5" />{" "}
                用「有缺陷」的演示模型（腕俯仰偏 12°）
              </Button>
            )}
          </Panel>

          <Panel title="③ 录制">
            {hs ? (
              <div className="space-y-2">
                <div className="grid grid-cols-2 gap-1">
                  {(
                    [
                      [
                        "corrections",
                        "只录纠正段",
                        "LeRobot 默认：每段人工纠正存成一条 episode",
                      ],
                      [
                        "all",
                        "全程录",
                        "自主段和纠正段都录，用 intervention 列区分（record_autonomous=true）",
                      ],
                    ] as const
                  ).map(([k, label, hint]) => (
                    <button
                      key={k}
                      title={hint}
                      disabled={hilActive}
                      onClick={() => saveHs({ record_mode: k })}
                      className={cn(
                        "rounded border px-2 py-1 text-xs",
                        hs.record_mode === k
                          ? "border-blue-500 bg-blue-900/40 text-white"
                          : "border-gray-700 bg-gray-950 text-gray-400",
                      )}
                      data-testid={`record-${k}`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <NumberInput
                    label="目标条数"
                    value={hs.num_episodes}
                    min={1}
                    max={500}
                    disabled={hilActive}
                    onChange={(v) => saveHs({ num_episodes: Math.round(v) })}
                    hint="录满就自动结束会话"
                  />
                  <NumberInput
                    label="对齐容差（度）"
                    value={hs.align_tolerance_deg}
                    step={0.5}
                    min={0.5}
                    max={30}
                    disabled={hilActive}
                    onChange={(v) => saveHs({ align_tolerance_deg: v })}
                    hint="主臂和从臂每个关节都差得比它小，才允许开始纠正"
                  />
                  {hs.record_mode === "all" && (
                    <NumberInput
                      label="每条最长（秒）"
                      value={hs.episode_time_s}
                      min={5}
                      max={1800}
                      disabled={hilActive}
                      onChange={(v) => saveHs({ episode_time_s: v })}
                    />
                  )}
                  <NumberInput
                    label="纠正最短（秒）"
                    value={hs.min_correction_s}
                    step={0.1}
                    min={0}
                    max={10}
                    disabled={hilActive}
                    onChange={(v) => saveHs({ min_correction_s: v })}
                    hint="比它短的纠正当误触，不存"
                  />
                </div>
                {!hilActive ? (
                  <Button
                    className="h-10 w-full bg-emerald-700 hover:bg-emerald-600"
                    disabled={!running || !!busy || !activeProfile?.leader}
                    onClick={startSession}
                    data-testid="btn-start-session"
                  >
                    <Play className="mr-1 h-4 w-4" /> 开始接管会话
                  </Button>
                ) : (
                  <Button
                    variant="outline"
                    className="h-9 w-full border-gray-600 bg-gray-900"
                    disabled={!!busy}
                    onClick={stopSession}
                    data-testid="btn-exit"
                  >
                    {hil?.finished
                      ? "关闭会话（回到保持）"
                      : "退出接管（存好已录的，回到保持）"}
                  </Button>
                )}
                {hil?.recorder && (
                  <div
                    className="text-[11px] text-gray-400 break-all"
                    data-testid="hil-dataset"
                  >
                    数据集：{hil.recorder.repo_id}
                    {hil.recorder.error && (
                      <div className="text-red-300">
                        写盘出错：{hil.recorder.error}
                      </div>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div className="text-xs text-gray-500">读不到录制设置</div>
            )}
          </Panel>

          {isSim && hilActive && activeProfile?.leader && (
            <Panel title="④ 模拟人手（只在模拟臂上）" testId="sim-hand">
              <div className="text-[11px] text-gray-400 mb-2">
                真机上是你用手拉主臂。模拟臂上用这些按钮让"手"把主臂拉到某个位置（只在纠正、主臂卸力时会动）。
              </div>
              <Button
                size="sm"
                className="mb-2 h-7 w-full bg-gray-700 text-xs hover:bg-gray-600"
                disabled={hil?.phase !== "correcting"}
                onClick={handFixFlaw}
                data-testid="hand-fix"
              >
                把腕俯仰往回拉 12°（修正演示缺陷）
              </Button>
              <div className="grid grid-cols-3 gap-1">
                {DEMO_WAYPOINTS.map((w) => (
                  <Button
                    key={w.key}
                    size="sm"
                    variant="outline"
                    className="h-7 border-gray-700 bg-gray-950 text-[11px]"
                    disabled={hil?.phase !== "correcting"}
                    onClick={() => hand(w.pose, "模拟人手")}
                  >
                    {w.label}
                  </Button>
                ))}
                <Button
                  size="sm"
                  variant="outline"
                  className="h-7 border-gray-700 bg-gray-950 text-[11px]"
                  onClick={() => hand(null, "模拟人手")}
                >
                  松手
                </Button>
              </div>
            </Panel>
          )}
        </div>

        {/* ===================== 中栏：三维 + 时间线 + 计数 ===================== */}
        <div className="space-y-3 min-w-0">
          <div
            className="grid grid-cols-2 md:grid-cols-3 2xl:grid-cols-6 gap-2"
            data-testid="hil-stats"
          >
            <Stat
              label="干预次数"
              value={st?.interventions ?? "—"}
              sub={st ? `放弃 ${st.discarded}` : undefined}
              testId="stat-interventions"
            />
            <Stat label="纠正总时长" value={fmtS(st?.correction_s)} />
            <Stat
              label="平均干预间隔"
              value={
                st ? (st.mtbi_s != null ? fmtS(st.mtbi_s) : "无干预") : "—"
              }
              sub="策略平均能自主跑多久"
              title="自主运行总时长 ÷ 干预次数：越长说明策略越可靠"
            />
            <Stat
              label="自主占比"
              value={
                st?.autonomy != null
                  ? `${(st.autonomy * 100).toFixed(0)}%`
                  : "—"
              }
            />
            <Stat
              label="已存条数"
              value={
                hil
                  ? `${hil.recorder?.episodes ?? 0} / ${hil.settings.num_episodes}`
                  : st
                    ? `${st.episodes ?? 0}`
                    : "—"
              }
              sub={
                hil?.recorder
                  ? `${hil.recorder.frames} 帧${hil.recorder.backlog > 5 ? ` · 写盘排队 ${hil.recorder.backlog}` : ""}`
                  : undefined
              }
              status={
                hil?.recorder?.error
                  ? "bad"
                  : hil?.recorder?.dropped
                    ? "warn"
                    : null
              }
              testId="stat-episodes"
            />
            <Stat
              label="推理"
              value={
                infTel
                  ? infTel.phase === "ready"
                    ? "就绪"
                    : infTel.phase === "loading"
                      ? "加载中"
                      : infTel.phase
                  : "—"
              }
              sub={
                infTel?.latency ? `P50 ${infTel.latency.p50_ms} ms` : undefined
              }
              status={infTel?.phase === "failed" ? "bad" : null}
            />
          </div>

          {isMujocoSession(status) && (
            <SimScenePanel status={status} telemetry={telemetry} compact />
          )}
          <div className="h-[22rem] rounded-lg border border-gray-800 overflow-hidden bg-gray-950">
            <DualArmViewer
              telemetry={telemetry as TelemetryM2 | null}
              running={running}
            />
          </div>

          <Panel
            title="时间线（点一段看它的关节曲线）"
            right={
              view && (
                <span className="text-xs text-gray-500">
                  {hil ? "" : "上一次 · "}会话 {view.session_id}
                </span>
              )
            }
          >
            <Timeline segments={segs} selected={segSel} onSelect={setSegSel} />
            {segSel !== null && (
              <div
                className="mt-3 border-t border-gray-800 pt-2"
                data-testid="seg-detail"
              >
                <div className="mb-1 flex flex-wrap items-center gap-2 text-xs text-gray-300">
                  <span>
                    第 {segSel} 段 ·{" "}
                    {PHASE_META[segDetail?.kind ?? "paused"]?.label} ·{" "}
                    {fmtS(segDetail?.dur)}
                    {segDetail?.episode != null &&
                      ` · 存为第 ${segDetail.episode + 1} 条`}
                  </span>
                  <Select value={traceJoint} onValueChange={setTraceJoint}>
                    <SelectTrigger className="h-7 w-28 bg-gray-800 border-gray-700 text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {MOTORS.map((m) => (
                        <SelectItem key={m} value={m}>
                          {MOTOR_LABELS[m]}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  {segDetail?.episode != null && view?.dataset && (
                    <Link
                      className="text-blue-400 hover:underline"
                      to={`/edit-dataset?dataset=${encodeURIComponent(view.dataset)}&episode=${segDetail.episode}`}
                    >
                      在数据集里回看画面 →
                    </Link>
                  )}
                </div>
                <LineChart
                  series={traceSeries}
                  height={130}
                  yUnit="°"
                  xLabel={(x) => `${x.toFixed(0)} s`}
                  empty="这一段还没有轨迹"
                />
              </div>
            )}
          </Panel>

          <Panel title="事件">
            <div className="max-h-40 overflow-auto space-y-0.5 text-xs">
              {lastEvents.map((e) => (
                <div
                  key={e.seq}
                  className={cn(
                    e.level === "error"
                      ? "text-red-300"
                      : e.level === "warn"
                        ? "text-yellow-200"
                        : "text-gray-300",
                  )}
                >
                  <span className="text-gray-600 tabular-nums">
                    {new Date(e.t * 1000).toLocaleTimeString()}{" "}
                  </span>
                  {e.msg}
                </div>
              ))}
            </div>
          </Panel>
        </div>

        {/* ===================== 右栏：续训流水线 ===================== */}
        <div className="space-y-3">
          <Panel title="续训：数据和模型的版本关系" testId="panel-lineage">
            <Lineage loop={loop} />
            <div className="mt-3">
              <RoundsChart loop={loop} />
            </div>
          </Panel>

          <Panel
            title={`第 ${curRound?.index ?? "—"} 轮：合并 → 微调 → 部署`}
            testId="panel-pipeline"
          >
            {/* 1. 原示教集 */}
            <div className="space-y-1">
              <div className="text-xs font-medium text-gray-300">
                1. 原示教集（训练当前模型用的那份）
              </div>
              <div className="flex gap-1">
                <Select
                  value={loop?.base_dataset ?? "__none"}
                  onValueChange={(v) =>
                    run("设原示教集", () =>
                      hilApi.setBase(
                        b,
                        f,
                        profileName,
                        v === "__none" ? null : v,
                      ),
                    ).then(refreshLoop)
                  }
                >
                  <SelectTrigger
                    className="h-8 bg-gray-800 border-gray-700 text-xs"
                    data-testid="base-select"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="__none">
                      （不选：只用接管数据）
                    </SelectItem>
                    {baseOptions.map((d) => (
                      <SelectItem key={d.repo_id} value={d.repo_id}>
                        {d.repo_id}（{d.episodes} 条）
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                {isSim && (
                  <Button
                    size="sm"
                    variant="outline"
                    className="h-8 shrink-0 border-gray-700 bg-gray-950 text-xs"
                    onClick={makeDemoBase}
                    disabled={!!busy}
                    data-testid="btn-demo-base"
                    title="模拟臂：按演示策略的标准路线生成 6 条示教"
                  >
                    生成演示示教集
                  </Button>
                )}
              </div>
            </div>

            {/* 2. 合并 */}
            <div className="mt-3 space-y-1">
              <div className="text-xs font-medium text-gray-300">
                2. 合并（接管数据去掉 intervention 列后并入）
              </div>
              <div className="max-h-32 overflow-auto rounded border border-gray-800 bg-gray-950 p-1 text-[11px]">
                {[
                  ...baseOptions.filter(
                    (d) => d.repo_id === loop?.base_dataset,
                  ),
                  ...hilOptions,
                ].map((d) => (
                  <label
                    key={d.repo_id}
                    className="flex items-center gap-1 py-0.5 text-gray-300"
                  >
                    <input
                      type="checkbox"
                      checked={mergeSel.includes(d.repo_id)}
                      onChange={(e) =>
                        setMergeSel((prev) =>
                          e.target.checked
                            ? [...prev, d.repo_id]
                            : prev.filter((x) => x !== d.repo_id),
                        )
                      }
                    />
                    <span
                      className={cn(
                        d.has_intervention ? "text-gray-300" : "text-blue-300",
                      )}
                    >
                      {d.repo_id.replace(/^local\//, "")}
                    </span>
                    <span className="text-gray-500">
                      {d.episodes} 条{d.has_intervention ? "" : " · 原示教"}
                    </span>
                  </label>
                ))}
                {!hilOptions.length && (
                  <div className="text-gray-500">还没有接管数据集</div>
                )}
              </div>
              <Button
                size="sm"
                className="h-8 w-full bg-purple-700 hover:bg-purple-600"
                disabled={
                  !curRound ||
                  mergeSel.length < 2 ||
                  !!busy ||
                  loop?.merge_job?.state === "running"
                }
                onClick={doMerge}
                data-testid="btn-merge"
              >
                <GitMerge className="mr-1 h-4 w-4" /> 合并 {mergeSel.length}{" "}
                个数据集
              </Button>
              {loop?.merge_job && loop.merge_job.round === curRound?.index && (
                <div
                  className="rounded bg-gray-950 p-1 text-[11px] text-gray-400"
                  data-testid="merge-steps"
                >
                  {loop.merge_job.steps.map((s, i) => (
                    <div key={i}>
                      <span className="text-gray-600">{s.t}s </span>
                      {s.msg}
                    </div>
                  ))}
                </div>
              )}
              {curRound?.merged && (
                <div className="text-[11px] text-green-300">
                  已合并：{curRound.merged.repo_id}（{curRound.merged.episodes}{" "}
                  条，{curRound.merged.frames} 帧，其中纠正帧{" "}
                  {curRound.merged.intervention_frames}）
                </div>
              )}
            </div>

            {/* 3. 微调 */}
            <div className="mt-3 space-y-1">
              <div className="text-xs font-medium text-gray-300">
                3. 从当前模型微调（--policy.path）
              </div>
              <div className="grid grid-cols-2 gap-2">
                <NumberInput
                  label="步数"
                  value={trainSteps}
                  min={1}
                  onChange={(v) => setTrainSteps(Math.round(v))}
                  testId="train-steps"
                />
                <NumberInput
                  label="batch"
                  value={trainBatch}
                  min={1}
                  onChange={(v) => setTrainBatch(Math.round(v))}
                />
              </div>
              <label className="block text-[11px] text-gray-400" title={PRECISION_HINT}>
                <span className="block mb-0.5">精度</span>
                <Select
                  value={trainPrecision}
                  onValueChange={(v) => setTrainPrecision(v as Precision)}
                >
                  <SelectTrigger
                    className="h-8 bg-gray-800 border-gray-700 text-xs"
                    data-testid="hil-train-precision"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {PRECISION_OPTIONS.map((o) => (
                      <SelectItem key={o.value} value={o.value}>
                        {o.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </label>
              {trainPlan && trainPrecision !== "auto" && (
                <div className="text-[11px]" data-testid="hil-precision-plan">
                  <div className="text-gray-400">
                    {curRound?.checkpoint_type}：{trainPlan.effective}
                  </div>
                  {trainPlan.warning && (
                    <div className="text-yellow-300">⚠ {trainPlan.warning}</div>
                  )}
                </div>
              )}
              <div className="flex items-center gap-1 text-[11px]" data-testid="train-where">
                <span className="text-gray-400 mr-1">在哪训：</span>
                {(["local", "cloud"] as const).map((w) => (
                  <button
                    key={w}
                    type="button"
                    onClick={() => setTrainWhere(w)}
                    className={`rounded px-2 py-0.5 border ${
                      trainWhere === w
                        ? "border-orange-500 bg-orange-900/40 text-orange-200"
                        : "border-gray-700 text-gray-400 hover:text-gray-200"
                    }`}
                    data-testid={`train-where-${w}`}
                  >
                    {w === "local" ? "本机" : "云端（SSH）"}
                  </button>
                ))}
              </div>
              {trainWhere === "cloud" && (
                <div className="text-[11px] text-gray-500" data-testid="train-where-hint">
                  {inf?.ssh?.host
                    ? `用推理中心「云端」那台机器：${inf.ssh.user}@${inf.ssh.host}:${inf.ssh.port}。合并好的数据集和当前模型会传上去；${
                        inf.location === "cloud"
                          ? "推理也在云端，训完直接用云端检查点，不取回"
                          : "推理在本机，训完自动取回最后一个检查点"
                      }。`
                    : "还没填云端：先到推理中心「云端」里填 SSH 主机、激活命令和工作目录。"}
                </div>
              )}
              <Button
                size="sm"
                className="h-8 w-full bg-orange-700 hover:bg-orange-600"
                disabled={
                  !curRound?.merged ||
                  !!busy ||
                  (trainWhere === "cloud" && !inf?.ssh?.host) ||
                  (!!curRound?.train?.job_id &&
                    !["done", "failed", "interrupted"].includes(
                      String(curRound.train.state),
                    ))
                }
                onClick={doTrain}
                data-testid="btn-train"
              >
                <FlaskConical className="mr-1 h-4 w-4" /> 开始微调
              </Button>
              {curRound?.train?.job_id && (
                <div className="space-y-1" data-testid="train-progress">
                  <div className="flex items-center justify-between text-[11px] text-gray-400">
                    <span>
                      {JOB_STATE[curRound.train.state ?? ""] ??
                        curRound.train.state}{" "}
                      · {curRound.train.metrics?.current_step ?? 0}/
                      {curRound.train.metrics?.total_steps ??
                        curRound.train.steps}{" "}
                      步
                      {curRound.train.metrics?.eta_seconds != null &&
                        ` · 剩 ${fmtS(curRound.train.metrics.eta_seconds)}`}
                    </span>
                    <Link
                      to={`/training/${curRound.train.job_id}`}
                      className="text-blue-400 hover:underline"
                    >
                      训练详情 →
                    </Link>
                  </div>
                  <div className="h-1.5 rounded bg-gray-800">
                    <div
                      className="h-1.5 rounded bg-orange-500"
                      style={{ width: `${trainPct}%` }}
                    />
                  </div>
                  <LineChart
                    series={[{ name: "loss", color: C.s2, points: lossPts }]}
                    height={110}
                    xLabel={(x) => `${x.toFixed(0)}`}
                    empty="等第一条 loss 日志"
                    testId="loss-chart"
                  />
                </div>
              )}
            </div>

            {/* 4. 部署 */}
            <div className="mt-3 space-y-1">
              <div className="text-xs font-medium text-gray-300">
                4. 部署新模型，开下一轮
              </div>
              <Button
                size="sm"
                className="h-9 w-full bg-blue-700 hover:bg-blue-600"
                disabled={!trainDone || !!busy || hilActive}
                onClick={doDeploy}
                data-testid="btn-deploy"
                title={hilActive ? "先退出接管会话" : undefined}
              >
                <Rocket className="mr-1 h-4 w-4" /> 部署{" "}
                {trainDone
                  ? shortPath(
                      (() => {
                        const last = curRound?.train?.checkpoints?.slice(-1)[0];
                        return last?.source === "ssh" || inf?.location === "cloud"
                          ? last?.remote_path ?? last?.ref
                          : last?.ref;
                      })(),
                    )
                  : ""}
              </Button>
              <div className="text-[11px] text-gray-500">
                部署后回到上面「开始接管会话」，再跑一轮，比较两轮的干预频率。
              </div>
            </div>
          </Panel>

          <Panel title="等价命令（对照学习 / 脱离平台复现）">
            {cmds ? (
              <div className="space-y-2 text-[10px]">
                <div>
                  <div className="text-gray-400 mb-0.5">接管会话</div>
                  <pre className="max-h-28 overflow-auto whitespace-pre-wrap break-all rounded bg-black p-1.5 text-gray-300">
                    {cmds.dagger.shell}
                  </pre>
                </div>
                {cmds.merge && (
                  <div>
                    <div className="text-gray-400 mb-0.5">合并</div>
                    <pre className="max-h-28 overflow-auto whitespace-pre-wrap break-all rounded bg-black p-1.5 text-gray-300">
                      {cmds.merge.join("\n\n")}
                    </pre>
                  </div>
                )}
                {cmds.train && (
                  <div>
                    <div className="text-gray-400 mb-0.5">微调</div>
                    <pre className="max-h-28 overflow-auto whitespace-pre-wrap break-all rounded bg-black p-1.5 text-gray-300">
                      {cmds.train}
                    </pre>
                  </div>
                )}
              </div>
            ) : (
              <div className="text-xs text-gray-500">—</div>
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
};

export default HilLoop;
