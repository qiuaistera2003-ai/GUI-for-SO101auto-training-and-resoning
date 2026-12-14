import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useNavigate } from "react-router-dom";
import {
  ArrowLeft,
  Cloud,
  Copy,
  Cpu,
  FlaskConical,
  Gauge,
  Laptop,
  Network,
  Pause,
  Play,
  Plug,
  PlugZap,
  RefreshCw,
  RotateCcw,
  Server,
  ShieldAlert,
  Square,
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
import UrdfViewer from "@/components/UrdfViewer";
import EstopButton, { useEstop } from "@/components/platform/EstopButton";
import StateBanner from "@/components/platform/StateBanner";
import {
  C,
  FeasibilityChart,
  LineChart,
  Stat,
} from "@/components/inference/Charts";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import { usePlatform } from "@/hooks/usePlatform";
import {
  MOTORS,
  MOTOR_LABELS,
  platformApi,
  type ModeInfo,
  type Profile,
} from "@/lib/platformApi";
import {
  inferenceApi,
  runStyleOf,
  withRunStyle,
  type CheckpointInfo,
  type CommandInfo,
  type InferenceSettings,
  type InferenceTelemetry,
  type Location,
  type ManagedStatus,
  type Preset,
  type ProbeResult,
  type RemoteStatus,
  type RunStyle,
  type SSHResult,
} from "@/lib/inferenceCenterApi";
import { cn } from "@/lib/utils";
import {
  PRECISION_HINT,
  PRECISION_OPTIONS,
  type Precision,
} from "@/lib/precision";
import SimScenePanel from "@/components/platform/SimScenePanel";
import { isMujocoSession } from "@/lib/platformApi";

const BACKEND_LABEL: Record<string, string> = {
  sim: "模拟臂",
  fakebus: "假总线",
  real: "真机",
  mujoco: "MuJoCo 仿真",
};

const LOCATIONS: {
  key: Location;
  label: string;
  icon: React.ReactNode;
  hint: string;
}[] = [
  {
    key: "local",
    label: "本机",
    icon: <Laptop className="h-4 w-4" />,
    hint: "模型加载进控制进程，用这台电脑的显卡（Windows 上是 4060）。ACT / SmolVLA 这类小模型首选",
  },
  {
    key: "local_server",
    label: "本机服务",
    icon: <Server className="h-4 w-4" />,
    hint: "在这台电脑上另起一个推理服务进程，走远程推理协议连它。服务崩了不影响控制；也用来先验证远程链路",
  },
  {
    key: "cloud",
    label: "云端 AutoDL",
    icon: <Cloud className="h-4 w-4" />,
    hint: "经 SSH 隧道连 AutoDL 上的推理服务。π0.5 这类大模型放这里",
  },
  {
    key: "lan",
    label: "局域网",
    icon: <Network className="h-4 w-4" />,
    hint: "连局域网或 Tailscale 里另一台机器上已经开着的推理服务",
  },
];

const RUN_STYLES: { key: RunStyle; label: string; hint: string }[] = [
  {
    key: "sync",
    label: "同步",
    hint: "停下来想：队列空了才推理，推理时机械臂原地等。最简单，动作一顿一顿",
  },
  {
    key: "rtc",
    label: "RTC 实时分块",
    hint: "边走边想：后台提前推理下一块，并用 RTC 让新块和正在执行的旧块接上",
  },
  {
    key: "async_plain",
    label: "异步不引导",
    hint: "对照组：也是边走边想，但新块不做 RTC 引导，接缝处可能跳一下",
  },
];

const STATE_TEXT: Record<string, string> = {
  stopped: "未启动",
  starting: "启动中…",
  ready: "就绪",
  exited: "已退出",
  failed: "失败",
};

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

const Field: React.FC<{
  label: string;
  hint?: string;
  children: React.ReactNode;
}> = ({ label, hint, children }) => (
  <label className="block text-xs text-gray-400" title={hint}>
    <span className="block mb-0.5">{label}</span>
    {children}
  </label>
);

const NumberField: React.FC<{
  label: string;
  value: number | null;
  onChange: (v: number) => void;
  step?: number;
  min?: number;
  max?: number;
  hint?: string;
  testId?: string;
}> = ({ label, value, onChange, step = 1, min, max, hint, testId }) => {
  const [text, setText] = useState(value === null ? "" : String(value));
  useEffect(() => setText(value === null ? "" : String(value)), [value]);
  return (
    <Field label={label} hint={hint}>
      <Input
        className="h-8 bg-gray-800 border-gray-700 text-sm"
        type="number"
        step={step}
        min={min}
        max={max}
        value={text}
        data-testid={testId}
        onChange={(e) => setText(e.target.value)}
        onBlur={() => {
          const v = Number(text);
          if (text !== "" && Number.isFinite(v)) onChange(v);
          else setText(value === null ? "" : String(value));
        }}
      />
    </Field>
  );
};

const TextField: React.FC<{
  label: string;
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
  hint?: string;
  testId?: string;
}> = ({ label, value, onChange, placeholder, hint, testId }) => {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  return (
    <Field label={label} hint={hint}>
      <Input
        className="h-8 bg-gray-800 border-gray-700 text-sm"
        value={text}
        placeholder={placeholder}
        data-testid={testId}
        onChange={(e) => setText(e.target.value)}
        onBlur={() => text !== value && onChange(text)}
        onKeyDown={(e) =>
          e.key === "Enter" && (e.target as HTMLInputElement).blur()
        }
      />
    </Field>
  );
};

const StatusChip: React.FC<{
  st: ManagedStatus | RemoteStatus | null;
  label: string;
}> = ({ st, label }) => {
  const state = st?.state ?? "stopped";
  const color =
    state === "ready"
      ? "text-green-400"
      : state === "starting"
        ? "text-yellow-300"
        : state === "failed" || state === "exited"
          ? "text-red-400"
          : "text-gray-400";
  return (
    <span className={cn("text-xs", color)} data-testid={`chip-${label}`}>
      ● {label}：{STATE_TEXT[state] ?? state}
      {st &&
      "detail" in st &&
      st.detail &&
      st.detail !== "就绪" &&
      state === "ready"
        ? `（${st.detail}）`
        : ""}
    </span>
  );
};

const LogBox: React.FC<{ lines: string[] }> = ({ lines }) =>
  lines.length ? (
    <details className="mt-1">
      <summary className="cursor-pointer text-xs text-gray-500">
        日志（{lines.length} 行）
      </summary>
      <pre className="mt-1 max-h-40 overflow-auto rounded bg-black p-2 text-[10px] text-gray-300 whitespace-pre-wrap break-all">
        {lines.slice(-40).join("\n")}
      </pre>
    </details>
  ) : null;

interface Sample {
  t: number;
  lat: number | null;
  queue: number | null;
}

// =========================================================================================
const InferenceCenter: React.FC = () => {
  const navigate = useNavigate();
  const { toast } = useToast();
  const { baseUrl: b, fetchWithHeaders: f } = useApi();
  const { connected, status, telemetry, events, history } =
    usePlatform("operator");
  const { trigger: estop } = useEstop();

  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [selected, setSelected] = useState("sim-default");
  const [modes, setModes] = useState<ModeInfo[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [s, setS] = useState<InferenceSettings | null>(null);
  const [presets, setPresets] = useState<Record<string, Preset>>({});
  const [fps, setFps] = useState(30);
  const [ckpts, setCkpts] = useState<CheckpointInfo[]>([]);
  const [ckptInfo, setCkptInfo] = useState<CheckpointInfo | null>(null);
  const [servers, setServers] = useState<{
    local_server: ManagedStatus;
    tunnel: ManagedStatus;
  } | null>(null);
  const [remote, setRemote] = useState<RemoteStatus | null>(null);
  const [sshRes, setSshRes] = useState<SSHResult | null>(null);
  const [probe, setProbe] = useState<ProbeResult | null>(null);
  const [cmd, setCmd] = useState<CommandInfo | null>(null);
  const [cmdTab, setCmdTab] = useState<"client" | "server" | "tunnel">(
    "client",
  );
  const [joint, setJoint] = useState<string>("shoulder_lift");
  const [loginCmd, setLoginCmd] = useState("");
  const [samples, setSamples] = useState<Sample[]>([]);
  const lastSample = useRef(0);
  const saveTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const lifecycle = status?.lifecycle ?? "idle";
  const running = lifecycle === "running";
  const phase = status?.control?.phase;
  const mode = status?.control?.mode;
  const inf =
    (telemetry?.extra?.inference as InferenceTelemetry | undefined) ?? null;
  const policyActive = running && mode === "policy";
  const activeProfile =
    status?.profile ?? profiles.find((p) => p.name === selected) ?? null;
  const profileName = status?.profile?.name ?? selected;

  const modeLabel = useCallback(
    (m: string) => modes.find((x) => x.name === m)?.label || m,
    [modes],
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
    inferenceApi
      .settings(b, f, profileName)
      .then((r) => {
        setS(r.settings);
        setPresets(r.presets);
        setFps(r.fps);
      })
      .catch(() => setS(null));
  }, [b, f, profileName]);

  const refreshCkpts = useCallback(
    () =>
      inferenceApi
        .checkpoints(b, f)
        .then((r) => setCkpts(r.checkpoints))
        .catch(() => {}),
    [b, f],
  );
  useEffect(() => {
    refreshCkpts();
  }, [refreshCkpts]);

  useEffect(() => {
    if (!s?.checkpoint) {
      setCkptInfo(null);
      return;
    }
    const t = setTimeout(
      () =>
        inferenceApi
          .inspect(b, f, s.checkpoint)
          .then(setCkptInfo)
          .catch(() => setCkptInfo(null)),
      250,
    );
    return () => clearTimeout(t);
  }, [b, f, s?.checkpoint]);

  // 换了位置，旧的测延迟结果就不算数了
  useEffect(() => setProbe(null), [s?.location]);

  // 服务 / 隧道状态：选了需要它们的位置时每秒刷新
  const needServers = s?.location === "local_server" || s?.location === "cloud";
  useEffect(() => {
    if (!needServers) return;
    let alive = true;
    const tick = () =>
      inferenceApi
        .servers(b, f)
        .then((r) => alive && setServers(r))
        .catch(() => {});
    tick();
    const id = setInterval(tick, 1000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [b, f, needServers]);

  // 等价命令跟着设置变
  useEffect(() => {
    if (!s) return;
    const t = setTimeout(
      () =>
        inferenceApi
          .command(b, f, profileName)
          .then(setCmd)
          .catch(() => setCmd(null)),
      600,
    );
    return () => clearTimeout(t);
  }, [b, f, s, profileName]);

  // 10 Hz 采样延迟和队列，画最近 60 秒
  useEffect(() => {
    if (!inf || inf.phase !== "ready" || !telemetry) return;
    if (telemetry.t - lastSample.current < 0.1) return;
    lastSample.current = telemetry.t;
    setSamples((prev) => {
      const next = [
        ...prev,
        {
          t: telemetry.t,
          lat: inf.latency?.last_ms ?? null,
          queue: inf.schedule?.queue ?? null,
        },
      ];
      const cut = telemetry.t - 60;
      return next[0].t < cut ? next.filter((x) => x.t >= cut) : next;
    });
  }, [telemetry, inf]);

  useEffect(() => {
    if (inf?.phase === "loading") setSamples([]);
  }, [inf?.phase]);

  // Esc = 急停
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        estop("keyboard_esc");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [estop]);

  // ------------------------------------------------------------------ 动作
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

  const persist = useCallback(
    (next: InferenceSettings, immediate = false) => {
      if (saveTimer.current) clearTimeout(saveTimer.current);
      const save = () =>
        inferenceApi.saveSettings(b, f, profileName, next).catch((e) =>
          toast({
            title: "保存推理设置失败",
            description: String(e),
            variant: "destructive",
          }),
        );
      if (immediate) return save();
      saveTimer.current = setTimeout(save, 300);
      return Promise.resolve();
    },
    [b, f, profileName, toast],
  );

  const update = useCallback(
    (fn: (d: InferenceSettings) => void) => {
      setS((prev) => {
        if (!prev) return prev;
        const next = structuredClone(prev);
        fn(next);
        persist(next);
        return next;
      });
    },
    [persist],
  );

  const flush = async () => {
    if (s) await persist(s, true);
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
  const startInference = async () => {
    if (!s) return;
    const r = await run("开始推理", () =>
      inferenceApi.start(b, f, profileName, s),
    );
    if (r?.notes?.length)
      toast({ title: "开始推理", description: r.notes.join("；") });
    refreshCkpts();
  };

  // ------------------------------------------------------------------ 派生量
  const style = s ? runStyleOf(s) : "rtc";
  const isRemote = s ? s.location !== "local" : false;
  const sched = inf?.schedule;
  const H = sched?.H ?? inf?.policy?.chunk_size ?? ckptInfo?.chunk_size ?? 50;
  const jIdx = MOTORS.indexOf(joint as (typeof MOTORS)[number]);
  const interval = 1 / (inf?.fps || fps);

  const latSeries = useMemo(() => {
    if (!samples.length) return [];
    const t1 = samples[samples.length - 1].t;
    return [
      {
        name: "推理耗时",
        color: C.s1,
        points: samples
          .filter((x) => x.lat !== null)
          .map((x) => [x.t - t1, x.lat!] as [number, number]),
      },
    ];
  }, [samples]);
  const queueSeries = useMemo(() => {
    if (!samples.length) return [];
    const t1 = samples[samples.length - 1].t;
    return [
      {
        name: "队列剩余",
        color: C.s3,
        points: samples
          .filter((x) => x.queue !== null)
          .map((x) => [x.t - t1, x.queue!] as [number, number]),
      },
    ];
  }, [samples]);

  // 轨迹：过去 2 秒实测 + 队列里还没执行的动作
  const trajSeries = (() => {
    if (!telemetry || jIdx < 0) return [];
    const hist = history.current;
    const tEnd = telemetry.t;
    const past = hist
      .filter((x) => x.t > tEnd - 2 && x.follower)
      .map(
        (x) =>
          [(x.t - tEnd) / interval, x.follower![joint]] as [number, number],
      );
    const fut = (inf?.future ?? []).map(
      (row, i) => [i + 1, row[jIdx]] as [number, number],
    );
    return [
      { name: "从臂实测（过去）", color: C.s1, points: past },
      { name: "队列里待执行（未来）", color: C.s2, dash: "5 3", points: fut },
    ];
  })();

  const seam = inf?.last_seam;
  const seamSeries =
    seam && jIdx >= 0
      ? [
          {
            name: "旧块（剩余部分）",
            color: C.s2,
            dash: "5 3",
            points: seam.old.map((r, i) => [i, r[jIdx]] as [number, number]),
          },
          {
            name: "新块",
            color: C.s1,
            points: seam.new.map((r, i) => [i, r[jIdx]] as [number, number]),
          },
        ]
      : [];

  const latStatus =
    inf?.latency && sched?.H
      ? inf.latency.p95_ms / 1000 / interval > sched.H / 2
        ? "bad"
        : sched.d !== null && sched.s !== null && sched.d > sched.s
          ? "warn"
          : "good"
      : null;

  // ------------------------------------------------------------------ 渲染
  const locationPanel = s && (
    <div className="space-y-2" data-testid={`location-${s.location}`}>
      {s.location === "local" && (
        <div className="grid grid-cols-2 gap-2">
          <Field label="设备" hint="auto：有 CUDA 用 CUDA，否则 CPU">
            <Select
              value={s.device}
              onValueChange={(v) =>
                update(
                  (d) => void (d.device = v as InferenceSettings["device"]),
                )
              }
            >
              <SelectTrigger className="h-8 bg-gray-800 border-gray-700 text-sm">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {["auto", "cuda", "cpu", "mps"].map((x) => (
                  <SelectItem key={x} value={x}>
                    {x}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <div className="text-[11px] text-gray-500 self-end">
            每次「开始推理」都会重新加载模型（几秒到几十秒）
          </div>
        </div>
      )}

      {s.location === "local_server" && (
        <>
          <div className="grid grid-cols-2 gap-2">
            <Field label="服务用的设备">
              <Select
                value={s.server.device}
                onValueChange={(v) =>
                  update(
                    (d) =>
                      void (d.server.device =
                        v as InferenceSettings["server"]["device"]),
                  )
                }
              >
                <SelectTrigger className="h-8 bg-gray-800 border-gray-700 text-sm">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {["cuda", "cpu", "mps"].map((x) => (
                    <SelectItem key={x} value={x}>
                      {x}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Field>
            <NumberField
              label="端口"
              value={s.server.port}
              min={1}
              max={65535}
              onChange={(v) => update((d) => void (d.server.port = v))}
            />
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            <StatusChip st={servers?.local_server ?? null} label="本机服务" />
            <Button
              size="sm"
              variant="secondary"
              disabled={!!busy}
              onClick={async () => {
                await flush();
                const r = await run("启动本机推理服务", () =>
                  inferenceApi.localServerStart(b, f, profileName),
                );
                if (r) setServers((p) => (p ? { ...p, local_server: r } : p));
              }}
              data-testid="btn-local-server-start"
            >
              <Play className="h-3 w-3" /> 启动
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={!!busy}
              onClick={() =>
                run("停止本机推理服务", () =>
                  inferenceApi.localServerStop(b, f),
                )
              }
            >
              <Square className="h-3 w-3" /> 停止
            </Button>
          </div>
          <div className="text-[11px] text-gray-500">
            不手动启动也行：点「开始推理」时会自动启动并等它就绪。
          </div>
          <LogBox lines={servers?.local_server.logs ?? []} />
        </>
      )}

      {s.location === "cloud" && (
        <>
          <div className="flex gap-2">
            <Input
              className="h-8 bg-gray-800 border-gray-700 text-xs flex-1"
              placeholder="粘贴 AutoDL 的登录命令：ssh -p 12345 root@connect.xxx.com"
              value={loginCmd}
              onChange={(e) => setLoginCmd(e.target.value)}
              data-testid="input-login-cmd"
            />
            <Button
              size="sm"
              variant="secondary"
              disabled={!loginCmd.trim() || !!busy}
              onClick={async () => {
                const r = await run("解析登录命令", () =>
                  inferenceApi.sshParse(b, f, loginCmd),
                );
                if (r) update((d) => void Object.assign(d.ssh, r));
              }}
            >
              填入
            </Button>
          </div>
          <div className="grid grid-cols-3 gap-2">
            <TextField
              label="主机"
              value={s.ssh.host}
              onChange={(v) => update((d) => void (d.ssh.host = v.trim()))}
              testId="ssh-host"
            />
            <NumberField
              label="SSH 端口"
              value={s.ssh.port}
              onChange={(v) => update((d) => void (d.ssh.port = v))}
            />
            <TextField
              label="用户"
              value={s.ssh.user}
              onChange={(v) => update((d) => void (d.ssh.user = v.trim()))}
            />
          </div>
          <TextField
            label="私钥文件（留空用默认 ~/.ssh/id_ed25519）"
            value={s.ssh.key_path}
            hint="只支持密钥登录。第一次要把公钥加到 AutoDL 的 ~/.ssh/authorized_keys，见说明文档"
            onChange={(v) => update((d) => void (d.ssh.key_path = v.trim()))}
          />
          <TextField
            label="云端激活环境的命令"
            value={s.ssh.activate}
            placeholder="source /root/miniconda3/bin/activate lerobot"
            onChange={(v) => update((d) => void (d.ssh.activate = v))}
          />
          <div className="grid grid-cols-2 gap-2">
            <TextField
              label="云端工作目录"
              value={s.ssh.workdir}
              onChange={(v) => update((d) => void (d.ssh.workdir = v.trim()))}
            />
            <TextField
              label="云端检查点路径"
              value={s.server.checkpoint}
              placeholder="/root/autodl-tmp/ckpt/pretrained_model"
              onChange={(v) =>
                update((d) => void (d.server.checkpoint = v.trim()))
              }
              testId="remote-ckpt"
            />
          </div>
          <div className="grid grid-cols-3 gap-2">
            <NumberField
              label="云端服务端口"
              value={s.server.port}
              onChange={(v) => update((d) => void (d.server.port = v))}
            />
            <NumberField
              label="本机隧道端口"
              value={s.ssh.local_port}
              onChange={(v) => update((d) => void (d.ssh.local_port = v))}
            />
            <Field label="云端设备">
              <Select
                value={s.server.device}
                onValueChange={(v) =>
                  update(
                    (d) =>
                      void (d.server.device =
                        v as InferenceSettings["server"]["device"]),
                  )
                }
              >
                <SelectTrigger className="h-8 bg-gray-800 border-gray-700 text-sm">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {["cuda", "cpu"].map((x) => (
                    <SelectItem key={x} value={x}>
                      {x}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Field>
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            <Button
              size="sm"
              variant="secondary"
              disabled={!!busy || !s.ssh.host}
              onClick={async () => {
                await flush();
                const r = await run("测试 SSH", () =>
                  inferenceApi.sshCheck(b, f, profileName),
                );
                if (r) setSshRes(r);
              }}
              data-testid="btn-ssh-check"
            >
              ① 测试 SSH
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={!!busy || !s.ssh.host}
              title="把演示模型传到云端并自动填好云端检查点路径：先用它把云端链路跑通，再换 π0.5"
              onClick={async () => {
                await flush();
                const r = await run("上传演示模型", () =>
                  inferenceApi.remoteUploadDemo(b, f, profileName),
                );
                if (r) {
                  setSshRes(r);
                  if (r.settings) setS(r.settings);
                }
              }}
            >
              传演示模型
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={!!busy || !s.ssh.host}
              onClick={async () => {
                await flush();
                const r = await run("启动云端服务", () =>
                  inferenceApi.remoteStart(b, f, profileName),
                );
                if (r) setSshRes(r);
                setTimeout(
                  () =>
                    inferenceApi
                      .remoteStatus(b, f, profileName)
                      .then(setRemote)
                      .catch(() => {}),
                  1500,
                );
              }}
              data-testid="btn-remote-start"
            >
              ② 启动服务
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={!!busy || !s.ssh.host}
              onClick={async () => {
                const r = await run("查看云端服务", () =>
                  inferenceApi.remoteStatus(b, f, profileName),
                );
                if (r) setRemote(r);
              }}
            >
              <RefreshCw className="h-3 w-3" /> 查看服务
            </Button>
            {servers?.tunnel.state === "ready" ||
            servers?.tunnel.state === "starting" ? (
              <Button
                size="sm"
                variant="secondary"
                disabled={!!busy}
                onClick={() =>
                  run("断开隧道", () => inferenceApi.tunnelStop(b, f))
                }
              >
                断开隧道
              </Button>
            ) : (
              <Button
                size="sm"
                className="bg-blue-700 hover:bg-blue-600"
                disabled={!!busy || !s.ssh.host}
                onClick={async () => {
                  await flush();
                  const r = await run("连接隧道", () =>
                    inferenceApi.tunnelStart(b, f, profileName),
                  );
                  if (r) setServers((p) => (p ? { ...p, tunnel: r } : p));
                }}
                data-testid="btn-tunnel-start"
              >
                ③ 连接隧道
              </Button>
            )}
            <Button
              size="sm"
              variant="secondary"
              disabled={!!busy || !s.ssh.host}
              onClick={async () => {
                const r = await run("停止云端服务", () =>
                  inferenceApi.remoteStop(b, f, profileName),
                );
                if (r) setSshRes(r);
                setRemote(null);
              }}
            >
              停止服务
            </Button>
          </div>
          <div className="flex flex-wrap gap-3">
            <StatusChip st={remote} label="云端服务" />
            <StatusChip st={servers?.tunnel ?? null} label="隧道" />
          </div>
          {sshRes && (
            <div className="text-[11px]">
              <span
                className={
                  sshRes.code === 0 ? "text-green-400" : "text-red-400"
                }
              >
                {sshRes.code === 0 ? "✓ 成功" : `✗ 失败（${sshRes.code}）`}
              </span>{" "}
              <span className="text-gray-500">{sshRes.elapsed_ms} ms</span>
              {sshRes.hint && (
                <div className="text-yellow-300">{sshRes.hint}</div>
              )}
              <pre className="mt-1 max-h-24 overflow-auto whitespace-pre-wrap break-all rounded bg-black p-1.5 text-[10px] text-gray-300">
                {(sshRes.stdout || sshRes.stderr || "").trim()}
              </pre>
            </div>
          )}
          <LogBox lines={remote?.logs ?? []} />
        </>
      )}

      {s.location === "lan" && (
        <TextField
          label="推理服务地址（Zenoh endpoint）"
          value={s.remote.endpoint}
          placeholder="tcp/100.x.y.z:7447"
          hint="对方机器上 lerobot-policy-server 的 transport.listen 要是 tcp/0.0.0.0:7447 才能从外面连"
          onChange={(v) => update((d) => void (d.remote.endpoint = v.trim()))}
          testId="lan-endpoint"
        />
      )}

      {isRemote && (
        <div className="flex items-center gap-2 flex-wrap">
          <Button
            size="sm"
            variant="secondary"
            disabled={!!busy}
            onClick={async () => {
              await flush();
              const r = await run("测延迟", () =>
                inferenceApi.probe(b, f, profileName),
              );
              if (r) setProbe(r);
            }}
            data-testid="btn-probe"
          >
            <Gauge className="h-3 w-3" /> 测延迟
          </Button>
          {probe && (
            <span
              className={cn(
                "text-xs tabular-nums",
                probe.ok ? "text-gray-300" : "text-red-400",
              )}
              data-testid="probe-result"
            >
              {probe.ok
                ? `往返 ${probe.rtt_ms?.median} ms（最大 ${probe.rtt_ms?.max}）· H=${probe.capabilities?.prediction_steps} · ${probe.capabilities?.modes.join("/")}`
                : probe.error}
            </span>
          )}
        </div>
      )}
    </div>
  );

  const modelPanel = s && (
    <div className="space-y-2">
      <div className="flex gap-2">
        <Select
          value={ckpts.some((c) => c.path === s.checkpoint) ? s.checkpoint : ""}
          onValueChange={(v) => update((d) => void (d.checkpoint = v))}
        >
          <SelectTrigger
            className="h-8 bg-gray-800 border-gray-700 text-xs flex-1"
            data-testid="ckpt-select"
          >
            <SelectValue
              placeholder={ckpts.length ? "从找到的模型里选" : "没找到模型"}
            />
          </SelectTrigger>
          <SelectContent>
            {ckpts.map((c) => (
              <SelectItem key={c.path} value={c.path}>
                {c.name} · {c.label ?? c.type ?? c.kind}
                {c.chunk_size ? ` · H=${c.chunk_size}` : ""}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Button
          size="icon"
          variant="secondary"
          className="h-8 w-8"
          title="重新扫描"
          onClick={refreshCkpts}
        >
          <RefreshCw className="h-3 w-3" />
        </Button>
      </div>
      <TextField
        label="或者填路径 / Hugging Face 仓库名"
        value={s.checkpoint}
        placeholder="C:\\...\\outputs\\train\\act_so101\\checkpoints\\last\\pretrained_model"
        onChange={(v) => update((d) => void (d.checkpoint = v.trim()))}
        testId="ckpt-path"
      />
      <Button
        size="sm"
        variant="secondary"
        className="w-full"
        disabled={!!busy}
        title="一个不用训练、不用 GPU 的演示策略：沿固定路线搬方块，支持 RTC。用来先把整条链路跑通"
        onClick={async () => {
          const r = await run("生成演示模型", () =>
            inferenceApi.makeDemo(b, f, profileName),
          );
          if (r) {
            update((d) => void (d.checkpoint = r.path));
            refreshCkpts();
          }
        }}
        data-testid="btn-make-demo"
      >
        <FlaskConical className="h-3 w-3" /> 用演示模型（无需训练 / GPU）
      </Button>
      {ckptInfo && (
        <div
          className="rounded border border-gray-800 bg-gray-950 p-2 text-[11px] text-gray-300 space-y-0.5"
          data-testid="ckpt-info"
        >
          {ckptInfo.ok ? (
            <>
              <div className="text-gray-100">
                {ckptInfo.label ?? ckptInfo.type}
                {ckptInfo.size_mb != null && (
                  <span className="text-gray-500">
                    {" "}
                    · {ckptInfo.size_mb} MB
                  </span>
                )}
              </div>
              {ckptInfo.chunk_size != null && (
                <div>
                  块长 H={ckptInfo.chunk_size}
                  {ckptInfo.n_action_steps
                    ? ` · 每块执行 ${ckptInfo.n_action_steps}`
                    : ""}{" "}
                  · RTC
                  {ckptInfo.supports_rtc
                    ? " 支持"
                    : " 不支持（只能同步 / 异步不引导）"}
                </div>
              )}
              {ckptInfo.cameras && (
                <div>
                  需要相机：{Object.keys(ckptInfo.cameras).join("、") || "无"}
                  ；已配置：
                  {s.cameras.map((c) => c.name).join("、") || "无"}
                </div>
              )}
              {ckptInfo.recommend === "cloud" && (
                <div className="text-yellow-300">建议放云端跑</div>
              )}
            </>
          ) : (
            <div className="text-red-400">{ckptInfo.error}</div>
          )}
          {ckptInfo.warnings.map((w) => (
            <div key={w} className="text-yellow-300">
              ⚠ {w}
            </div>
          ))}
        </div>
      )}
      <Field label="精度" hint={PRECISION_HINT}>
        <Select
          value={s.precision ?? "auto"}
          onValueChange={(v) =>
            update((d) => void (d.precision = v as Precision))
          }
        >
          <SelectTrigger
            className="h-8 bg-gray-800 border-gray-700 text-sm"
            data-testid="precision-select"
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
      </Field>
      {cmd?.precision && (
        <div className="text-[11px] space-y-0.5" data-testid="precision-plan">
          {ckptInfo?.ok && ckptInfo.kind === "lerobot" && (
            <div className="text-gray-500">
              检查点保存的：{ckptInfo.saved_dtype ?? "float32"}
              {ckptInfo.saved_use_amp ? " + AMP" : ""}
              {ckptInfo.precision_mode === "amp"
                ? " · 这类模型没有 16 位参数，16 位只能用 AMP"
                : " · 这类模型能把参数换成 16 位（bfloat16）"}
            </div>
          )}
          <div className="text-gray-300">实际：{cmd.precision.effective}</div>
          {cmd.precision.warning && (
            <div className="text-yellow-300">⚠ {cmd.precision.warning}</div>
          )}
          {s.location === "cloud" && s.precision !== "auto" && (
            <div className="text-gray-500">
              精度在云端服务启动时生效：改了精度要先「停止」再「启动」云端服务
            </div>
          )}
        </div>
      )}
    </div>
  );

  const missingCams =
    ckptInfo?.cameras && s
      ? Object.keys(ckptInfo.cameras).filter(
          (n) =>
            !s.cameras.some(
              (c) =>
                c.name === n ||
                s.rename_map[`observation.images.${c.name}`] ===
                  `observation.images.${n}`,
            ),
        )
      : [];

  const cameraPanel = s && (
    <details className="text-xs" open={missingCams.length > 0}>
      <summary className="cursor-pointer text-gray-400">
        相机（{s.cameras.length} 路）
        {missingCams.length > 0 && (
          <span className="text-yellow-300">
            {" "}
            · 模型要的 {missingCams.join("、")} 没配
          </span>
        )}
      </summary>
      <div className="mt-2 space-y-1.5">
        {s.cameras.map((c, i) => (
          <div
            key={i}
            className="grid grid-cols-[1fr_80px_1fr_60px_60px_24px] gap-1 items-end"
          >
            <TextField
              label="名字"
              value={c.name}
              onChange={(v) =>
                update((d) => void (d.cameras[i].name = v.trim()))
              }
            />
            <Field label="来源">
              <Select
                value={c.source}
                onValueChange={(v) =>
                  update(
                    (d) => void (d.cameras[i].source = v as "sim" | "opencv"),
                  )
                }
              >
                <SelectTrigger className="h-8 bg-gray-800 border-gray-700 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="opencv">相机</SelectItem>
                  <SelectItem value="sim">模拟</SelectItem>
                </SelectContent>
              </Select>
            </Field>
            <TextField
              label="编号/路径"
              value={c.index_or_path}
              onChange={(v) =>
                update((d) => void (d.cameras[i].index_or_path = v.trim()))
              }
            />
            <NumberField
              label="宽"
              value={c.width}
              onChange={(v) => update((d) => void (d.cameras[i].width = v))}
            />
            <NumberField
              label="高"
              value={c.height}
              onChange={(v) => update((d) => void (d.cameras[i].height = v))}
            />
            <Button
              size="icon"
              variant="ghost"
              className="h-8 w-6 text-gray-500"
              title="删除"
              onClick={() => update((d) => void d.cameras.splice(i, 1))}
            >
              ×
            </Button>
          </div>
        ))}
        <Button
          size="sm"
          variant="ghost"
          className="text-gray-400"
          onClick={() =>
            update(
              (d) =>
                void d.cameras.push({
                  name: missingCams[0] ?? `cam${d.cameras.length}`,
                  source: activeProfile?.backend === "real" ? "opencv" : "sim",
                  index_or_path: String(d.cameras.length),
                  width: 640,
                  height: 480,
                  fps: 30,
                  fourcc: null,
                }),
            )
          }
        >
          + 加一路相机
        </Button>
        <div className="text-[11px] text-gray-500">
          名字要和模型训练时的相机名一致（observation.images.名字）。模拟臂档案的相机画面是画出来的。
        </div>
      </div>
    </details>
  );

  const howPanel = s && (
    <div className="space-y-2">
      <div className="grid grid-cols-3 gap-1.5">
        {RUN_STYLES.map((r) => {
          const disabled = r.key === "sync" && isRemote;
          return (
            <Button
              key={r.key}
              size="sm"
              title={
                disabled ? "远程推理没有同步模式：用 RTC 或异步不引导" : r.hint
              }
              disabled={disabled}
              onClick={() =>
                setS((prev) => {
                  if (!prev) return prev;
                  const next = withRunStyle(prev, r.key);
                  persist(next);
                  return next;
                })
              }
              className={cn(
                "h-9 text-xs",
                style === r.key
                  ? "bg-green-700 hover:bg-green-700 ring-1 ring-green-300"
                  : "bg-gray-700 hover:bg-gray-600",
              )}
              data-testid={`style-${r.key}`}
            >
              {r.label}
            </Button>
          );
        })}
      </div>
      <div className="text-[11px] text-gray-500">
        {RUN_STYLES.find((r) => r.key === style)?.hint}
      </div>
      {style !== "sync" && (
        <>
          <div className="text-xs text-gray-400 mt-1">RTC 预设</div>
          <div className="grid grid-cols-3 gap-1.5">
            {Object.entries(presets).map(([k, p]) => (
              <Button
                key={k}
                size="sm"
                variant="secondary"
                className="h-8 text-xs"
                disabled={!!busy}
                onClick={async () => {
                  const r = await run(p.label, () =>
                    inferenceApi.applyPreset(b, f, profileName, k),
                  );
                  if (r) setS(r.settings);
                }}
                data-testid={`preset-${k}`}
              >
                {p.label}
              </Button>
            ))}
          </div>
        </>
      )}
      <details className="text-xs">
        <summary className="cursor-pointer text-gray-400">高级参数</summary>
        <div className="mt-2 grid grid-cols-2 gap-2">
          {style === "rtc" && (
            <>
              <NumberField
                label="RTC 引导前缀步数"
                hint="--inference.rtc.execution_horizon：新块前多少步要贴着旧块"
                value={s.rtc.execution_horizon}
                min={1}
                onChange={(v) =>
                  update((d) => void (d.rtc.execution_horizon = v))
                }
              />
              <NumberField
                label="最大引导权重"
                hint="--inference.rtc.max_guidance_weight：越大越贴旧块"
                value={s.rtc.max_guidance_weight}
                step={0.5}
                onChange={(v) =>
                  update((d) => void (d.rtc.max_guidance_weight = v))
                }
              />
              <Field label="前缀权重曲线">
                <Select
                  value={s.rtc.prefix_attention_schedule}
                  onValueChange={(v) =>
                    update(
                      (d) =>
                        void (d.rtc.prefix_attention_schedule =
                          v as InferenceSettings["rtc"]["prefix_attention_schedule"]),
                    )
                  }
                >
                  <SelectTrigger className="h-8 bg-gray-800 border-gray-700 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {["LINEAR", "EXP", "ONES", "ZEROS"].map((x) => (
                      <SelectItem key={x} value={x}>
                        {x}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </Field>
            </>
          )}
          {!isRemote && style !== "sync" && (
            <NumberField
              label="队列剩几步时要新块"
              hint="--inference.queue_threshold。学案里的 s ≈ H − 这个数"
              value={s.rtc.queue_threshold}
              min={0}
              onChange={(v) => update((d) => void (d.rtc.queue_threshold = v))}
            />
          )}
          {isRemote && (
            <>
              <NumberField
                label="提前多少秒要新块"
                hint="--inference.refill_seconds；实际还会自动加上测到的往返时间"
                value={s.remote.refill_seconds}
                step={0.1}
                onChange={(v) =>
                  update((d) => void (d.remote.refill_seconds = v))
                }
              />
              <Field label="新旧块合并">
                <Select
                  value={s.remote.chunk_merge}
                  onValueChange={(v) =>
                    update(
                      (d) =>
                        void (d.remote.chunk_merge = v as "aligned" | "append"),
                    )
                  }
                >
                  <SelectTrigger className="h-8 bg-gray-800 border-gray-700 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="aligned">对齐替换</SelectItem>
                    <SelectItem value="append">接在后面</SelectItem>
                  </SelectContent>
                </Select>
              </Field>
              <NumberField
                label="接缝混合步数"
                hint="--inference.blend_steps：0 = 不混合"
                value={s.remote.blend_steps}
                min={0}
                onChange={(v) => update((d) => void (d.remote.blend_steps = v))}
              />
              <Field label="图像编码" hint="jpeg 省带宽（云端建议），raw 无损">
                <Select
                  value={s.remote.encoding}
                  onValueChange={(v) =>
                    update(
                      (d) => void (d.remote.encoding = v as "raw" | "jpeg"),
                    )
                  }
                >
                  <SelectTrigger className="h-8 bg-gray-800 border-gray-700 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="jpeg">jpeg</SelectItem>
                    <SelectItem value="raw">raw</SelectItem>
                  </SelectContent>
                </Select>
              </Field>
            </>
          )}
          <label className="col-span-2 flex items-center gap-2 text-gray-400">
            <input
              type="checkbox"
              checked={s.reset_on_resume}
              onChange={(e) =>
                update((d) => void (d.reset_on_resume = e.target.checked))
              }
            />
            暂停后继续时丢掉旧动作块（建议开：旧块是按暂停前的画面算的）
          </label>
        </div>
      </details>
      <div className="text-[11px] text-gray-500">
        改动在下次「开始推理」时生效。
      </div>
    </div>
  );

  // ------------------------------------------------------------------ 运行区
  const loading = policyActive && inf?.phase === "loading";
  const failed = policyActive && inf?.phase === "failed";
  const runPanel = (
    <Panel title="运行" testId="run-panel">
      {!running ? (
        <div className="flex gap-2">
          <Select
            value={selected}
            onValueChange={setSelected}
            disabled={lifecycle !== "idle"}
          >
            <SelectTrigger
              className="bg-gray-800 border-gray-700 flex-1"
              data-testid="profile-select"
            >
              <SelectValue placeholder="选择档案" />
            </SelectTrigger>
            <SelectContent>
              {profiles.map((p) => (
                <SelectItem key={p.name} value={p.name}>
                  {p.name}（{BACKEND_LABEL[p.backend]}）
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Button
            className="bg-blue-600 hover:bg-blue-500 h-12 px-6 text-base"
            onClick={connect}
            disabled={lifecycle !== "idle" || !!busy || !!status?.legacy_owner}
            data-testid="btn-connect"
          >
            <Plug /> {lifecycle === "starting" ? "连接中…" : "连接机械臂"}
          </Button>
        </div>
      ) : (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
          {phase === "estop" ? (
            <Button
              className="h-14 col-span-2 bg-red-800 hover:bg-red-700"
              onClick={() =>
                run("解除急停", () => platformApi.resetEstop(b, f))
              }
              disabled={!!busy}
              data-testid="btn-reset-estop"
            >
              <ShieldAlert /> 解除急停（回到保持）
            </Button>
          ) : !policyActive ? (
            <Button
              className="h-14 col-span-2 text-base bg-green-600 hover:bg-green-500"
              onClick={startInference}
              disabled={!!busy || !s || phase !== "active"}
              title={phase === "paused" ? "先点继续或切回保持" : ""}
              data-testid="btn-start-inference"
            >
              <Play /> {busy === "开始推理" ? "准备中…" : "开始推理"}
            </Button>
          ) : phase === "paused" ? (
            <Button
              className="h-14 col-span-2 text-base bg-green-700 hover:bg-green-600"
              onClick={() => run("继续", () => platformApi.resume(b, f))}
              disabled={!!busy}
              data-testid="btn-resume"
            >
              <Play /> 继续推理
            </Button>
          ) : (
            <Button
              className="h-14 col-span-2 text-base bg-yellow-600 hover:bg-yellow-500"
              onClick={() => run("暂停", () => platformApi.pause(b, f))}
              disabled={!!busy}
              data-testid="btn-pause"
            >
              <Pause /> 暂停（保持）
            </Button>
          )}
          <Button
            className="h-14 bg-gray-700 hover:bg-gray-600"
            onClick={() => run("停止推理", () => inferenceApi.stop(b, f))}
            disabled={!!busy || !policyActive || phase === "estop"}
            title="切回保持：从臂停在当前位置，模型卸载"
            data-testid="btn-stop-inference"
          >
            <Square /> 停止推理
          </Button>
          <Button
            className="h-14 bg-gray-700 hover:bg-gray-600"
            onClick={() => run("重新开始一段", () => inferenceApi.reset(b, f))}
            disabled={
              !!busy ||
              !policyActive ||
              phase !== "active" ||
              inf?.phase !== "ready"
            }
            title="清空队列里的旧动作，从当前画面重新推理（不重新加载模型）"
            data-testid="btn-reset-chunks"
          >
            <RotateCcw /> 重新开始一段
          </Button>
        </div>
      )}
      {running && (
        <div className="mt-2 flex items-center justify-between text-xs text-gray-400">
          <span>
            档案 {status?.profile?.name}（
            {BACKEND_LABEL[status?.profile?.backend ?? "sim"]}）
          </span>
          <Button
            size="sm"
            variant="ghost"
            className="h-6 text-xs text-gray-400"
            onClick={disconnect}
            disabled={!!busy}
            data-testid="btn-disconnect"
          >
            <PlugZap className="h-3 w-3" /> 断开机械臂
          </Button>
        </div>
      )}
      {policyActive && inf && (
        <div
          className={cn(
            "mt-2 rounded px-2 py-1 text-sm",
            loading
              ? "bg-blue-950 text-blue-200 animate-pulse"
              : failed
                ? "bg-red-950 text-red-200"
                : "bg-gray-950 text-gray-200",
          )}
          data-testid="inference-phase"
        >
          {loading && "加载模型中… 从臂保持不动"}
          {failed && `推理失败：${inf.error}`}
          {inf.phase === "ready" && (
            <>
              <span className="text-green-400">● 推理中</span> ·{" "}
              {inf.policy?.type ?? "?"} ·{" "}
              {LOCATIONS.find((l) => l.key === inf.location)?.label} ·{" "}
              {inf.engine === "sync"
                ? "同步"
                : inf.rtc_enabled
                  ? "RTC"
                  : "异步不引导"}{" "}
              · H={inf.policy?.chunk_size}
              {inf.policy?.device && ` · ${inf.policy.device}`}
              {inf.policy?.precision && (
                <span data-testid="precision-actual">
                  {" · "}
                  {inf.policy.precision.params_dtype
                    ? `参数 ${inf.policy.precision.params_dtype}${
                        inf.policy.precision.params_share != null &&
                        inf.policy.precision.params_share < 0.999
                          ? `（${Math.round(inf.policy.precision.params_share * 100)}%）`
                          : ""
                      }${inf.policy.precision.use_amp_active ? " + AMP" : ""}`
                    : inf.policy.precision.effective}
                </span>
              )}
              {inf.loaded_in_s != null && (
                <span className="text-gray-500">
                  {" "}
                  · 加载 {inf.loaded_in_s} s
                </span>
              )}
            </>
          )}
        </div>
      )}
      {s && (
        <div className="mt-2 flex gap-2 items-end">
          <div className="flex-1">
            <TextField
              label="任务（给会看文字的模型，如 SmolVLA / π0.5）"
              value={s.task}
              onChange={(v) => update((d) => void (d.task = v))}
              testId="task-input"
            />
          </div>
          <Button
            size="sm"
            variant="secondary"
            className="h-8"
            disabled={
              !policyActive ||
              inf?.phase !== "ready" ||
              phase !== "active" ||
              !!busy
            }
            title="推理运行中直接换任务，不重新加载模型"
            onClick={() =>
              run("改任务", () => inferenceApi.setTask(b, f, s.task))
            }
            data-testid="btn-set-task"
          >
            运行中生效
          </Button>
        </div>
      )}
    </Panel>
  );

  const statsPanel = (
    <div
      className="grid grid-cols-3 md:grid-cols-6 gap-2"
      data-testid="inference-stats"
    >
      <Stat
        label="推理耗时"
        value={inf?.latency ? `${inf.latency.p50_ms.toFixed(0)} ms` : "—"}
        sub={
          inf?.latency
            ? `P95 ${inf.latency.p95_ms.toFixed(0)} · 最大 ${inf.latency.max_ms.toFixed(0)}`
            : "中位数"
        }
        status={latStatus}
        title="从发出观测到拿到动作块（远程含网络往返）"
      />
      <Stat
        label="延迟步数 d"
        value={sched?.d ?? "—"}
        sub={`× ${(interval * 1000).toFixed(0)} ms/步`}
      />
      <Stat
        label="每隔 s 步要新块"
        value={sched?.s != null ? sched.s.toFixed(0) : "—"}
        sub={
          sched?.sync
            ? "同步：执行完才推理"
            : sched
              ? `队列剩 ${sched.refill_steps?.toFixed(0)} 步时要`
              : ""
        }
      />
      <Stat
        label="队列剩余"
        value={sched?.queue ?? "—"}
        sub={sched?.pending ? "新块在算" : sched?.held ? "等待中" : ""}
      />
      <Stat
        label="断粮"
        value={inf?.counters?.starved ?? "—"}
        sub={inf?.counters ? `已执行 ${inf.counters.dispatched} 步` : ""}
        status={
          inf?.counters ? (inf.counters.starved > 0 ? "warn" : "good") : null
        }
        title="该出动作时队列是空的（机械臂会顿一下）"
        testId="stat-starved"
      />
      <Stat
        label="接缝跳变 P95"
        value={inf?.jump ? `${inf.jump.p95.toFixed(1)}°` : "—"}
        sub={
          inf?.jump
            ? `最大 ${inf.jump.max.toFixed(1)}° · ${inf.counters?.chunks ?? 0} 块`
            : "新旧块交接处"
        }
        status={
          inf?.jump
            ? inf.jump.p95 > 5
              ? "bad"
              : inf.jump.p95 > 2
                ? "warn"
                : "good"
            : null
        }
        testId="stat-jump"
      />
    </div>
  );

  const jointSelect = (
    <Select value={joint} onValueChange={setJoint}>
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
  );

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
          <Cpu className="inline h-4 w-4 mr-1" />
          推理中心 <span className="text-gray-600">· M3</span>
        </div>
        <div className="flex-1 min-w-0">
          <StateBanner status={status} modeLabel={modeLabel} />
        </div>
        <Button
          variant="ghost"
          size="sm"
          className="text-gray-400"
          onClick={() => navigate("/console")}
        >
          控制台
        </Button>
        <div className="flex flex-col items-end text-xs text-gray-400">
          <span className={cn(connected ? "text-green-400" : "text-red-400")}>
            {connected ? "● 已连上服务器" : "● 未连上服务器"}
          </span>
          <span
            className={cn(
              status?.operator.ok ? "text-green-400" : "text-yellow-400",
            )}
          >
            心跳 {status?.operator.ok ? "正常" : "无"}
            {status?.operator.rtt_ms != null &&
              ` · ${status.operator.rtt_ms.toFixed(0)} ms`}
          </span>
        </div>
        <EstopButton size="lg" />
      </header>

      {status?.legacy_owner && (
        <div className="bg-orange-900/60 text-orange-200 text-sm px-4 py-1">
          LeLab 原有功能「{status.legacy_owner}
          」正在占用机械臂；先在原页面停掉它。
        </div>
      )}

      <div className="flex-1 grid gap-3 p-3 grid-cols-1 xl:grid-cols-[340px_1fr_400px] min-h-0">
        {/* 左：设置 */}
        <div className="flex flex-col gap-3">
          <Panel title="① 模型">
            {modelPanel ?? <div className="text-xs text-gray-500">加载中…</div>}
          </Panel>
          <Panel title="② 在哪跑">
            {s && (
              <>
                <div className="grid grid-cols-2 gap-1.5 mb-2">
                  {LOCATIONS.map((l) => (
                    <Button
                      key={l.key}
                      size="sm"
                      title={l.hint}
                      onClick={() =>
                        update((d) => {
                          d.location = l.key;
                          if (l.key === "cloud") d.server.device = "cuda";
                          if (l.key !== "local" && d.engine === "sync") {
                            Object.assign(d, withRunStyle(d, "rtc"));
                          }
                        })
                      }
                      className={cn(
                        "h-10 justify-start",
                        s.location === l.key
                          ? "bg-green-700 hover:bg-green-700 ring-1 ring-green-300"
                          : "bg-gray-700 hover:bg-gray-600",
                      )}
                      data-testid={`loc-${l.key}`}
                    >
                      {l.icon} {l.label}
                    </Button>
                  ))}
                </div>
                <div className="text-[11px] text-gray-500 mb-2">
                  {LOCATIONS.find((l) => l.key === s.location)?.hint}
                </div>
                {locationPanel}
              </>
            )}
          </Panel>
          <Panel title="③ 怎么跑">{howPanel}</Panel>
          <Panel title="④ 相机">{cameraPanel}</Panel>
        </div>

        {/* 中：运行与可视化 */}
        <div className="flex flex-col gap-3 min-w-0">
          {runPanel}
          {statsPanel}
          {isMujocoSession(status) && (
            <SimScenePanel status={status} telemetry={telemetry} compact />
          )}
          <Panel
            title={`RTC 可行域：d ≤ s ≤ H − d（H=${H}）`}
            testId="feasibility-panel"
          >
            <FeasibilityChart
              H={H}
              d={sched?.d ?? null}
              s={sched?.s ?? null}
              sync={sched?.sync}
            />
          </Panel>
          <Panel title="动作轨迹：过去实测 + 队列里的未来" right={jointSelect}>
            <LineChart
              series={trajSeries}
              height={150}
              xLabel={(x) => `${x > 0 ? "+" : ""}${x.toFixed(0)} 步`}
              yUnit="°"
              vlines={[{ x: 0, label: "现在" }]}
              empty="开始推理后显示"
              testId="traj-chart"
            />
          </Panel>
          <Panel
            title={
              seam
                ? `最近一次接缝：第 ${seam.seq} 块 · ${seam.kind === "append" ? "接在后面" : "替换"} · 跳变 ${seam.jump}°（${MOTOR_LABELS[seam.joint ?? ""] ?? "—"}）`
                : "最近一次接缝"
            }
            right={jointSelect}
          >
            <LineChart
              series={seamSeries}
              height={140}
              xLabel={(x) => `${x.toFixed(0)}`}
              yUnit="°"
              vlines={
                seam?.delay_steps
                  ? [{ x: seam.delay_steps, label: `d=${seam.delay_steps}` }]
                  : []
              }
              empty="还没有接缝（第一块之后才有）"
              testId="seam-chart"
            />
            <div className="text-[11px] text-gray-500 mt-1">
              横轴：从新块到达那一刻起的步数。开 RTC
              时新块前几步应贴着旧块走；关掉时这里能看到跳变。
            </div>
          </Panel>
          <div className="bg-gray-900 border border-gray-800 rounded-lg overflow-hidden h-64 relative">
            <UrdfViewer />
            <div className="absolute top-2 left-2 text-xs text-gray-400 bg-black/60 rounded px-2 py-1">
              三维：从臂实测
            </div>
          </div>
        </div>

        {/* 右：曲线、接缝表、命令、事件 */}
        <div className="flex flex-col gap-3 min-w-0">
          <Panel title="推理耗时（最近 60 秒）">
            <LineChart
              series={latSeries}
              height={120}
              xLabel={(x) => `${x.toFixed(0)} s`}
              yUnit="ms"
              yMin={0}
              hlines={
                sched?.H
                  ? [
                      {
                        y: (sched.H / 2) * interval * 1000,
                        label: "H/2 上限",
                        color: C.bad,
                      },
                    ]
                  : []
              }
              empty="开始推理后显示"
              testId="latency-chart"
            />
          </Panel>
          <Panel title="队列剩余步数（最近 60 秒）">
            <LineChart
              series={queueSeries}
              height={110}
              xLabel={(x) => `${x.toFixed(0)} s`}
              yUnit="步"
              yMin={0}
              hlines={
                sched && !sched.sync && sched.refill_steps
                  ? [
                      {
                        y: sched.refill_steps,
                        label: "到这就要新块",
                        color: C.warn,
                      },
                    ]
                  : []
              }
              empty="开始推理后显示"
              testId="queue-chart"
            />
          </Panel>
          <Panel title="接缝记录（最近 20 块）">
            <div className="max-h-48 overflow-auto">
              <table
                className="w-full text-[11px] tabular-nums"
                data-testid="seam-table"
              >
                <thead className="text-gray-500 sticky top-0 bg-gray-900">
                  <tr>
                    <th className="text-left font-normal">#</th>
                    <th className="text-left font-normal">方式</th>
                    <th className="text-right font-normal">耗时</th>
                    <th className="text-right font-normal">d</th>
                    <th className="text-right font-normal">跳变</th>
                    <th className="text-left font-normal pl-2">关节</th>
                  </tr>
                </thead>
                <tbody className="text-gray-300">
                  {[...(inf?.seams ?? [])].reverse().map((r) => (
                    <tr key={r.seq}>
                      <td>{r.seq}</td>
                      <td>
                        {r.kind === "append"
                          ? "接后"
                          : r.kind === "replace"
                            ? "替换"
                            : r.kind}
                      </td>
                      <td className="text-right">
                        {r.latency_ms != null
                          ? `${r.latency_ms.toFixed(0)} ms`
                          : "—"}
                      </td>
                      <td className="text-right">{r.delay_steps ?? "—"}</td>
                      <td
                        className={cn(
                          "text-right",
                          r.jump > 5
                            ? "text-red-400"
                            : r.jump > 2
                              ? "text-yellow-300"
                              : "",
                        )}
                      >
                        {r.jump.toFixed(2)}°
                      </td>
                      <td className="pl-2 text-gray-500">
                        {MOTOR_LABELS[r.joint ?? ""] ?? ""}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {!inf?.seams?.length && (
                <div className="text-xs text-gray-600">暂无</div>
              )}
            </div>
          </Panel>
          <Panel
            title="等价命令"
            right={
              <Button
                size="sm"
                variant="ghost"
                className="h-6 text-xs text-gray-400"
                onClick={() =>
                  navigator.clipboard?.writeText(
                    (cmdTab === "client"
                      ? cmd?.client_shell
                      : cmdTab === "server"
                        ? cmd?.server_yaml
                        : cmd?.tunnel_shell) ?? "",
                  )
                }
              >
                <Copy className="h-3 w-3" /> 复制
              </Button>
            }
          >
            <div className="flex gap-1 mb-1">
              {(
                [
                  ["client", "机器人端"],
                  ["server", "服务器 yaml"],
                  ["tunnel", "SSH 隧道"],
                ] as const
              ).map(([k, label]) => (
                <Button
                  key={k}
                  size="sm"
                  variant="ghost"
                  disabled={
                    (k === "server" && !cmd?.server_yaml) ||
                    (k === "tunnel" && !cmd?.tunnel_shell)
                  }
                  className={cn(
                    "h-6 text-xs",
                    cmdTab === k ? "bg-gray-700 text-white" : "text-gray-400",
                  )}
                  onClick={() => setCmdTab(k)}
                >
                  {label}
                </Button>
              ))}
            </div>
            <pre
              className="text-[11px] bg-black rounded p-2 whitespace-pre-wrap break-all text-green-300 max-h-56 overflow-auto"
              data-testid="equiv-cmd"
            >
              {cmdTab === "client"
                ? cmd?.client_argv.join(" \\\n  ")
                : cmdTab === "server"
                  ? `${cmd?.server_shell ?? ""}\n\n# server.yaml\n${cmd?.server_yaml ?? ""}`
                  : cmd?.tunnel_shell}
            </pre>
            {cmd?.notes.map((n, i) => (
              <p key={i} className="text-[11px] text-gray-500 mt-1">
                {n}
              </p>
            ))}
          </Panel>
          <Panel title="事件" className="flex-1 min-h-[140px] flex flex-col">
            <div
              className="flex-1 overflow-auto text-xs font-mono space-y-0.5 max-h-60"
              data-testid="event-log"
            >
              {[...events].reverse().map((e) => (
                <div
                  key={e.seq}
                  className={cn(
                    e.level === "error"
                      ? "text-red-400"
                      : e.level === "warn"
                        ? "text-yellow-300"
                        : "text-gray-300",
                  )}
                >
                  <span className="text-gray-600">
                    {new Date(e.t * 1000).toLocaleTimeString()}
                  </span>{" "}
                  {e.msg}
                </div>
              ))}
              {events.length === 0 && <div className="text-gray-600">暂无</div>}
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
};

export default InferenceCenter;
