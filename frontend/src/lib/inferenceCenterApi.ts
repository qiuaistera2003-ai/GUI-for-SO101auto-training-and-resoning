// M3 推理中心的接口类型与调用。后端见 lelab/inference/api.py。
// （LeLab 原来的 inferenceApi.ts 是旧的"推理"页面用的，和这里无关。）
import { Fetcher, apiRequest } from "./apiClient";
import type { PlatformStatus } from "./platformApi";
import type { Precision, PrecisionPlan } from "./precision";

export type Location = "local" | "local_server" | "cloud" | "lan";

export interface RTCSettings {
  enabled: boolean;
  execution_horizon: number;
  max_guidance_weight: number;
  prefix_attention_schedule: "LINEAR" | "EXP" | "ONES" | "ZEROS";
  queue_threshold: number;
}

export interface RemoteSettings {
  endpoint: string;
  deployment: string;
  semantics: string;
  mode: "chunk" | "rtc_guided";
  chunk_merge: "aligned" | "append";
  refill_seconds: number;
  blend_steps: number;
  blend_weight: number;
  encoding: "raw" | "jpeg";
  jpeg_quality: number;
  handshake_timeout_s: number;
  action_timeout_s: number;
  startup_timeout_s: number;
}

export interface ServerSettings {
  checkpoint: string;
  device: "cuda" | "cpu" | "mps";
  port: number;
  warmup_calls: number;
  action_deadline_s: number;
  idle_timeout_s: number;
  n_action_steps: number | null;
}

export interface SSHSettings {
  host: string;
  port: number;
  user: string;
  key_path: string;
  local_port: number;
  activate: string;
  workdir: string;
}

export interface CameraSpec {
  name: string;
  source: "sim" | "opencv";
  index_or_path: string;
  width: number;
  height: number;
  fps: number;
  fourcc: string | null;
}

export interface InferenceSettings {
  checkpoint: string;
  location: Location;
  engine: "sync" | "rtc";
  device: "auto" | "cuda" | "cpu" | "mps";
  precision: Precision;
  task: string;
  rtc: RTCSettings;
  remote: RemoteSettings;
  server: ServerSettings;
  ssh: SSHSettings;
  cameras: CameraSpec[];
  rename_map: Record<string, string>;
  max_observation_age_s: number;
  action_starvation_grace_s: number;
  reset_on_resume: boolean;
}

export interface Preset {
  label: string;
  rtc: Partial<RTCSettings>;
  remote: Partial<RemoteSettings>;
}

export interface SettingsResponse {
  profile: string;
  backend: "sim" | "fakebus" | "real" | "mujoco";
  fps: number;
  settings: InferenceSettings;
  presets: Record<string, Preset>;
}

export interface CheckpointInfo {
  path: string;
  name: string;
  ok: boolean;
  error?: string;
  warnings: string[];
  kind?: "lerobot" | "hub" | "openpi";
  type?: string;
  label?: string;
  chunk_size?: number;
  n_action_steps?: number;
  cameras?: Record<string, number[]>;
  state_shape?: number[];
  action_shape?: number[];
  size_mb?: number;
  has_processors?: boolean;
  supports_rtc?: boolean;
  remote?: "validated" | "candidate" | "unsupported" | "unknown";
  recommend?: "cloud" | "local";
  demo?: boolean;
  // 检查点保存时的参数类型（config.json 的 dtype）和是否开了 AMP
  saved_dtype?: string | null;
  saved_use_amp?: boolean;
  // weights：能把参数换成 16 位；amp：只能混合精度
  precision_mode?: "weights" | "amp";
}

export interface ManagedStatus {
  name: string;
  state: "stopped" | "starting" | "ready" | "exited" | "failed";
  detail: string;
  pid: number | null;
  started_at: number | null;
  ready_at: number | null;
  exit_code: number | null;
  cmd: string;
  logs: string[];
  // 本机推理服务按什么精度启动的（null = 跟检查点）
  dtype?: string | null;
}

export interface SSHResult {
  code: number;
  stdout: string;
  stderr: string;
  elapsed_ms: number;
  hint: string | null;
  [k: string]: unknown;
}

export interface RemoteStatus {
  state: "stopped" | "starting" | "ready" | "failed";
  logs: string[];
  ssh: {
    code: number;
    stderr: string;
    elapsed_ms: number;
    hint: string | null;
  };
}

export interface ProbeResult {
  ok: boolean;
  endpoint?: string;
  error?: string;
  connect_ms?: number;
  rtt_ms?: { median: number; max: number; min: number; samples: number[] };
  deployment?: string;
  instance?: string;
  capabilities?: {
    modes: string[];
    prediction_steps: number;
    execution_steps: number;
    action_fps: number;
    features: { name: string; shape: number[]; kind: string }[];
    rtc_horizon: number;
    language: boolean;
  };
}

export interface CommandInfo {
  client_argv: string[];
  client_shell: string;
  server_yaml?: string;
  server_shell?: string;
  tunnel_shell?: string;
  notes: string[];
  precision?: PrecisionPlan;
}

// ---------------------------------------------------------------- 遥测（telemetry.extra.inference）
export interface SeamRecord {
  seq: number;
  t: number;
  kind: "append" | "replace" | "first";
  latency_ms: number | null;
  delay_steps: number | null;
  trimmed: number | null;
  overlap: number | null;
  blended: number | null;
  jump: number;
  joint: string | null;
}

export interface InferenceTelemetry {
  phase: "idle" | "loading" | "ready" | "failed" | "closed";
  message: string;
  error: string | null;
  location: Location;
  engine: "sync" | "rtc" | "remote";
  rtc_enabled: boolean;
  task: string;
  policy: {
    engine?: string;
    location?: string;
    type?: string | null;
    chunk_size?: number | null;
    n_action_steps?: number | null;
    device?: string;
    path?: string;
    supports_rtc?: boolean;
    // 精度：计划 + 本机推理时实际的参数类型（占参数量最多的那种和占比）
    precision?: PrecisionPlan & {
      params_dtype?: string;
      params_share?: number;
      use_amp_active?: boolean;
    };
  };
  remote: {
    endpoint: string;
    deployment: string;
    instance: string | null;
    modes: string[];
    execution_steps: number | null;
    action_interval_s: number | null;
  } | null;
  loaded_in_s: number | null;
  fps: number;
  cameras: string[];
  latency?: {
    n: number;
    last_ms: number;
    p50_ms: number;
    p95_ms: number;
    max_ms: number;
  } | null;
  schedule?: {
    H: number | null;
    interval_s: number;
    queue: number;
    turnaround_ms?: number | null;
    d: number | null;
    refill_steps: number;
    configured_refill_steps?: number;
    s: number | null;
    pending?: boolean;
    held?: boolean;
    sync?: boolean;
  };
  future?: number[][];
  jump?: { p95: number; max: number; mean: number } | null;
  seams?: SeamRecord[];
  last_seam?: (SeamRecord & { old: number[][]; new: number[][] }) | null;
  counters?: { dispatched: number; starved: number; chunks: number };
}

// ---------------------------------------------------------------- 调用
const post = <T>(
  b: string,
  f: Fetcher,
  path: string,
  body?: unknown,
  action?: string,
) => apiRequest<T>(b, f, path, { method: "POST", body: body ?? {}, action });

const enc = encodeURIComponent;

export const inferenceApi = {
  settings: (b: string, f: Fetcher, profile: string) =>
    apiRequest<SettingsResponse>(b, f, `/inference/settings/${enc(profile)}`),
  saveSettings: (
    b: string,
    f: Fetcher,
    profile: string,
    s: InferenceSettings,
  ) =>
    apiRequest<{ settings: InferenceSettings }>(
      b,
      f,
      `/inference/settings/${enc(profile)}`,
      { method: "PUT", body: s, action: "保存推理设置" },
    ),
  applyPreset: (b: string, f: Fetcher, profile: string, preset: string) =>
    post<{ settings: InferenceSettings }>(
      b,
      f,
      `/inference/settings/${enc(profile)}/preset`,
      { preset },
      "应用预设",
    ),
  checkpoints: (b: string, f: Fetcher, root = "") =>
    apiRequest<{ checkpoints: CheckpointInfo[]; roots: string[] }>(
      b,
      f,
      `/inference/checkpoints${root ? `?root=${enc(root)}` : ""}`,
    ),
  inspect: (b: string, f: Fetcher, path: string) =>
    post<CheckpointInfo>(
      b,
      f,
      "/inference/checkpoints/inspect",
      { path },
      "检查模型",
    ),
  makeDemo: (b: string, f: Fetcher, profile: string, latency_ms = 150) =>
    post<CheckpointInfo>(
      b,
      f,
      "/inference/demo-checkpoint",
      { profile, latency_ms },
      "生成演示模型",
    ),
  start: (
    b: string,
    f: Fetcher,
    profile: string,
    settings: InferenceSettings,
  ) =>
    post<PlatformStatus & { notes: string[] }>(
      b,
      f,
      "/inference/start",
      { profile, settings },
      "开始推理",
    ),
  stop: (b: string, f: Fetcher) =>
    post<PlatformStatus>(b, f, "/inference/stop", {}, "停止推理"),
  setTask: (b: string, f: Fetcher, task: string) =>
    post(b, f, "/inference/task", { task }, "改任务"),
  reset: (b: string, f: Fetcher) =>
    post(b, f, "/inference/reset", {}, "重新开始一段"),
  command: (b: string, f: Fetcher, profile: string) =>
    apiRequest<CommandInfo>(b, f, `/inference/command/${enc(profile)}`),
  servers: (b: string, f: Fetcher) =>
    apiRequest<{ local_server: ManagedStatus; tunnel: ManagedStatus }>(
      b,
      f,
      "/inference/servers",
    ),
  localServerStart: (b: string, f: Fetcher, profile: string) =>
    post<ManagedStatus>(
      b,
      f,
      "/inference/local-server/start",
      { profile },
      "启动本机推理服务",
    ),
  localServerStop: (b: string, f: Fetcher) =>
    post<ManagedStatus>(
      b,
      f,
      "/inference/local-server/stop",
      {},
      "停止本机推理服务",
    ),
  sshParse: (b: string, f: Fetcher, command: string) =>
    post<Partial<SSHSettings>>(
      b,
      f,
      "/inference/ssh/parse",
      { command },
      "解析登录命令",
    ),
  sshCheck: (b: string, f: Fetcher, profile: string) =>
    post<SSHResult>(b, f, "/inference/ssh/check", { profile }, "测试 SSH"),
  tunnelStart: (b: string, f: Fetcher, profile: string) =>
    post<ManagedStatus>(
      b,
      f,
      "/inference/tunnel/start",
      { profile },
      "连接隧道",
    ),
  tunnelStop: (b: string, f: Fetcher) =>
    post<ManagedStatus>(b, f, "/inference/tunnel/stop", {}, "断开隧道"),
  remoteStart: (b: string, f: Fetcher, profile: string) =>
    post<SSHResult & { ok: boolean }>(
      b,
      f,
      "/inference/remote/start",
      { profile },
      "启动云端服务",
    ),
  remoteStatus: (b: string, f: Fetcher, profile: string) =>
    post<RemoteStatus>(
      b,
      f,
      "/inference/remote/status",
      { profile },
      "查看云端服务",
    ),
  remoteStop: (b: string, f: Fetcher, profile: string) =>
    post<SSHResult>(
      b,
      f,
      "/inference/remote/stop",
      { profile },
      "停止云端服务",
    ),
  remoteUploadDemo: (b: string, f: Fetcher, profile: string) =>
    post<
      SSHResult & { remote_checkpoint: string; settings?: InferenceSettings }
    >(b, f, "/inference/remote/upload-demo", { profile }, "上传演示模型"),
  probe: (b: string, f: Fetcher, profile: string) =>
    post<ProbeResult>(b, f, "/inference/probe", { profile }, "测延迟"),
};

// ---------------------------------------------------------------- 执行方式（页面上的一个选项 → 设置里的几项）
export type RunStyle = "sync" | "rtc" | "async_plain";

export function runStyleOf(s: InferenceSettings): RunStyle {
  if (s.location === "local") {
    if (s.engine === "sync") return "sync";
    return s.rtc.enabled ? "rtc" : "async_plain";
  }
  return s.remote.mode === "rtc_guided" ? "rtc" : "async_plain";
}

export function withRunStyle(
  s: InferenceSettings,
  style: RunStyle,
): InferenceSettings {
  const next = structuredClone(s);
  if (style === "sync") {
    next.engine = "sync";
    next.remote.mode = "chunk";
  } else if (style === "rtc") {
    next.engine = "rtc";
    next.rtc.enabled = true;
    next.remote.mode = "rtc_guided";
  } else {
    next.engine = "rtc";
    next.rtc.enabled = false;
    next.remote.mode = "chunk";
  }
  return next;
}
