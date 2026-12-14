// M4 接管续训的接口类型与调用。后端见 lelab/hil/api.py。
import { Fetcher, apiRequest } from "./apiClient";
import type { Precision } from "./precision";

export type HilPhase = "autonomous" | "paused" | "correcting";
export type RecordMode = "corrections" | "all";

export interface HilSettings {
  record_mode: RecordMode;
  num_episodes: number;
  episode_time_s: number;
  dataset_prefix: string;
  align_tolerance_deg: number;
  align_speed: number;
  min_correction_s: number;
}

export interface HilStats {
  interventions: number;
  correction_s: number;
  auto_s: number;
  mtbi_s: number | null;
  autonomy: number | null;
  discarded: number;
  episodes: number;
  episodes_requested: number;
}

export interface Segment {
  seq: number;
  kind: HilPhase | "hold";
  t0: number;
  t1: number | null;
  dur: number;
  episode: number | null;
  saved: boolean | null;
  note: string | null;
  trace?: {
    t: number[];
    follower: (number[] | null)[];
    leader: (number[] | null)[];
  };
}

export interface RecorderStatus {
  repo_id: string;
  root: string;
  episodes: number;
  frames: number;
  buffer: number;
  backlog: number;
  dropped: number;
  saving: boolean;
  finalized: boolean;
  error: string | null;
}

export interface HilTelemetry {
  session_id: string;
  phase: HilPhase;
  finished: boolean;
  finish_reason: string | null;
  align: { err: number; joint: string; ok: boolean; tolerance: number } | null;
  settings: HilSettings;
  task: string;
  round: number | null;
  checkpoint: string | null;
  recorder: RecorderStatus | null;
  episode_elapsed_s: number | null;
  correction_elapsed_s: number | null;
  stats: HilStats;
  segments: Segment[];
  started_at: number;
}

export interface SessionSummary {
  id: string;
  dataset: string | null;
  started_at: number;
  finished: boolean;
  stats: HilStats;
  record_mode: RecordMode;
}

export interface TrainInfo {
  job_id?: string;
  steps?: number;
  batch_size?: number;
  precision?: Precision;
  started_at?: number;
  dataset?: string;
  from_checkpoint?: string;
  state?: string;
  metrics?: {
    current_step: number | null;
    total_steps: number | null;
    current_loss: number | null;
    eta_seconds: number | null;
  } | null;
  checkpoints?: { step: number; source: string; ref: string; remote_path?: string | null }[];
  // 云端微调：where=cloud，host 是训练那台机器
  where?: "local" | "cloud";
  host?: string | null;
  runner?: string | null;
}

export interface MergedInfo {
  repo_id: string;
  root: string;
  sources: string[];
  episodes: number;
  frames: number;
  hil_datasets: number;
  intervention_frames: number;
  created_at: number;
}

export interface Round {
  index: number;
  checkpoint: string;
  checkpoint_type: string | null;
  created_at: number;
  parent: number | null;
  merged: MergedInfo | null;
  train: TrainInfo | null;
  next_checkpoint: string | null;
  sessions: SessionSummary[];
  summary: {
    sessions: number;
    interventions: number;
    auto_s: number;
    correction_s: number;
    episodes: number;
    mtbi_s: number | null;
    per_min: number | null;
    autonomy: number | null;
  };
}

export interface MergeJob {
  profile: string;
  round: number;
  repo_id: string;
  state: "running" | "done" | "failed";
  steps: { t: number; msg: string }[];
  error: string | null;
  result: MergedInfo | null;
  elapsed_s: number;
}

export interface LoopView {
  profile: string;
  base_dataset: string | null;
  rounds: Round[];
  merge_job: MergeJob | null;
}

export interface DatasetInfo {
  repo_id: string;
  root: string;
  episodes: number;
  frames: number;
  fps: number;
  robot_type: string | null;
  cameras: string[];
  has_intervention: boolean;
}

const enc = encodeURIComponent;
const post = <T>(
  b: string,
  f: Fetcher,
  path: string,
  body: unknown,
  action: string,
) => apiRequest<T>(b, f, path, { method: "POST", body, action });

export const hilApi = {
  settings: (b: string, f: Fetcher, profile: string) =>
    apiRequest<HilSettings>(b, f, `/hil/settings/${enc(profile)}`),
  saveSettings: (b: string, f: Fetcher, profile: string, s: HilSettings) =>
    apiRequest<HilSettings>(b, f, `/hil/settings/${enc(profile)}`, {
      method: "PUT",
      body: s,
      action: "保存录制设置",
    }),
  start: (b: string, f: Fetcher, profile: string, hil: HilSettings) =>
    post<{
      session_id: string;
      dataset: string;
      round: number;
      notes: string[];
    }>(b, f, "/hil/start", { profile, hil }, "开始接管会话"),
  event: (
    b: string,
    f: Fetcher,
    name: string,
    args: Record<string, unknown> = {},
  ) =>
    post<{ state: unknown; result: Record<string, unknown> }>(
      b,
      f,
      "/hil/event",
      { name, args },
      "接管操作",
    ),
  stop: (b: string, f: Fetcher) => post(b, f, "/hil/stop", {}, "退出接管"),
  command: (b: string, f: Fetcher, profile: string) =>
    apiRequest<{
      dagger: { argv: string[]; shell: string };
      merge?: string[];
      train?: string;
    }>(b, f, `/hil/command/${enc(profile)}`),
  sessions: (b: string, f: Fetcher, profile: string) =>
    apiRequest<{
      sessions: (SessionSummary & { segments: Segment[] })[];
    }>(b, f, `/hil/sessions?profile=${enc(profile)}`),
  session: (b: string, f: Fetcher, id: string) =>
    apiRequest<{ segments: Segment[]; dataset: string | null }>(
      b,
      f,
      `/hil/sessions/${enc(id)}`,
    ),
  loop: (b: string, f: Fetcher, profile: string) =>
    apiRequest<LoopView>(b, f, `/hil/loop/${enc(profile)}`),
  setBase: (b: string, f: Fetcher, profile: string, repo_id: string | null) =>
    post(b, f, `/hil/loop/${enc(profile)}/base`, { repo_id }, "设原示教集"),
  datasets: (b: string, f: Fetcher) =>
    apiRequest<{ datasets: DatasetInfo[] }>(b, f, "/hil/datasets"),
  merge: (
    b: string,
    f: Fetcher,
    profile: string,
    round: number,
    sources: string[],
  ) =>
    post<MergeJob>(
      b,
      f,
      "/hil/merge",
      { profile, round, sources },
      "合并数据集",
    ),
  train: (
    b: string,
    f: Fetcher,
    body: {
      profile: string;
      round: number;
      steps: number;
      batch_size: number;
      num_workers: number;
      device: string | null;
      precision?: Precision;
      // local：本机；cloud：推理中心「云端」那台机器（SSH）
      where?: "local" | "cloud";
    },
  ) => post<{ job_id: string }>(b, f, "/hil/train", body, "开始微调"),
  deploy: (b: string, f: Fetcher, profile: string, round: number) =>
    post<{ checkpoint: string; round: number }>(
      b,
      f,
      "/hil/deploy",
      { profile, round },
      "部署新模型",
    ),
  demoDataset: (b: string, f: Fetcher, profile: string, episodes = 6) =>
    post<{
      repo_id: string;
      episodes: number;
      frames: number;
      seconds: number;
    }>(b, f, "/hil/demo-dataset", { profile, episodes }, "生成演示示教集"),
  demoFlawed: (b: string, f: Fetcher, profile: string) =>
    post<{ checkpoint: string }>(
      b,
      f,
      "/hil/demo-flawed",
      { profile },
      "生成有缺陷的演示模型",
    ),
};

export const PHASE_META: Record<
  string,
  { label: string; color: string; ring: string; hint: string }
> = {
  autonomous: {
    label: "自主",
    color: "#0aac23",
    ring: "ring-green-500",
    hint: "策略在开；主臂卸力不动",
  },
  paused: {
    label: "暂停",
    color: "#fbb315",
    ring: "ring-yellow-400",
    hint: "从臂停住；主臂上力矩、对齐到从臂",
  },
  correcting: {
    label: "纠正",
    color: "#dc3c3d",
    ring: "ring-red-500",
    hint: "人拉主臂，从臂跟随；这段录为人工介入",
  },
  hold: {
    label: "平台暂停",
    color: "#6b7280",
    ring: "ring-gray-500",
    hint: "看门狗 / 顶栏暂停：两条臂原地保持",
  },
};

// 演示策略的标准路线路点（和 lelab/inference/demo/modeling_lelab_demo.py 的 WAYPOINTS 一致），
// 模拟臂上用"模拟人手"把主臂拉到这些位置，当作人工纠正的示范
export const DEMO_WAYPOINTS: { key: string; label: string; pose: number[] }[] =
  [
    { key: "home", label: "回零", pose: [0, -20, 30, 40, 0, 10] },
    { key: "above", label: "方块上方", pose: [-30, 5, 15, 60, 0, 70] },
    { key: "down", label: "下探", pose: [-30, 25, 0, 70, 0, 70] },
    { key: "grasp", label: "夹住", pose: [-30, 25, 0, 70, 0, 8] },
    { key: "lift", label: "抬起", pose: [-30, 0, 20, 50, 0, 8] },
    { key: "place", label: "放到右边", pose: [35, 10, 10, 60, 30, 8] },
    { key: "release", label: "松开", pose: [35, 10, 10, 60, 30, 70] },
  ];
