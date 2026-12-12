// SO101 平台（M1 骨架）的接口类型与调用。后端见 lelab/control/api.py。
import { Fetcher, apiRequest } from "./apiClient";

export type Lifecycle = "idle" | "starting" | "running" | "stopping" | "fault";
export type CombinedState =
  | "idle"
  | "starting"
  | "stopping"
  | "fault"
  | "active"
  | "paused"
  | "estop";

export interface ControlSnapshot {
  phase: "active" | "paused" | "estop";
  mode: string;
  resume_to: string | null;
  pause_reason: string | null;
  estop_reason: string | null;
}

export interface ArmSettings {
  port: string;
  calibration: string;
}

export interface SafetySettings {
  joint_limits: Record<string, [number, number]>;
  max_step: Record<string, number>;
  operator_timeout_ms: number;
  require_operator: boolean;
  server_timeout_ms: number;
  read_fail_pause: number;
  read_fail_fault: number;
  obs_stale_ms: number;
  estop_action: "hold" | "torque_off";
  disconnect_torque_off: boolean;
  orphan_timeout_s: number;
}

export interface Profile {
  name: string;
  backend: "sim" | "fakebus" | "real" | "mujoco";
  description: string;
  follower: ArmSettings;
  leader: ArmSettings | null;
  fps: number;
  telemetry_hz: number;
  safety: SafetySettings;
  sim: {
    leader_script: boolean;
    // 只给 mujoco 后端用
    scene?: string;
    randomize?: boolean;
    seed?: number | null;
  };
  extensions: Record<string, unknown>;
}

export interface PlatformStatus {
  lifecycle: Lifecycle;
  state: CombinedState;
  control: ControlSnapshot | null;
  profile: Profile | null;
  fault: string | null;
  pid: number | null;
  started_at: number | null;
  legacy_owner: string | null;
  operator: { ok: boolean; clients: number; rtt_ms: number | null };
  status_seq: number;
}

export type JointMap = Record<string, number>;

export interface Telemetry {
  v: number;
  t: number;
  tick: number;
  state: ControlSnapshot;
  follower: JointMap | null;
  leader: JointMap | null;
  target: JointMap | null;
  tracking_error: JointMap | null;
  guard: { limit: string[]; step: string[]; rejected: string | null };
  loop: {
    fps_target: number;
    hz: number;
    period_p95_ms: number;
    read_ms: number;
    overruns: number;
    read_fail: number;
  };
  watchdog: {
    operator_ok: boolean;
    operator_required: boolean;
    server_ok: boolean;
    server_hb_age_ms: number;
  };
  hw: Record<string, unknown>;
  extra: Record<string, unknown>;
}

export interface PlatformEvent {
  seq: number;
  t: number;
  level: "info" | "warn" | "error";
  msg: string;
  source: string;
}

export interface ModeInfo {
  name: string;
  label: string;
  description: string;
  needs_leader: boolean;
  requires_operator: boolean;
  module: string;
}

export interface EquivalentCommand {
  mode: string;
  argv: string[] | null;
  shell: string | null;
  notes: string[];
}

export const MOTORS = [
  "shoulder_pan",
  "shoulder_lift",
  "elbow_flex",
  "wrist_flex",
  "wrist_roll",
  "gripper",
] as const;

export const MOTOR_LABELS: Record<string, string> = {
  shoulder_pan: "底座旋转",
  shoulder_lift: "大臂",
  elbow_flex: "小臂",
  wrist_flex: "腕俯仰",
  wrist_roll: "腕旋转",
  gripper: "夹爪",
};

// MuJoCo 仿真（lelab/control/api_sim.py）
export interface SimSceneInfo {
  name: string;
  title: string;
  description: string;
  task: string;
  cameras: string[];
}

export interface SimStatus {
  scene: string;
  title: string;
  task: string;
  t: number;
  episode: number;
  episode_t: number;
  successes: number;
  torque: boolean;
  cameras: string[];
  cube?: [number, number, number];
  // 这一回合人 / 策略各开了几秒（泛化热力图按这个分示教 / 测试）
  drive_s?: { human?: number; policy?: number };
  in_zone?: boolean;
  lifted?: boolean;
  max_lift_mm?: number;
  success?: boolean;
}

export const isMujocoSession = (status: PlatformStatus | null) =>
  status?.lifecycle === "running" && status.profile?.backend === "mujoco";

const post = <T>(
  b: string,
  f: Fetcher,
  path: string,
  body?: unknown,
  action?: string,
) => apiRequest<T>(b, f, path, { method: "POST", body: body ?? {}, action });

export const platformApi = {
  profiles: (b: string, f: Fetcher) =>
    apiRequest<{ profiles: Profile[] }>(b, f, "/platform/profiles"),
  saveProfile: (b: string, f: Fetcher, p: Profile) =>
    apiRequest<Profile>(
      b,
      f,
      `/platform/profiles/${encodeURIComponent(p.name)}`,
      {
        method: "PUT",
        body: p,
        action: "保存档案",
      },
    ),
  modes: (b: string, f: Fetcher) =>
    apiRequest<{ modes: ModeInfo[] }>(b, f, "/platform/modes"),
  command: (b: string, f: Fetcher, profile: string, mode: string) =>
    apiRequest<EquivalentCommand>(
      b,
      f,
      `/platform/command?profile=${encodeURIComponent(profile)}&mode=${encodeURIComponent(mode)}`,
    ),
  start: (b: string, f: Fetcher, profile: string) =>
    post<PlatformStatus>(b, f, "/platform/session/start", { profile }, "连接"),
  stop: (b: string, f: Fetcher) =>
    post<PlatformStatus>(b, f, "/platform/session/stop", {}, "断开"),
  setMode: (
    b: string,
    f: Fetcher,
    mode: string,
    args: Record<string, unknown> = {},
  ) => post<PlatformStatus>(b, f, "/platform/mode", { mode, args }, "切换模式"),
  pause: (b: string, f: Fetcher) =>
    post<PlatformStatus>(b, f, "/platform/pause", {}, "暂停"),
  resume: (b: string, f: Fetcher) =>
    post<PlatformStatus>(b, f, "/platform/resume", {}, "继续"),
  estop: (b: string, f: Fetcher, reason = "user") =>
    post<{ control: string | null; elapsed_ms: number }>(
      b,
      f,
      "/platform/estop",
      { reason },
      "急停",
    ),
  resetEstop: (b: string, f: Fetcher) =>
    post<PlatformStatus>(b, f, "/platform/estop/reset", {}, "解除急停"),
  resetFault: (b: string, f: Fetcher) =>
    post<PlatformStatus>(b, f, "/platform/fault/reset", {}, "故障复位"),
  sim: (
    b: string,
    f: Fetcher,
    kind: string,
    duration_s = 2,
    args: Record<string, unknown> = {},
  ) =>
    post<PlatformStatus>(
      b,
      f,
      "/platform/sim",
      { kind, duration_s, args },
      "模拟故障",
    ),
  simInfo: (b: string, f: Fetcher) =>
    apiRequest<{ mujoco: string | null; scenes: SimSceneInfo[] }>(
      b,
      f,
      "/platform/sim/info",
    ),
  simReset: (b: string, f: Fetcher, randomize?: boolean) =>
    post<{ sim: { episode: number; cube?: [number, number] } }>(
      b,
      f,
      "/platform/sim/reset",
      randomize === undefined ? {} : { randomize },
      "重置场景",
    ),
  simPlaceCube: (b: string, f: Fetcher, where = "target") =>
    post<unknown>(b, f, "/platform/sim/place_cube", { where }, "放置方块"),
  simStreamUrl: (
    b: string,
    camera: string,
    width = 640,
    height = 480,
    fps = 10,
  ) =>
    `${b}/platform/sim/stream.mjpg?camera=${encodeURIComponent(camera)}&width=${width}&height=${height}&fps=${fps}`,
};
