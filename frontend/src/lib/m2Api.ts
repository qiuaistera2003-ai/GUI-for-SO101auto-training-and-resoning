// M2（主从臂分别操控 + 双臂三维）的接口与类型。后端见 lelab/control/api_m2.py、m2_modes.py。
import { Fetcher, apiRequest } from "./apiClient";
import type { JointMap, PlatformStatus, Telemetry } from "./platformApi";

export type Vec3 = [number, number, number];

export interface M2Extra {
  mode: string;
  arm: "follower" | "leader";
  goal: JointMap;
  setpoint: JointMap;
  leader_setpoint?: JointMap;
  moving: boolean;
  remaining_deg: number;
  speed: number;
  ee_goal: Vec3 | null;
  ik?: { ok: boolean; pos_err_mm: number; reason: string } | null;
  limit_hits?: string[];
  pose_name?: string;
  arrived?: boolean;
}

/** M2 在 M1 遥测上新增的字段（process.py 的 _telemetry）。 */
export interface TelemetryM2 extends Telemetry {
  leader_target?: JointMap | null;
  leader_guard?: { limit: string[]; step: string[]; rejected: string | null };
  torque?: { follower: boolean; leader: boolean };
  ee?: { follower: Vec3 | null; leader: Vec3 | null };
}

export const m2Of = (t: Telemetry | null | undefined): M2Extra | null =>
  ((t?.extra as Record<string, unknown> | undefined)?.m2 as M2Extra) ?? null;

export interface SavedPose {
  joints: JointMap;
  arm: "follower" | "leader";
  source: string;
  backend: string;
  saved_at: string;
}

export const M2_MODES = [
  "follower_jog",
  "leader_jog",
  "reverse_mirror",
  "freeze",
  "go_home",
] as const;

/** 末端点动方向。基座坐标：+X 向前（臂伸出的方向）、+Y 向左（站在臂后面看）、+Z 向上。 */
export const CART_DIRS: { key: string; label: string; d: Vec3 }[] = [
  { key: "fwd", label: "前", d: [1, 0, 0] },
  { key: "back", label: "后", d: [-1, 0, 0] },
  { key: "left", label: "左", d: [0, 1, 0] },
  { key: "right", label: "右", d: [0, -1, 0] },
  { key: "up", label: "上", d: [0, 0, 1] },
  { key: "down", label: "下", d: [0, 0, -1] },
];

/** LeRobot 读数（度；夹爪 0–100 也按度）→ URDF 关节弧度。和 LeLab teleoperate.py 一致。 */
export const degToUrdf = (deg: number) => (deg * Math.PI) / 180;

/** 主从关节误差的颜色分级（度）。 */
export const ERR_LEVELS = { ok: 3, warn: 10 };
export const errColor = (errDeg: number) =>
  errDeg < ERR_LEVELS.ok
    ? "#38bdf8"
    : errDeg < ERR_LEVELS.warn
      ? "#f59e0b"
      : "#ef4444";

const post = <T>(
  b: string,
  f: Fetcher,
  path: string,
  body: unknown,
  action: string,
) => apiRequest<T>(b, f, path, { method: "POST", body, action });

export const m2Api = {
  cmd: (
    b: string,
    f: Fetcher,
    mode: string,
    name: string,
    args: Record<string, unknown> = {},
  ) =>
    post<{ ok: boolean; result: Record<string, unknown> | null }>(
      b,
      f,
      "/platform/m2/cmd",
      { mode, name, args },
      "操作",
    ),
  leaderTorque: (b: string, f: Fetcher, enabled: boolean) =>
    post<PlatformStatus>(
      b,
      f,
      "/platform/m2/leader_torque",
      { enabled },
      enabled ? "主臂上力矩" : "主臂卸力",
    ),
  poses: (b: string, f: Fetcher, profile?: string) =>
    apiRequest<{ profile: string | null; poses: Record<string, SavedPose> }>(
      b,
      f,
      `/platform/m2/poses${profile ? `?profile=${encodeURIComponent(profile)}` : ""}`,
    ),
  savePose: (b: string, f: Fetcher, name: string, arm: "follower" | "leader") =>
    post<{ name: string; pose: SavedPose }>(
      b,
      f,
      "/platform/m2/poses",
      { name, arm },
      "保存位姿",
    ),
  deletePose: (b: string, f: Fetcher, name: string, profile?: string) =>
    apiRequest<{ deleted: boolean }>(
      b,
      f,
      `/platform/m2/poses/${encodeURIComponent(name)}${profile ? `?profile=${encodeURIComponent(profile)}` : ""}`,
      { method: "DELETE", action: "删除位姿" },
    ),
  goHome: (b: string, f: Fetcher, name: string, speed: number) =>
    post<PlatformStatus>(
      b,
      f,
      "/platform/m2/go_home",
      { name, speed },
      "回安全位",
    ),
};
