// 泛化热力图的接口类型与调用。后端见 lelab/genmap/api.py。
import { Fetcher, apiRequest } from "./apiClient";

export type PointKind = "demo" | "test";
export type Outcome = "success" | "fail" | "intervened";
export type PointSource = "sim" | "manual" | "auto";

export interface GenRecord {
  id: string;
  kind: PointKind;
  u: number;
  v: number;
  x: number | null;
  y: number | null;
  outcome: Outcome | null;
  source: PointSource;
  dataset: string | null;
  episode: number | null;
  model: string | null;
  note: string | null;
  sim_uid: string | null;
  t: number;
}

export interface Calibration {
  img_pts: [number, number][] | null;
  rect_m: [number, number] | null;
  H: number[][];
  Hinv: number[][];
  exact?: boolean;
  camera?: string;
}

export interface Board {
  id: string;
  name: string;
  kind: "sim" | "real";
  created_at: number;
  updated_at: number;
  camera: string | null;
  image: { width: number; height: number; rev: number; source: string } | null;
  calib: Calibration | null;
  sim: {
    profile: string;
    scene: string;
    spawn: [[number, number], [number, number]];
    target: { center: [number, number]; radius: number };
  } | null;
  coverage_cm: number;
  records: GenRecord[];
}

export interface BoardSummary {
  id: string;
  name: string;
  kind: "sim" | "real";
  updated_at: number;
  demos: number;
  tests: number;
  successes: number;
  calibrated: boolean;
  has_image: boolean;
  profile: string | null;
}

export interface RecordIn {
  kind: PointKind;
  u: number;
  v: number;
  outcome?: Outcome | null;
  source?: PointSource;
  dataset?: string | null;
  episode?: number | null;
  model?: string | null;
  note?: string | null;
}

export interface DetectResult {
  episode: number;
  u: number | null;
  v: number | null;
  score: number;
  area_frac?: number;
  error?: string;
}

const post = <T>(b: string, f: Fetcher, path: string, body: unknown, action: string) =>
  apiRequest<T>(b, f, path, { method: "POST", body, action });

const enc = encodeURIComponent;

export const genmapApi = {
  boards: (b: string, f: Fetcher) =>
    apiRequest<{ boards: BoardSummary[] }>(b, f, "/genmap/boards"),
  board: (b: string, f: Fetcher, id: string) =>
    apiRequest<Board>(b, f, `/genmap/boards/${enc(id)}`),
  createBoard: (b: string, f: Fetcher, name: string) =>
    post<Board>(b, f, "/genmap/boards", { name }, "新建图板"),
  patchBoard: (b: string, f: Fetcher, id: string, body: { name?: string; coverage_cm?: number }) =>
    apiRequest<Board>(b, f, `/genmap/boards/${enc(id)}`, { method: "PATCH", body, action: "修改图板" }),
  deleteBoard: (b: string, f: Fetcher, id: string) =>
    apiRequest<unknown>(b, f, `/genmap/boards/${enc(id)}`, { method: "DELETE", action: "删除图板" }),
  imageUrl: (b: string, board: Board) =>
    `${b}/genmap/boards/${enc(board.id)}/image.jpg?rev=${board.image?.rev ?? 0}`,
  setImage: (
    b: string,
    f: Fetcher,
    id: string,
    body:
      | { source: "dataset"; repo_id: string; episode: number; camera: string; frame_index?: number }
      | { source: "sim" }
      | { source: "upload"; data_b64: string },
  ) => post<Board>(b, f, `/genmap/boards/${enc(id)}/image`, body, "设置底图"),
  calibrate: (b: string, f: Fetcher, id: string, img_pts: [number, number][], width_mm: number, height_mm: number) =>
    post<Board>(b, f, `/genmap/boards/${enc(id)}/calibration`, { img_pts, width_mm, height_mm }, "标定"),
  uncalibrate: (b: string, f: Fetcher, id: string) =>
    apiRequest<Board>(b, f, `/genmap/boards/${enc(id)}/calibration`, { method: "DELETE", action: "取消标定" }),
  addRecords: (b: string, f: Fetcher, id: string, records: RecordIn[]) =>
    post<Board>(b, f, `/genmap/boards/${enc(id)}/records`, { records }, "加点"),
  patchRecord: (
    b: string,
    f: Fetcher,
    id: string,
    rid: string,
    body: { kind?: PointKind; outcome?: Outcome; clear_outcome?: boolean; u?: number; v?: number; model?: string; note?: string },
  ) =>
    apiRequest<Board>(b, f, `/genmap/boards/${enc(id)}/records/${enc(rid)}`, {
      method: "PATCH",
      body,
      action: "修改点",
    }),
  deleteRecords: (b: string, f: Fetcher, id: string, body: { ids?: string[]; kind?: "demo" | "test" | "all" }) =>
    post<Board>(b, f, `/genmap/boards/${enc(id)}/records/delete`, body, "删除点"),
  simSync: (b: string, f: Fetcher, refresh_image = false) =>
    post<{ live_profile: string | null; synced: { board_id: string; added: number; profile: string }[] }>(
      b,
      f,
      "/genmap/sim/sync",
      { refresh_image },
      "同步仿真回合",
    ),
  simPlaceAt: (b: string, f: Fetcher, x: number, y: number) =>
    post<{ sim: { episode: number; cube?: [number, number] } }>(
      b,
      f,
      "/platform/sim/reset",
      { x, y },
      "把方块放到这里",
    ),
  sampleColor: (
    b: string,
    f: Fetcher,
    body: { repo_id: string; episode: number; camera: string; u: number; v: number },
  ) => post<{ hsv: [number, number, number]; rgb: [number, number, number] }>(b, f, "/genmap/sample-color", body, "取色"),
  detect: (
    b: string,
    f: Fetcher,
    body: { repo_id: string; camera: string; episodes: number[]; hsv: number[]; tol_h?: number },
  ) => post<{ results: DetectResult[]; found: number }>(b, f, "/genmap/detect", body, "自动找方块"),
};

export const OUTCOME_META: Record<Outcome, { label: string; color: string }> = {
  success: { label: "成功", color: "#0aac23" },
  fail: { label: "失败", color: "#dc3c3d" },
  intervened: { label: "有人接管", color: "#fbb315" },
};

export const DEMO_COLOR = "#338ced";
