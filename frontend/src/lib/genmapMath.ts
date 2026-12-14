// 泛化热力图的计算：坐标空间、示教密度（核密度）、离最近示教点的距离、成功率格子。
// 全在浏览器里算（点数通常几十到几百），后端只存点。
import type { Board, GenRecord } from "./genmapApi";

export type Vec2 = [number, number];

export const applyH = (H: number[][], [u, v]: Vec2): Vec2 => {
  const x = H[0][0] * u + H[0][1] * v + H[0][2];
  const y = H[1][0] * u + H[1][1] * v + H[1][2];
  const w = H[2][0] * u + H[2][1] * v + H[2][2];
  return [x / w, y / w];
};

/**
 * "度量空间"：算距离、密度、格子都在这里。
 * - 标定过（或仿真）：桌面坐标，单位 cm；
 * - 没标定：画面坐标，单位"画面宽度的 %"（横竖按真实像素比例，不会被拉伸）。
 */
export interface Space {
  calibrated: boolean;
  unit: string;
  toM: (uv: Vec2) => Vec2;
  fromM: (m: Vec2) => Vec2;
}

export const makeSpace = (board: Pick<Board, "calib" | "image">): Space => {
  const cal = board.calib;
  if (cal) {
    return {
      calibrated: true,
      unit: "cm",
      toM: (uv) => {
        const [x, y] = applyH(cal.H, uv);
        return [x * 100, y * 100];
      },
      fromM: ([mx, my]) => applyH(cal.Hinv, [mx / 100, my / 100]),
    };
  }
  const aspect = board.image ? board.image.height / board.image.width : 0.75;
  return {
    calibrated: false,
    unit: "% 宽",
    toM: ([u, v]) => [u * 100, v * 100 * aspect],
    fromM: ([mx, my]) => [mx / 100, my / 100 / aspect],
  };
};

/** 记录在度量空间里的位置：有桌面真值（仿真 / 标定）就用它，否则由画面坐标换算。 */
export const recordM = (space: Space, r: GenRecord): Vec2 =>
  space.calibrated && r.x !== null && r.y !== null ? [r.x * 100, r.y * 100] : space.toM([r.u, r.v]);

const dist = (a: Vec2, b: Vec2) => Math.hypot(a[0] - b[0], a[1] - b[1]);

export const nearestDist = (p: Vec2, pts: Vec2[]): number => {
  let best = Infinity;
  for (const q of pts) best = Math.min(best, dist(p, q));
  return best;
};

export interface TestWithDist {
  rec: GenRecord;
  m: Vec2;
  d: number; // 离最近示教点（度量单位）
}

export interface Analysis {
  demos: { rec: GenRecord; m: Vec2 }[];
  tests: TestWithDist[];
  judged: TestWithDist[]; // 有结果的测试
  success: number;
  inside: { n: number; s: number };
  outside: { n: number; s: number };
  bins: { lo: number; hi: number; n: number; s: number }[];
}

export const isSuccess = (r: GenRecord) => r.outcome === "success";

export const analyze = (
  space: Space,
  records: GenRecord[],
  coverage: number,
  binWidth = coverage,
  nBins = 5,
): Analysis => {
  const demos = records.filter((r) => r.kind === "demo").map((rec) => ({ rec, m: recordM(space, rec) }));
  const demoPts = demos.map((d) => d.m);
  const tests = records
    .filter((r) => r.kind === "test")
    .map((rec) => {
      const m = recordM(space, rec);
      return { rec, m, d: nearestDist(m, demoPts) };
    });
  const judged = tests.filter((t) => t.rec.outcome !== null);
  const inside = { n: 0, s: 0 };
  const outside = { n: 0, s: 0 };
  const bins = Array.from({ length: nBins }, (_, i) => ({
    lo: i * binWidth,
    hi: i === nBins - 1 ? Infinity : (i + 1) * binWidth,
    n: 0,
    s: 0,
  }));
  for (const t of judged) {
    const ok = isSuccess(t.rec) ? 1 : 0;
    const side = t.d <= coverage ? inside : outside;
    side.n += 1;
    side.s += ok;
    if (Number.isFinite(t.d)) {
      const b = bins[Math.min(nBins - 1, Math.floor(t.d / binWidth))];
      b.n += 1;
      b.s += ok;
    }
  }
  return {
    demos,
    tests,
    judged,
    success: judged.filter((t) => isSuccess(t.rec)).length,
    inside,
    outside,
    bins,
  };
};

/**
 * 示教密度：画面上 gw × gh 个格点，每个格点换到度量空间，对示教点做高斯核求和，最后按最大值归一到 0–1。
 * sigma 用度量单位（cm 或 % 宽），默认取覆盖半径的一半，"覆盖半径以内"大约是 2 个标准差。
 */
export const densityGrid = (
  space: Space,
  demoPts: Vec2[],
  gw: number,
  gh: number,
  sigma: number,
): Float32Array => {
  const out = new Float32Array(gw * gh);
  if (!demoPts.length) return out;
  const k = 1 / (2 * sigma * sigma);
  let max = 0;
  for (let j = 0; j < gh; j++) {
    for (let i = 0; i < gw; i++) {
      const m = space.toM([(i + 0.5) / gw, (j + 0.5) / gh]);
      if (!Number.isFinite(m[0]) || !Number.isFinite(m[1])) continue;
      let s = 0;
      for (const p of demoPts) {
        const dx = m[0] - p[0];
        const dy = m[1] - p[1];
        s += Math.exp(-(dx * dx + dy * dy) * k);
      }
      out[j * gw + i] = s;
      if (s > max) max = s;
    }
  }
  if (max > 0) for (let i = 0; i < out.length; i++) out[i] /= max;
  return out;
};

export interface Cell {
  key: string;
  n: number;
  s: number;
  poly: Vec2[]; // 画面坐标（归一化）
  center: Vec2;
}

/** 成功率格子：度量空间里按 size 分格，每格统计测试次数和成功次数。格子画回画面时是四边形（有透视）。 */
export const successCells = (space: Space, tests: TestWithDist[], size: number): Cell[] => {
  const map = new Map<string, Cell>();
  for (const t of tests) {
    if (t.rec.outcome === null) continue;
    const i = Math.floor(t.m[0] / size);
    const j = Math.floor(t.m[1] / size);
    const key = `${i},${j}`;
    let c = map.get(key);
    if (!c) {
      const corners: Vec2[] = [
        [i * size, j * size],
        [(i + 1) * size, j * size],
        [(i + 1) * size, (j + 1) * size],
        [i * size, (j + 1) * size],
      ];
      c = {
        key,
        n: 0,
        s: 0,
        poly: corners.map((p) => space.fromM(p)),
        center: space.fromM([(i + 0.5) * size, (j + 0.5) * size]),
      };
      map.set(key, c);
    }
    c.n += 1;
    c.s += isSuccess(t.rec) ? 1 : 0;
  }
  return [...map.values()];
};

/** 以度量空间里的圆（半径 r）画回画面：返回多边形顶点（归一化画面坐标）。 */
export const circlePoly = (space: Space, c: Vec2, r: number, n = 28): Vec2[] =>
  Array.from({ length: n }, (_, k) => {
    const a = (k / n) * Math.PI * 2;
    return space.fromM([c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)]);
  });

export const pct = (s: number, n: number) => (n ? `${Math.round((100 * s) / n)}%` : "—");
