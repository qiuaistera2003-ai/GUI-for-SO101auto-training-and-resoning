import { describe, expect, it } from "vitest";
import { analyze, applyH, densityGrid, makeSpace, successCells } from "./genmapMath";
import type { Board, GenRecord } from "./genmapApi";

const rec = (p: Partial<GenRecord>): GenRecord => ({
  id: Math.random().toString(36).slice(2),
  kind: "test",
  u: 0.5,
  v: 0.5,
  x: null,
  y: null,
  outcome: null,
  source: "manual",
  dataset: null,
  episode: null,
  model: null,
  note: null,
  sim_uid: null,
  t: 0,
  ...p,
});

const board = (calib: Board["calib"] = null): Pick<Board, "calib" | "image"> => ({
  calib,
  image: { width: 400, height: 300, rev: 1, source: "x" },
});

describe("genmapMath", () => {
  it("未标定：画面坐标按宽度百分比，竖直方向按真实比例", () => {
    const s = makeSpace(board());
    expect(s.unit).toBe("% 宽");
    expect(s.toM([1, 1])).toEqual([100, 75]);
    const back = s.fromM(s.toM([0.3, 0.7]));
    expect(back[0]).toBeCloseTo(0.3);
    expect(back[1]).toBeCloseTo(0.7);
  });

  it("标定过：用单应换到桌面 cm", () => {
    // 画面 (u, v) → 桌面 (0.5u, 0.4v) 米
    const H = [
      [0.5, 0, 0],
      [0, 0.4, 0],
      [0, 0, 1],
    ];
    const Hinv = [
      [2, 0, 0],
      [0, 2.5, 0],
      [0, 0, 1],
    ];
    expect(applyH(H, [1, 1])).toEqual([0.5, 0.4]);
    const s = makeSpace(board({ H, Hinv, img_pts: null, rect_m: null }));
    expect(s.toM([1, 1])).toEqual([50, 40]);
    // 有真值（x, y）的记录直接用真值
    const a = analyze(s, [rec({ kind: "demo", x: 0.1, y: 0.1 }), rec({ x: 0.13, y: 0.14, outcome: "success" })], 3);
    expect(a.tests[0].d).toBeCloseTo(5);
    expect(a.outside).toEqual({ n: 1, s: 1 });
  });

  it("覆盖内 / 外成功率和按距离分组", () => {
    const s = makeSpace(board());
    const recs = [
      rec({ kind: "demo", u: 0.5, v: 0.5 }),
      rec({ u: 0.51, v: 0.5, outcome: "success" }), // 1% 宽
      rec({ u: 0.52, v: 0.5, outcome: "fail" }), // 2%
      rec({ u: 0.7, v: 0.5, outcome: "fail" }), // 20%
      rec({ u: 0.71, v: 0.5, outcome: "intervened" }), // 21%，算没成功
      rec({ u: 0.9, v: 0.5, outcome: null }), // 没判：不进统计
    ];
    const a = analyze(s, recs, 5, 5, 5);
    expect(a.inside).toEqual({ n: 2, s: 1 });
    expect(a.outside).toEqual({ n: 2, s: 0 });
    expect(a.judged.length).toBe(4);
    expect(a.bins[0]).toMatchObject({ n: 2, s: 1 });
    expect(a.bins[4]).toMatchObject({ n: 2, s: 0, hi: Infinity });

    const cells = successCells(s, a.tests, 10);
    expect(cells.reduce((t, c) => t + c.n, 0)).toBe(4);
    expect(cells.find((c) => c.key === "5,3")).toMatchObject({ n: 2, s: 1 });
  });

  it("示教密度在示教点处最大、远处趋近 0", () => {
    const s = makeSpace(board());
    const g = densityGrid(s, [s.toM([0.25, 0.5])], 20, 10, 3);
    const at = (u: number, v: number) => g[Math.floor(v * 10) * 20 + Math.floor(u * 20)];
    expect(Math.max(...g)).toBeCloseTo(1);
    expect(at(0.25, 0.5)).toBeGreaterThan(0.5);
    expect(at(0.9, 0.5)).toBeLessThan(1e-3);
  });
});
