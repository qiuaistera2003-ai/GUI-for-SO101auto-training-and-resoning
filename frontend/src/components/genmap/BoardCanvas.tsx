// 泛化热力图的主画布：底图（固定相机的一帧）+ 示教密度 / 成功率格子 + 示教点、测试点 + 覆盖范围 + 桌面网格。
// 所有点都存成归一化画面坐标（u 向右、v 向下，0–1），这里按容器真实像素画，标记大小不随缩放变。
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Board, GenRecord } from "@/lib/genmapApi";
import { DEMO_COLOR, OUTCOME_META } from "@/lib/genmapApi";
import {
  type Analysis,
  type Space,
  type Vec2,
  circlePoly,
  densityGrid,
  successCells,
} from "@/lib/genmapMath";
import { cn } from "@/lib/utils";

export type HeatLayer = "demo" | "success" | "none";

export interface Layers {
  heat: HeatLayer;
  demos: boolean;
  tests: boolean;
  coverage: boolean;
  grid: boolean;
}

// 示教密度：单一色相（蓝），越密越亮越不透明
const DENSITY_STOPS: [number, [number, number, number], number][] = [
  [0.0, [27, 100, 190], 0],
  [0.15, [27, 100, 190], 0.25],
  [0.45, [51, 140, 237], 0.5],
  [0.75, [106, 171, 241], 0.68],
  [1.0, [204, 227, 253], 0.82],
];

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

const rampAt = (x: number): [number, number, number, number] => {
  for (let i = 1; i < DENSITY_STOPS.length; i++) {
    const [p1, c1, a1] = DENSITY_STOPS[i];
    const [p0, c0, a0] = DENSITY_STOPS[i - 1];
    if (x <= p1) {
      const t = (x - p0) / (p1 - p0);
      return [lerp(c0[0], c1[0], t), lerp(c0[1], c1[1], t), lerp(c0[2], c1[2], t), lerp(a0, a1, t)];
    }
  }
  const [, c, a] = DENSITY_STOPS[DENSITY_STOPS.length - 1];
  return [c[0], c[1], c[2], a];
};

export const DENSITY_CSS = `linear-gradient(90deg, ${DENSITY_STOPS.map(
  ([p, c, a]) => `rgba(${c[0]},${c[1]},${c[2]},${Math.max(a, 0.05)}) ${p * 100}%`,
).join(",")})`;

// 成功率格子：0% 红 → 50% 琥珀 → 100% 绿；每格都写"成功/总数"，不靠颜色单独表达
export const rateColor = (r: number) => {
  const red = [220, 60, 61];
  const mid = [251, 179, 21];
  const green = [10, 172, 35];
  const [a, b, t] = r < 0.5 ? [red, mid, r / 0.5] : [mid, green, (r - 0.5) / 0.5];
  return `rgb(${Math.round(lerp(a[0], b[0], t))},${Math.round(lerp(a[1], b[1], t))},${Math.round(
    lerp(a[2], b[2], t),
  )})`;
};

function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [w, setW] = useState(800);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(200, Math.round(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

const Marker: React.FC<{ rec: GenRecord; x: number; y: number; selected: boolean }> = ({
  rec,
  x,
  y,
  selected,
}) => {
  const ring = "#0b0f17";
  const sel = selected ? <circle cx={x} cy={y} r={11} fill="none" stroke="#fff" strokeWidth={2} /> : null;
  if (rec.kind === "demo")
    return (
      <g>
        {sel}
        <circle cx={x} cy={y} r={4.5} fill={DEMO_COLOR} stroke={ring} strokeWidth={2} />
      </g>
    );
  if (rec.outcome === "success")
    return (
      <g>
        {sel}
        <circle cx={x} cy={y} r={7} fill={OUTCOME_META.success.color} stroke={ring} strokeWidth={2} />
        <path
          d={`M${x - 3.2},${y + 0.2} l2.2,2.4 l4.2,-4.8`}
          fill="none"
          stroke="#fff"
          strokeWidth={1.8}
          strokeLinecap="round"
        />
      </g>
    );
  if (rec.outcome === "fail")
    return (
      <g>
        {sel}
        <circle cx={x} cy={y} r={7} fill={OUTCOME_META.fail.color} stroke={ring} strokeWidth={2} />
        <path
          d={`M${x - 2.8},${y - 2.8} l5.6,5.6 M${x + 2.8},${y - 2.8} l-5.6,5.6`}
          stroke="#fff"
          strokeWidth={1.8}
          strokeLinecap="round"
        />
      </g>
    );
  if (rec.outcome === "intervened")
    return (
      <g>
        {sel}
        <path
          d={`M${x},${y - 8} L${x + 8},${y} L${x},${y + 8} L${x - 8},${y} Z`}
          fill={OUTCOME_META.intervened.color}
          stroke={ring}
          strokeWidth={2}
        />
        <path d={`M${x},${y - 3.6} v3.6 M${x},${y + 2.6} v0.4`} stroke="#111" strokeWidth={1.8} strokeLinecap="round" />
      </g>
    );
  return (
    <g>
      {sel}
      <circle cx={x} cy={y} r={6} fill="#111827" stroke="#9ca3af" strokeWidth={2} strokeDasharray="3 2" />
    </g>
  );
};

export const describeRecord = (r: GenRecord, space: Space, d?: number) => {
  const kind = r.kind === "demo" ? "示教" : `测试 · ${r.outcome ? OUTCOME_META[r.outcome].label : "未判"}`;
  const pos =
    r.x !== null && r.y !== null
      ? `桌面 (${(r.x * 100).toFixed(1)}, ${(r.y * 100).toFixed(1)}) cm`
      : `画面 (${(r.u * 100).toFixed(0)}%, ${(r.v * 100).toFixed(0)}%)`;
  const src = r.source === "sim" ? "仿真真值" : r.source === "auto" ? "颜色识别 + 人工确认" : "人工标注";
  const lines = [kind, pos, src];
  if (r.dataset) lines.push(`${r.dataset} 第 ${r.episode} 条`);
  if (r.model) lines.push(`模型 ${r.model}`);
  if (d !== undefined && Number.isFinite(d)) lines.push(`离最近示教 ${d.toFixed(1)} ${space.unit}`);
  if (r.note) lines.push(r.note);
  return lines;
};

const BoardCanvas: React.FC<{
  board: Board;
  imageUrl: string | null;
  space: Space;
  analysis: Analysis;
  layers: Layers;
  coverage: number;
  cellSize: number;
  clickHint?: string | null;
  onClickUV?: (uv: Vec2) => void;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  livePoint?: Vec2 | null;
  calibPts?: Vec2[];
  // 显示范围（归一化画面坐标 [u0, v0, u1, v1]），用来"放大到有点的区域"
  view?: [number, number, number, number];
  maxHeight?: number;
  className?: string;
}> = ({
  board,
  imageUrl,
  space,
  analysis,
  layers,
  coverage,
  cellSize,
  clickHint,
  onClickUV,
  selectedId,
  onSelect,
  livePoint,
  calibPts,
  view = [0, 0, 1, 1],
  maxHeight = 640,
  className,
}) => {
  const [ref, CW] = useSize<HTMLDivElement>();
  const [u0, v0, u1, v1] = view;
  const du = u1 - u0;
  const dv = v1 - v0;
  const imgAspect = board.image ? board.image.height / board.image.width : 0.75;
  const aspect = (dv * imgAspect) / du;
  const W = Math.round(Math.min(CW, maxHeight / aspect));
  const H = Math.round(W * aspect);
  // 显示范围内的坐标（0–1）↔ 整张画面的坐标
  const toImg = useCallback((p: Vec2): Vec2 => [u0 + p[0] * du, v0 + p[1] * dv], [u0, v0, du, dv]);
  const viewSpace = useMemo<Space>(
    () => ({ ...space, toM: (p: Vec2) => space.toM(toImg(p)) }),
    [space, toImg],
  );
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ rec: GenRecord; d?: number; x: number; y: number } | null>(null);
  const [cellHover, setCellHover] = useState<{ n: number; s: number; x: number; y: number } | null>(null);

  const demoPts = useMemo(() => analysis.demos.map((d) => d.m), [analysis]);
  const gw = 128;
  const gh = Math.max(8, Math.round(gw * aspect));

  // 示教密度：小画布上算，CSS 放大时浏览器做平滑插值
  useEffect(() => {
    const cv = canvasRef.current;
    if (!cv) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    cv.width = gw;
    cv.height = gh;
    ctx.clearRect(0, 0, gw, gh);
    if (layers.heat !== "demo" || !demoPts.length) return;
    const g = densityGrid(viewSpace, demoPts, gw, gh, Math.max(coverage / 2, 0.3));
    const img = ctx.createImageData(gw, gh);
    for (let i = 0; i < g.length; i++) {
      const [r, gg, b, a] = rampAt(g[i]);
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = gg;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = Math.round(a * 255);
    }
    ctx.putImageData(img, 0, 0);
  }, [viewSpace, demoPts, gw, gh, coverage, layers.heat]);

  const cells = useMemo(
    () => (layers.heat === "success" ? successCells(space, analysis.tests, cellSize) : []),
    [layers.heat, space, analysis, cellSize],
  );

  // 桌面网格（标定过才画）：5 cm 一格，画面四角换到桌面取范围
  const gridLines = useMemo(() => {
    if (!layers.grid || !space.calibrated) return [];
    const corners = ([[0, 0], [1, 0], [1, 1], [0, 1]] as Vec2[]).map((c) => viewSpace.toM(c));
    if (corners.some((c) => !Number.isFinite(c[0]) || !Number.isFinite(c[1]))) return [];
    const clamp = (v: number) => Math.max(-300, Math.min(300, v));
    const xs = corners.map((c) => clamp(c[0]));
    const ys = corners.map((c) => clamp(c[1]));
    const step = 5;
    const lines: { a: Vec2; b: Vec2; major: boolean }[] = [];
    const [x0, x1] = [Math.floor(Math.min(...xs) / step) * step, Math.ceil(Math.max(...xs) / step) * step];
    const [y0, y1] = [Math.floor(Math.min(...ys) / step) * step, Math.ceil(Math.max(...ys) / step) * step];
    if ((x1 - x0) / step > 120 || (y1 - y0) / step > 120) return [];
    for (let x = x0; x <= x1; x += step)
      lines.push({ a: space.fromM([x, y0]), b: space.fromM([x, y1]), major: x % 10 === 0 });
    for (let y = y0; y <= y1; y += step)
      lines.push({ a: space.fromM([x0, y]), b: space.fromM([x1, y]), major: y % 10 === 0 });
    return lines;
  }, [layers.grid, space, viewSpace]);

  const P = (uv: Vec2) => [((uv[0] - u0) / du) * W, ((uv[1] - v0) / dv) * H] as const;
  const poly = (pts: Vec2[]) => pts.map((p) => P(p).join(",")).join(" ");

  const dist = useMemo(() => new Map(analysis.tests.map((t) => [t.rec.id, t.d])), [analysis]);
  const recs = board.records;

  return (
    <div className={cn("relative w-full select-none", className)} ref={ref}>
      <div
        className="relative mx-auto overflow-hidden rounded border border-gray-800 bg-gray-950"
        style={{ height: H, width: W }}
        data-testid="genmap-canvas"
      >
        {imageUrl ? (
          <img
            src={imageUrl}
            alt="底图"
            className="absolute max-w-none opacity-90"
            style={{ width: W / du, height: H / dv, left: (-u0 / du) * W, top: (-v0 / dv) * H }}
            draggable={false}
          />
        ) : (
          <div className="absolute inset-0 flex items-center justify-center p-6 text-center text-sm text-gray-500">
            {board.kind === "sim"
              ? "还没有仿真底图：连接 mujoco 档案后点「刷新底图」"
              : "还没有底图：在下面「从数据集标注」里选一条数据「设为底图」，或者上传一张俯视相机的照片"}
          </div>
        )}
        <canvas
          ref={canvasRef}
          className="pointer-events-none absolute inset-0 h-full w-full"
          style={{ imageRendering: "auto" }}
        />
        <svg
          width={W}
          height={H}
          className={cn("absolute inset-0", onClickUV ? "cursor-crosshair" : "cursor-default")}
          onClick={(e) => {
            const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
            const uv = toImg([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]);
            if (onClickUV) onClickUV(uv);
            else onSelect(null);
          }}
          onMouseLeave={() => {
            setHover(null);
            setCellHover(null);
          }}
        >
          {/* 桌面网格 */}
          {gridLines.map((l, i) => (
            <line
              key={i}
              x1={P(l.a)[0]}
              y1={P(l.a)[1]}
              x2={P(l.b)[0]}
              y2={P(l.b)[1]}
              stroke="#ffffff"
              strokeOpacity={l.major ? 0.22 : 0.1}
              strokeWidth={1}
            />
          ))}

          {/* 仿真：出生区和目标区 */}
          {board.sim && (
            <g pointerEvents="none">
              <polygon
                points={poly(
                  (
                    [
                      [board.sim.spawn[0][0], board.sim.spawn[0][1]],
                      [board.sim.spawn[1][0], board.sim.spawn[0][1]],
                      [board.sim.spawn[1][0], board.sim.spawn[1][1]],
                      [board.sim.spawn[0][0], board.sim.spawn[1][1]],
                    ] as Vec2[]
                  ).map((p) => space.fromM([p[0] * 100, p[1] * 100])),
                )}
                fill="none"
                stroke="#e5e7eb"
                strokeOpacity={0.7}
                strokeDasharray="6 4"
                strokeWidth={1.5}
              />
              {(() => {
                const s = space.fromM([board.sim.spawn[0][0] * 100, board.sim.spawn[1][1] * 100]);
                return (
                  <text x={P(s)[0] + 4} y={P(s)[1] - 6} fill="#e5e7eb" fontSize={11} className="paint-stroke">
                    「新回合（随机）」的出生区
                  </text>
                );
              })()}
              <polygon
                points={poly(
                  circlePoly(
                    space,
                    [board.sim.target.center[0] * 100, board.sim.target.center[1] * 100],
                    board.sim.target.radius * 100,
                  ),
                )}
                fill="none"
                stroke="#e5e7eb"
                strokeOpacity={0.6}
                strokeWidth={1.5}
              />
            </g>
          )}

          {/* 覆盖范围：每个示教点一个圆，整组统一透明度（重叠处不会更深） */}
          {layers.coverage && analysis.demos.length > 0 && (
            <g opacity={0.2} pointerEvents="none">
              {analysis.demos.map((d) => (
                <polygon key={d.rec.id} points={poly(circlePoly(space, d.m, coverage))} fill="#9dc8f7" />
              ))}
            </g>
          )}

          {/* 成功率格子 */}
          {cells.map((c) => {
            const [cx, cy] = P(c.center);
            return (
              <g
                key={c.key}
                onMouseMove={(e) => {
                  const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
                  setCellHover({ n: c.n, s: c.s, x: e.clientX - r.left, y: e.clientY - r.top });
                }}
                onMouseLeave={() => setCellHover(null)}
              >
                <polygon
                  points={poly(c.poly)}
                  fill={rateColor(c.s / c.n)}
                  fillOpacity={0.42}
                  stroke="#0b0f17"
                  strokeOpacity={0.6}
                  strokeWidth={2}
                />
                <text
                  x={cx}
                  y={cy + 4}
                  textAnchor="middle"
                  fontSize={12}
                  fontWeight={600}
                  fill="#fff"
                  className="paint-stroke"
                  pointerEvents="none"
                >
                  {c.s}/{c.n}
                </text>
              </g>
            );
          })}

          {/* 点 */}
          {recs.map((r) => {
            if (r.kind === "demo" && !layers.demos) return null;
            if (r.kind === "test" && !layers.tests) return null;
            const [x, y] = P([r.u, r.v]);
            return (
              <g
                key={r.id}
                className="cursor-pointer"
                data-testid={`pt-${r.kind}-${r.outcome ?? "none"}`}
                onClick={(e) => {
                  if (onClickUV) return; // 正在加点 / 放方块时，点到已有的点也当作点画面
                  e.stopPropagation();
                  onSelect(r.id);
                }}
                onMouseEnter={() => setHover({ rec: r, d: dist.get(r.id), x, y })}
                onMouseLeave={() => setHover(null)}
              >
                <circle cx={x} cy={y} r={12} fill="transparent" />
                <Marker rec={r} x={x} y={y} selected={r.id === selectedId} />
              </g>
            );
          })}

          {/* 仿真里方块现在的位置 */}
          {livePoint && (
            <g pointerEvents="none" data-testid="genmap-live">
              <circle cx={P(livePoint)[0]} cy={P(livePoint)[1]} r={13} fill="none" stroke="#fff" strokeWidth={2}>
                <animate attributeName="r" values="10;16;10" dur="1.6s" repeatCount="indefinite" />
                <animate attributeName="opacity" values="1;0.4;1" dur="1.6s" repeatCount="indefinite" />
              </circle>
              <text x={P(livePoint)[0] + 16} y={P(livePoint)[1] - 10} fill="#fff" fontSize={11} className="paint-stroke">
                方块现在在这
              </text>
            </g>
          )}

          {/* 标定：点过的角 */}
          {calibPts && calibPts.length > 0 && (
            <g pointerEvents="none">
              {calibPts.length > 1 && (
                <polyline
                  points={poly(calibPts.length === 4 ? [...calibPts, calibPts[0]] : calibPts)}
                  fill="none"
                  stroke="#fbb315"
                  strokeWidth={2}
                />
              )}
              {calibPts.map((p, i) => (
                <g key={i}>
                  <circle cx={P(p)[0]} cy={P(p)[1]} r={8} fill="#fbb315" stroke="#111" strokeWidth={2} />
                  <text x={P(p)[0]} y={P(p)[1] + 4} textAnchor="middle" fontSize={10} fontWeight={700} fill="#111">
                    {i + 1}
                  </text>
                </g>
              ))}
            </g>
          )}
        </svg>

        {clickHint && (
          <div className="pointer-events-none absolute left-2 top-2 rounded bg-black/75 px-2 py-1 text-xs text-amber-300">
            {clickHint}
          </div>
        )}

        {hover && (
          <div
            className="pointer-events-none absolute z-10 max-w-[16rem] rounded border border-gray-700 bg-gray-900/95 px-2 py-1.5 text-xs text-gray-200 shadow-lg"
            style={{
              left: Math.min(hover.x + 14, W - 200),
              top: Math.max(4, hover.y - 10),
            }}
          >
            {describeRecord(hover.rec, space, hover.d).map((l, i) => (
              <div key={i} className={i === 0 ? "font-semibold text-white" : "text-gray-400"}>
                {l}
              </div>
            ))}
          </div>
        )}
        {cellHover && !hover && (
          <div
            className="pointer-events-none absolute z-10 rounded border border-gray-700 bg-gray-900/95 px-2 py-1 text-xs text-gray-200"
            style={{ left: Math.min(cellHover.x + 14, W - 160), top: cellHover.y + 10 }}
          >
            这一格：测了 {cellHover.n} 次，成功 {cellHover.s} 次（{Math.round((100 * cellHover.s) / cellHover.n)}%）
          </div>
        )}
      </div>
    </div>
  );
};

export default BoardCanvas;
