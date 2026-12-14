import React, { useEffect, useMemo, useRef, useState } from "react";

/** 量容器宽度，SVG 按真实像素画（文字不会被拉伸）。 */
function useWidth<T extends HTMLElement>(fallback = 600) {
  const ref = useRef<T>(null);
  const [w, setW] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) =>
      setW(Math.max(120, Math.round(e.contentRect.width))),
    );
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

/**
 * 推理中心的几张小图。全部用 SVG 自己画（10 Hz 更新，量不大），深色背景配色：
 * 系列色按固定顺序（蓝、橙、青），状态色只用于"可行 / 警告 / 危险"，文字一律用灰阶文字色。
 */
export const C = {
  s1: "#338ced", // 系列 1：蓝
  s2: "#e76624", // 系列 2：橙
  s3: "#00a888", // 系列 3：青
  good: "#0aac23",
  warn: "#fbb315",
  bad: "#dc3c3d",
  text: "#efefef",
  text2: "#9c9c9c",
  grid: "#2a2a2a",
  axis: "#444444",
};

export interface Series {
  name: string;
  color: string;
  dash?: string;
  points: [number, number][];
}

const niceTicks = (lo: number, hi: number, n = 4): number[] => {
  if (!isFinite(lo) || !isFinite(hi) || hi <= lo) return [lo];
  const raw = (hi - lo) / n;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step)
    out.push(+v.toFixed(6));
  return out;
};

const fmt = (v: number) =>
  Math.abs(v) >= 100
    ? v.toFixed(0)
    : Math.abs(v) >= 10
      ? v.toFixed(1)
      : v.toFixed(2);

/**
 * 通用折线图：一条 y 轴；悬停时竖线 + 提示框列出各系列在最近 x 处的值。
 * 两条以上系列时上方有图例（颜色 + 名称，不只靠颜色区分：虚线 / 实线也不同）。
 */
export const LineChart: React.FC<{
  series: Series[];
  height?: number;
  xLabel?: (x: number) => string;
  yUnit?: string;
  yMin?: number;
  yMax?: number;
  vlines?: { x: number; label: string; color?: string }[];
  hlines?: { y: number; label: string; color?: string }[];
  empty?: string;
  testId?: string;
}> = ({
  series,
  height = 140,
  xLabel = (x) => fmt(x),
  yUnit = "",
  yMin,
  yMax,
  vlines = [],
  hlines = [],
  empty = "暂无数据",
  testId,
}) => {
  const ref = useRef<SVGSVGElement>(null);
  const [box, W] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const H = height;
  const m = { l: 40, r: 10, t: 8, b: 20 };

  const all = series.flatMap((s) => s.points);
  const dom = useMemo(() => {
    if (!all.length) return null;
    let x0 = Math.min(...all.map((p) => p[0]));
    let x1 = Math.max(...all.map((p) => p[0]));
    let y0 =
      yMin ?? Math.min(...all.map((p) => p[1]), ...hlines.map((h) => h.y));
    let y1 =
      yMax ?? Math.max(...all.map((p) => p[1]), ...hlines.map((h) => h.y));
    if (x1 === x0) x1 = x0 + 1;
    if (y1 - y0 < 1e-6) {
      y0 -= 1;
      y1 += 1;
    }
    const pad = (y1 - y0) * 0.08;
    if (yMin === undefined) y0 -= pad;
    if (yMax === undefined) y1 += pad;
    for (const v of vlines) {
      x0 = Math.min(x0, v.x);
      x1 = Math.max(x1, v.x);
    }
    return { x0, x1, y0, y1 };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    JSON.stringify(all),
    yMin,
    yMax,
    JSON.stringify(vlines),
    JSON.stringify(hlines),
  ]);

  if (!dom)
    return (
      <div
        className="flex items-center justify-center text-xs text-gray-500"
        style={{ height }}
        data-testid={testId}
        ref={box}
      >
        {empty}
      </div>
    );

  const sx = (x: number) =>
    m.l + ((x - dom.x0) / (dom.x1 - dom.x0)) * (W - m.l - m.r);
  const sy = (y: number) =>
    m.t + (1 - (y - dom.y0) / (dom.y1 - dom.y0)) * (H - m.t - m.b);
  const yt = niceTicks(dom.y0, dom.y1, 3);
  const xt = niceTicks(dom.x0, dom.x1, 5);

  const onMove = (e: React.MouseEvent) => {
    const r = ref.current?.getBoundingClientRect();
    if (!r) return;
    const px = ((e.clientX - r.left) / r.width) * W;
    const x = dom.x0 + ((px - m.l) / (W - m.l - m.r)) * (dom.x1 - dom.x0);
    setHover(Math.max(dom.x0, Math.min(dom.x1, x)));
  };

  const nearest = (s: Series, x: number) => {
    let best: [number, number] | null = null;
    for (const p of s.points)
      if (!best || Math.abs(p[0] - x) < Math.abs(best[0] - x)) best = p;
    return best;
  };

  const hoverRows =
    hover === null
      ? []
      : series
          .map((s) => ({ s, p: nearest(s, hover) }))
          .filter(
            (r) => r.p && Math.abs(r.p[0] - hover) <= (dom.x1 - dom.x0) * 0.05,
          );

  return (
    <div className="relative" data-testid={testId} ref={box}>
      {series.length > 1 && (
        <div className="flex flex-wrap gap-3 text-[11px] text-gray-300 mb-1">
          {series.map((s) => (
            <span key={s.name} className="flex items-center gap-1">
              <svg width="18" height="6">
                <line
                  x1="0"
                  y1="3"
                  x2="18"
                  y2="3"
                  stroke={s.color}
                  strokeWidth="2"
                  strokeDasharray={s.dash}
                />
              </svg>
              {s.name}
            </span>
          ))}
        </div>
      )}
      <svg
        ref={ref}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full"
        style={{ height }}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
      >
        {yt.map((v) => (
          <g key={`y${v}`}>
            <line
              x1={m.l}
              x2={W - m.r}
              y1={sy(v)}
              y2={sy(v)}
              stroke={C.grid}
              strokeWidth="1"
            />
            <text
              x={m.l - 4}
              y={sy(v) + 3}
              fontSize="10"
              textAnchor="end"
              fill={C.text2}
            >
              {fmt(v)}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <text
            key={`x${v}`}
            x={sx(v)}
            y={H - 6}
            fontSize="10"
            textAnchor="middle"
            fill={C.text2}
          >
            {xLabel(v)}
          </text>
        ))}
        {yUnit && (
          <text x={4} y={m.t + 8} fontSize="10" fill={C.text2}>
            {yUnit}
          </text>
        )}
        {hlines.map((h) => (
          <g key={`h${h.label}`}>
            <line
              x1={m.l}
              x2={W - m.r}
              y1={sy(h.y)}
              y2={sy(h.y)}
              stroke={h.color ?? C.text2}
              strokeDasharray="4 3"
              strokeWidth="1"
            />
            <text
              x={W - m.r - 2}
              y={sy(h.y) - 3}
              fontSize="10"
              textAnchor="end"
              fill={C.text2}
            >
              {h.label}
            </text>
          </g>
        ))}
        {vlines.map((v) => (
          <g key={`v${v.label}`}>
            <line
              x1={sx(v.x)}
              x2={sx(v.x)}
              y1={m.t}
              y2={H - m.b}
              stroke={v.color ?? C.text2}
              strokeDasharray="3 3"
              strokeWidth="1"
            />
            <text x={sx(v.x) + 3} y={m.t + 9} fontSize="10" fill={C.text2}>
              {v.label}
            </text>
          </g>
        ))}
        {series.map((s) =>
          s.points.length ? (
            <polyline
              key={s.name}
              fill="none"
              stroke={s.color}
              strokeWidth="2"
              strokeDasharray={s.dash}
              strokeLinejoin="round"
              strokeLinecap="round"
              vectorEffect="non-scaling-stroke"
              points={s.points.map((p) => `${sx(p[0])},${sy(p[1])}`).join(" ")}
            />
          ) : null,
        )}
        {hover !== null && (
          <line
            x1={sx(hover)}
            x2={sx(hover)}
            y1={m.t}
            y2={H - m.b}
            stroke={C.text2}
            strokeWidth="1"
            vectorEffect="non-scaling-stroke"
          />
        )}
        {hoverRows.map(({ s, p }) =>
          p ? (
            <circle
              key={`c${s.name}`}
              cx={sx(p[0])}
              cy={sy(p[1])}
              r="4"
              fill={s.color}
              stroke="#191919"
              strokeWidth="2"
            />
          ) : null,
        )}
      </svg>
      {hover !== null && hoverRows.length > 0 && (
        <div
          className="pointer-events-none absolute top-6 z-10 rounded border border-gray-700 bg-gray-950/95 px-2 py-1 text-[11px] text-gray-200 tabular-nums"
          style={{
            left: `${(sx(hover) / W) * 100}%`,
            transform:
              sx(hover) > W * 0.6 ? "translateX(-105%)" : "translateX(8px)",
          }}
        >
          <div className="text-gray-400">{xLabel(hoverRows[0].p![0])}</div>
          {hoverRows.map(({ s, p }) => (
            <div key={s.name} className="flex items-center gap-1">
              <span
                className="inline-block h-2 w-2 rounded-full"
                style={{ background: s.color }}
              />
              {s.name}：{fmt(p![1])}
              {yUnit && ` ${yUnit}`}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

/**
 * RTC 可行域：学案第 5 课的 d ≤ s ≤ H − d。
 * 横轴是 s（每隔多少步发起一次新推理），绿色带是可行的 s；竖线是平台当前实际的 s 和测到的 d。
 * 下面一条是"一个动作块"的示意：前 d 步在等新块时照常执行（RTC 冻结这段），s 之后的被新块替换。
 */
export const FeasibilityChart: React.FC<{
  H: number;
  d: number | null;
  s: number | null;
  sync?: boolean;
}> = ({ H, d, s, sync }) => {
  const [hover, setHover] = useState<string | null>(null);
  const [box, W] = useWidth<HTMLDivElement>();
  const m = { l: 12, r: 12 };
  const sx = (v: number) =>
    m.l + (Math.max(0, Math.min(H, v)) / H) * (W - m.l - m.r);
  const dd = d ?? 0;
  const lo = dd;
  const hi = H - dd;
  const feasible = d !== null && lo <= hi;
  const inBand = s !== null && d !== null && s >= lo && s <= hi;
  const verdict =
    d === null
      ? { color: C.text2, text: "还没测到延迟" }
      : !feasible
        ? {
            color: C.bad,
            text: `延迟太大：d=${d} 超过块长的一半（H/2=${(H / 2).toFixed(0)}），没有可行的 s`,
          }
        : s === null
          ? { color: C.text2, text: "" }
          : inBand
            ? {
                color: C.good,
                text: `当前 s=${s.toFixed(0)} 在可行域 [${lo}, ${hi}] 内`,
              }
            : s < lo
              ? {
                  color: C.warn,
                  text: `s=${s.toFixed(0)} < d：上一次还没算完就要下一次（推理会排队）`,
                }
              : {
                  color: C.bad,
                  text: `s=${s.toFixed(0)} > H−d：新块到之前旧块就用完（会断粮、停顿）`,
                };

  const zones =
    d === null
      ? [
          {
            x0: 0,
            x1: H,
            fill: C.axis,
            key: "none",
            tip: "开始推理、测到延迟后显示可行域",
          },
        ]
      : feasible
        ? [
            {
              x0: 0,
              x1: lo,
              fill: C.warn,
              key: "left",
              tip: `s < ${lo}：发起太频繁，上一次推理还没回来`,
            },
            {
              x0: lo,
              x1: hi,
              fill: C.good,
              key: "mid",
              tip: `可行：${lo} ≤ s ≤ ${hi}`,
            },
            {
              x0: hi,
              x1: H,
              fill: C.bad,
              key: "right",
              tip: `s > ${hi}：等新块时旧块用完`,
            },
          ]
        : [
            {
              x0: 0,
              x1: H,
              fill: C.bad,
              key: "all",
              tip: "延迟 d 超过 H/2：任何 s 都会断粮或排队",
            },
          ];

  const ticks = niceTicks(0, H, 5);
  return (
    <div data-testid="rtc-feasibility" ref={box}>
      <svg viewBox={`0 0 ${W} 96`} className="w-full" style={{ height: 96 }}>
        {zones.map((z) => (
          <rect
            key={z.key}
            x={sx(z.x0)}
            y={8}
            width={Math.max(0, sx(z.x1) - sx(z.x0) - 2)}
            height={22}
            rx={4}
            fill={z.fill}
            opacity={hover === z.key ? 0.55 : 0.32}
            onMouseEnter={() => setHover(z.key)}
            onMouseLeave={() => setHover(null)}
          />
        ))}
        {ticks.map((t) => (
          <text
            key={t}
            x={sx(t)}
            y={44}
            fontSize="10"
            textAnchor="middle"
            fill={C.text2}
          >
            {t}
          </text>
        ))}
        {d !== null && (
          <g>
            <line
              x1={sx(dd)}
              x2={sx(dd)}
              y1={4}
              y2={34}
              stroke={C.text}
              strokeDasharray="3 2"
              strokeWidth="1"
            />
            <text
              x={sx(dd)}
              y={58}
              fontSize="10"
              textAnchor="middle"
              fill={C.text}
            >
              d={d}
            </text>
          </g>
        )}
        {s !== null && (
          <g>
            <line
              x1={sx(s)}
              x2={sx(s)}
              y1={2}
              y2={36}
              stroke={C.s1}
              strokeWidth="3"
            />
            <circle
              cx={sx(s)}
              cy={19}
              r={5}
              fill={C.s1}
              stroke="#191919"
              strokeWidth="2"
            />
            <text
              x={sx(s)}
              y={58}
              dy={d !== null && Math.abs(sx(s) - sx(dd)) < 40 ? 12 : 0}
              fontSize="10"
              textAnchor="middle"
              fill={C.text}
            >
              {sync ? "同步：每块执行" : "当前"} s={s.toFixed(0)}
            </text>
          </g>
        )}
        {/* 一个块的示意 */}
        <g transform="translate(0,74)">
          {d !== null && s !== null && feasible && (
            <>
              <rect
                x={sx(0)}
                y={0}
                width={Math.max(0, sx(Math.min(dd, H)) - sx(0) - 2)}
                height={12}
                rx={3}
                fill={C.s2}
                opacity={0.8}
              />
              <rect
                x={sx(dd)}
                y={0}
                width={Math.max(0, sx(Math.max(dd, s)) - sx(dd) - 2)}
                height={12}
                rx={3}
                fill={C.s1}
                opacity={0.8}
              />
              <rect
                x={sx(Math.max(dd, s))}
                y={0}
                width={Math.max(0, sx(H) - sx(Math.max(dd, s)))}
                height={12}
                rx={3}
                fill={C.axis}
              />
            </>
          )}
        </g>
      </svg>
      <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] text-gray-400">
        <span>
          <span
            className="inline-block h-2 w-3 rounded-sm align-middle"
            style={{ background: C.s2 }}
          />{" "}
          前 d 步：新块在算，旧块照常执行（RTC 冻结这段，保证接得上）
        </span>
        <span>
          <span
            className="inline-block h-2 w-3 rounded-sm align-middle"
            style={{ background: C.s1 }}
          />{" "}
          d…s：执行
        </span>
        <span>
          <span
            className="inline-block h-2 w-3 rounded-sm align-middle"
            style={{ background: C.axis }}
          />{" "}
          s 之后：被新块替换
        </span>
      </div>
      <div
        className="mt-1 text-xs"
        style={{ color: verdict.color }}
        data-testid="rtc-verdict"
      >
        {verdict.text}
        {hover && (
          <span className="ml-2 text-gray-400">
            {zones.find((z) => z.key === hover)?.tip}
          </span>
        )}
      </div>
    </div>
  );
};

/** 小指标卡：标题 + 大数字 + 小字说明。状态色只给数字旁边的圆点，文字保持文字色。 */
export const Stat: React.FC<{
  label: string;
  value: React.ReactNode;
  sub?: React.ReactNode;
  status?: "good" | "warn" | "bad" | null;
  title?: string;
  testId?: string;
}> = ({ label, value, sub, status, title, testId }) => (
  <div
    className="rounded-md border border-gray-800 bg-gray-950 px-2 py-1.5"
    title={title}
    data-testid={testId}
  >
    <div className="text-[11px] text-gray-400">{label}</div>
    <div className="flex items-center gap-1.5 text-lg font-semibold tabular-nums text-gray-100">
      {status && (
        <span
          className="inline-block h-2 w-2 rounded-full"
          style={{
            background:
              status === "good" ? C.good : status === "warn" ? C.warn : C.bad,
          }}
          aria-label={
            status === "good" ? "正常" : status === "warn" ? "注意" : "异常"
          }
        />
      )}
      {value}
    </div>
    {sub && <div className="text-[11px] text-gray-500 tabular-nums">{sub}</div>}
  </div>
);
