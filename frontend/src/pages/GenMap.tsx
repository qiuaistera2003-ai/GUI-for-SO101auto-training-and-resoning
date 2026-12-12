// 泛化热力图（/genmap）：示教时物体放在哪、测试时放在哪、成没成功，画在同一张桌面图上，直观看策略的泛化范围。
// 仿真（MuJoCo 档案）里位置是真值、全自动；真机上从数据集第一帧点一下方块（可先按颜色自动找），实测结果手动点。
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowLeft,
  Crosshair,
  Download,
  Plus,
  RefreshCw,
  Ruler,
  Shuffle,
  Target,
  Trash2,
  Upload,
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
import BoardCanvas, {
  DENSITY_CSS,
  type HeatLayer,
  type Layers,
  describeRecord,
  rateColor,
} from "@/components/genmap/BoardCanvas";
import DatasetAnnotator from "@/components/genmap/DatasetAnnotator";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import { usePlatform } from "@/hooks/usePlatform";
import {
  type Board,
  type BoardSummary,
  type Outcome,
  type PointKind,
  DEMO_COLOR,
  OUTCOME_META,
  genmapApi,
} from "@/lib/genmapApi";
import { type Vec2, analyze, makeSpace, pct } from "@/lib/genmapMath";
import { isMujocoSession, platformApi, type SimStatus } from "@/lib/platformApi";
import { cn } from "@/lib/utils";

type Tab = "sim" | "dataset" | "manual" | "calib";
type ClickMode = "none" | "add" | "place" | "calib";

const Panel: React.FC<{
  title: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  right?: React.ReactNode;
  testId?: string;
}> = ({ title, children, className, right, testId }) => (
  <section className={cn("rounded-lg border border-gray-800 bg-gray-900 p-3", className)} data-testid={testId}>
    <div className="mb-2 flex items-center justify-between gap-2">
      <h3 className="text-sm font-semibold text-gray-200">{title}</h3>
      {right}
    </div>
    {children}
  </section>
);

const Tile: React.FC<{ label: string; value: React.ReactNode; sub?: React.ReactNode; testId?: string }> = ({
  label,
  value,
  sub,
  testId,
}) => (
  <div className="rounded border border-gray-800 bg-gray-950 px-3 py-2" data-testid={testId}>
    <div className="text-[11px] text-gray-400">{label}</div>
    <div className="text-xl font-semibold text-white">{value}</div>
    {sub && <div className="text-[11px] text-gray-500">{sub}</div>}
  </div>
);

const Toggle: React.FC<{ on: boolean; onClick: () => void; children: React.ReactNode }> = ({
  on,
  onClick,
  children,
}) => (
  <button
    onClick={onClick}
    className={cn(
      "rounded px-2 py-1 text-xs",
      on ? "bg-gray-200 text-gray-900" : "bg-gray-800 text-gray-400 hover:bg-gray-700",
    )}
  >
    {children}
  </button>
);

// ------------------------------------------------------------------ 按距离的成功率（柱状图）
const DistanceBars: React.FC<{
  bins: { lo: number; hi: number; n: number; s: number }[];
  unit: string;
}> = ({ bins, unit }) => {
  const [hover, setHover] = useState<number | null>(null);
  const W = 320;
  const Hh = 150;
  const pad = { l: 34, r: 8, t: 10, b: 34 };
  const bw = (W - pad.l - pad.r) / bins.length;
  const y = (r: number) => pad.t + (1 - r) * (Hh - pad.t - pad.b);
  const fmt = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(1));
  if (!bins.some((b) => b.n))
    return <div className="py-6 text-center text-xs text-gray-500">还没有判过结果的测试点</div>;
  return (
    <div className="relative">
      <svg viewBox={`0 0 ${W} ${Hh}`} className="w-full" data-testid="genmap-bars">
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} stroke="#2a2a2a" />
            <text x={pad.l - 4} y={y(t) + 3} textAnchor="end" fontSize={9} fill="#9c9c9c">
              {t * 100}%
            </text>
          </g>
        ))}
        {bins.map((b, i) => {
          const x = pad.l + i * bw + 3;
          const r = b.n ? b.s / b.n : 0;
          const label = Number.isFinite(b.hi) ? `${fmt(b.lo)}–${fmt(b.hi)}` : `≥${fmt(b.lo)}`;
          return (
            <g key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
              <rect x={pad.l + i * bw} y={pad.t} width={bw} height={Hh - pad.t - pad.b} fill="transparent" />
              {b.n > 0 && (
                <path
                  d={`M${x},${y(0)} V${y(r) + 3} q0,-3 3,-3 h${bw - 12} q3,0 3,3 V${y(0)} Z`}
                  fill={b.n ? rateColor(r) : "#333"}
                  opacity={hover === null || hover === i ? 1 : 0.6}
                />
              )}
              <text x={x + (bw - 6) / 2} y={y(0) + 12} textAnchor="middle" fontSize={9} fill="#9c9c9c">
                {label}
              </text>
              <text x={x + (bw - 6) / 2} y={y(0) + 23} textAnchor="middle" fontSize={8} fill="#6b7280">
                n={b.n}
              </text>
              {b.n > 0 && (
                <text x={x + (bw - 6) / 2} y={y(r) - 4} textAnchor="middle" fontSize={9} fill="#efefef">
                  {Math.round(r * 100)}%
                </text>
              )}
            </g>
          );
        })}
      </svg>
      <div className="text-center text-[11px] text-gray-500">测试点离最近示教点的距离（{unit}）</div>
      {hover !== null && bins[hover].n > 0 && (
        <div className="absolute right-1 top-0 rounded bg-gray-950/95 px-2 py-1 text-[11px] text-gray-200">
          {bins[hover].s} / {bins[hover].n} 成功
        </div>
      )}
    </div>
  );
};

// ------------------------------------------------------------------ 页面
const GenMap: React.FC = () => {
  const { baseUrl, fetchWithHeaders } = useApi();
  const { toast } = useToast();
  const { status, telemetry } = usePlatform("viewer");
  const [boards, setBoards] = useState<BoardSummary[]>([]);
  const [boardId, setBoardId] = useState<string>(() => localStorage.getItem("genmap.board") || "");
  const [board, setBoard] = useState<Board | null>(null);
  const [newName, setNewName] = useState("");
  const [tab, setTab] = useState<Tab>("sim");
  const [click, setClick] = useState<ClickMode>("none");
  const [layers, setLayers] = useState<Layers>({ heat: "demo", demos: true, tests: true, coverage: true, grid: true });
  const [cellMul, setCellMul] = useState(2);
  const [selected, setSelected] = useState<string | null>(null);
  const [addKind, setAddKind] = useState<PointKind>("test");
  const [addOutcome, setAddOutcome] = useState<Outcome>("success");
  const [addModel, setAddModel] = useState("");
  const [calibPts, setCalibPts] = useState<Vec2[]>([]);
  const [rectMM, setRectMM] = useState<[number, number]>([297, 210]);
  const [coverText, setCoverText] = useState("");
  const [zoom, setZoom] = useState(true);

  const live = isMujocoSession(status);
  const sim = (telemetry?.hw?.sim as SimStatus | undefined) ?? null;

  const fail = useCallback(
    (title: string, e: unknown) =>
      toast({ title, description: e instanceof Error ? e.message : String(e), variant: "destructive" }),
    [toast],
  );

  const loadBoards = useCallback(async () => {
    try {
      const r = await genmapApi.boards(baseUrl, fetchWithHeaders);
      setBoards(r.boards);
      return r.boards;
    } catch (e) {
      fail("读取图板失败", e);
      return [];
    }
  }, [baseUrl, fetchWithHeaders, fail]);

  const loadBoard = useCallback(
    async (id: string) => {
      if (!id) return setBoard(null);
      try {
        setBoard(await genmapApi.board(baseUrl, fetchWithHeaders, id));
      } catch (e) {
        setBoard(null);
        fail("读取图板失败", e);
      }
    },
    [baseUrl, fetchWithHeaders, fail],
  );

  // 进页面：先同步一次仿真回合（会自动建仿真图板），再列图板
  useEffect(() => {
    (async () => {
      let liveBoard: string | null = null;
      try {
        const r = await genmapApi.simSync(baseUrl, fetchWithHeaders);
        if (r.live_profile) liveBoard = r.synced.find((s) => s.profile === r.live_profile)?.board_id ?? null;
      } catch {
        /* 没装 mujoco 等情况：照常列图板 */
      }
      const list = await loadBoards();
      setBoardId((cur) => {
        if (cur && list.some((b) => b.id === cur)) return cur;
        return liveBoard ?? list[0]?.id ?? "";
      });
    })();
  }, [baseUrl, fetchWithHeaders, loadBoards]);

  useEffect(() => {
    if (boardId) localStorage.setItem("genmap.board", boardId);
    setSelected(null);
    setCalibPts([]);
    setClick("none");
    void loadBoard(boardId);
  }, [boardId, loadBoard]);

  useEffect(() => {
    if (board) setCoverText(String(board.coverage_cm));
    if (board?.kind === "sim") setTab((t) => (t === "calib" || t === "dataset" ? "sim" : t));
  }, [board?.id, board?.coverage_cm, board?.kind]); // eslint-disable-line react-hooks/exhaustive-deps

  // 仿真连着时每 3 秒导入一次新回合
  const onSimBoard = board?.kind === "sim" && live && board.sim?.profile === status?.profile?.name;
  useEffect(() => {
    if (!live) return;
    const t = setInterval(async () => {
      try {
        const r = await genmapApi.simSync(baseUrl, fetchWithHeaders);
        const mine = r.synced.find((s) => s.board_id === boardId);
        if (mine && mine.added > 0) {
          void loadBoard(boardId);
          void loadBoards();
          toast({ title: `导入了 ${mine.added} 个仿真回合` });
        }
      } catch {
        /* 下次再试 */
      }
    }, 3000);
    return () => clearInterval(t);
  }, [live, baseUrl, fetchWithHeaders, boardId, loadBoard, loadBoards, toast]);

  const space = useMemo(() => (board ? makeSpace(board) : null), [board]);
  const coverage = board?.coverage_cm ?? 3;
  const analysis = useMemo(
    () => (board && space ? analyze(space, board.records, coverage, coverage, 5) : null),
    [board, space, coverage],
  );

  const livePoint: Vec2 | null = useMemo(() => {
    if (!onSimBoard || !sim?.cube || !space) return null;
    return space.fromM([sim.cube[0] * 100, sim.cube[1] * 100]);
  }, [onSimBoard, sim?.cube, space]);

  // 放大到有点的区域：所有点（和仿真的出生区、目标区）的外框，四周留一点边
  const view = useMemo<[number, number, number, number]>(() => {
    if (!zoom || !board || !space) return [0, 0, 1, 1];
    const pts: Vec2[] = board.records.map((r) => [r.u, r.v]);
    if (board.sim) {
      const [[a, b], [c, d]] = board.sim.spawn;
      for (const [x, y] of [[a, b], [c, d], [a, d], [c, b]]) pts.push(space.fromM([x * 100, y * 100]));
      const t = board.sim.target;
      for (const [ox, oy] of [[1, 0], [-1, 0], [0, 1], [0, -1]])
        pts.push(space.fromM([(t.center[0] + ox * t.radius) * 100, (t.center[1] + oy * t.radius) * 100]));
    }
    if (livePoint) pts.push(livePoint);
    if (calibPts.length) pts.push(...calibPts);
    if (pts.length < 2 || tab === "calib") return [0, 0, 1, 1];
    const us = pts.map((p) => p[0]);
    const vs = pts.map((p) => p[1]);
    const imgAspect = board.image ? board.image.height / board.image.width : 0.75;
    let [a, b, c, d] = [Math.min(...us), Math.min(...vs), Math.max(...us), Math.max(...vs)];
    const m = 0.06;
    [a, b, c, d] = [a - m, b - m / imgAspect, c + m, d + m / imgAspect];
    // 至少显示画面的 35%，宽高比不要太离谱
    const minSpan = 0.35;
    if (c - a < minSpan) [a, c] = [(a + c) / 2 - minSpan / 2, (a + c) / 2 + minSpan / 2];
    if (d - b < minSpan) [b, d] = [(b + d) / 2 - minSpan / 2, (b + d) / 2 + minSpan / 2];
    const clamp = (lo: number, hi: number): [number, number] => {
      const span = Math.min(1, hi - lo);
      const s = Math.min(Math.max(lo, 0), 1 - span);
      return [s, s + span];
    };
    [a, c] = clamp(a, c);
    [b, d] = clamp(b, d);
    return [a, b, c, d];
    // livePoint 变化时不重算，免得画面跟着方块跳
  }, [zoom, board, space, tab, calibPts]); // eslint-disable-line react-hooks/exhaustive-deps

  const sel = board?.records.find((r) => r.id === selected) ?? null;
  const selDist = analysis?.tests.find((t) => t.rec.id === selected)?.d;

  // ---------------------------------------------------------------- 操作
  const act = async (label: string, fn: () => Promise<Board | void>) => {
    try {
      const b = await fn();
      if (b) setBoard(b);
      void loadBoards();
    } catch (e) {
      fail(`${label}失败`, e);
    }
  };

  const onClickUV = async (uv: Vec2) => {
    if (!board || !space) return;
    if (click === "add") {
      await act("加点", () =>
        genmapApi.addRecords(baseUrl, fetchWithHeaders, board.id, [
          {
            kind: addKind,
            u: uv[0],
            v: uv[1],
            outcome: addKind === "test" ? addOutcome : null,
            model: addKind === "test" ? addModel || null : null,
            source: "manual",
          },
        ]),
      );
    } else if (click === "place") {
      const [mx, my] = space.toM(uv);
      try {
        const r = await genmapApi.simPlaceAt(baseUrl, fetchWithHeaders, mx / 100, my / 100);
        toast({
          title: `第 ${r.sim.episode} 回合：方块放到 (${mx.toFixed(1)}, ${my.toFixed(1)}) cm`,
          description: "现在去推理中心开始推理（或在控制台遥操作），结束后点「新回合」，这一回合就会出现在图上",
        });
      } catch (e) {
        fail("放方块失败", e);
      }
    } else if (click === "calib") {
      setCalibPts((p) => (p.length >= 4 ? [uv] : [...p, uv]));
    }
  };

  const clickHint =
    click === "add"
      ? `点图上任意位置加一个${addKind === "demo" ? "示教点" : `测试点（${OUTCOME_META[addOutcome].label}）`}`
      : click === "place"
        ? "点图上任意位置：方块放过去，开始新回合"
        : click === "calib"
          ? `依次点矩形的四个角（已点 ${calibPts.length} / 4）`
          : null;

  const exportCsv = () => {
    if (!board || !analysis || !space) return;
    const d = new Map(analysis.tests.map((t) => [t.rec.id, t.d]));
    const rows = [
      ["类型", "结果", "来源", "u", "v", "x_cm", "y_cm", "离最近示教", "数据集", "条", "模型", "备注"],
      ...board.records.map((r) => [
        r.kind === "demo" ? "示教" : "测试",
        r.outcome ? OUTCOME_META[r.outcome].label : "",
        r.source,
        r.u,
        r.v,
        r.x !== null ? (r.x * 100).toFixed(1) : "",
        r.y !== null ? (r.y * 100).toFixed(1) : "",
        d.has(r.id) && Number.isFinite(d.get(r.id)) ? (d.get(r.id) as number).toFixed(1) : "",
        r.dataset ?? "",
        r.episode ?? "",
        r.model ?? "",
        r.note ?? "",
      ]),
    ];
    const csv = "﻿" + rows.map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = `泛化热力图-${board.name}.csv`;
    a.click();
  };

  const imageUrl = board?.image ? genmapApi.imageUrl(baseUrl, board) : null;
  const tests = analysis?.judged.length ?? 0;
  const demos = analysis?.demos.length ?? 0;
  const unit = space?.unit ?? "cm";

  // ---------------------------------------------------------------- 渲染
  return (
    <div className="min-h-screen bg-black text-white">
      <header className="sticky top-0 z-20 border-b border-gray-800 bg-black/95">
        <div className="mx-auto flex max-w-[1500px] flex-wrap items-center gap-3 px-4 py-2">
          <Link to="/" className="flex items-center gap-1 text-sm text-gray-400 hover:text-white">
            <ArrowLeft className="h-4 w-4" /> 首页
          </Link>
          <h1 className="text-lg font-semibold">泛化热力图</h1>
          <span className="hidden text-xs text-gray-500 md:inline">
            示教时物体放在哪 × 测试时放在哪、成没成功 —— 一眼看出策略能泛化到多远
          </span>
          <div className="ml-auto flex flex-wrap items-center gap-2">
            <Select value={boardId} onValueChange={setBoardId}>
              <SelectTrigger className="h-8 w-64 border-gray-700 bg-gray-900 text-sm" data-testid="genmap-board-select">
                <SelectValue placeholder="选一张图板" />
              </SelectTrigger>
              <SelectContent>
                {boards.map((b) => (
                  <SelectItem key={b.id} value={b.id}>
                    {b.kind === "sim" ? "🧪 " : "📷 "}
                    {b.name} · 示教 {b.demos} · 测试 {b.tests}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Input
              className="h-8 w-40 border-gray-700 bg-gray-900 text-sm"
              placeholder="新图板名字（真机）"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              data-testid="genmap-new-name"
            />
            <Button
              size="sm"
              data-primary
              className="h-8"
              disabled={!newName.trim()}
              onClick={() =>
                act("新建图板", async () => {
                  const b = await genmapApi.createBoard(baseUrl, fetchWithHeaders, newName.trim());
                  setNewName("");
                  setBoardId(b.id);
                  setTab("dataset");
                  return b;
                })
              }
              data-testid="genmap-new-board"
            >
              <Plus className="mr-1 h-4 w-4" /> 新建
            </Button>
          </div>
        </div>
      </header>

      {!board || !space || !analysis ? (
        <div className="mx-auto max-w-3xl p-10 text-center text-gray-400">
          <p className="mb-2 text-lg text-gray-200">还没有图板</p>
          <p className="text-sm">
            仿真：在<Link to="/console" className="text-blue-400 underline">控制台</Link>连接 <code>mujoco-cube</code>{" "}
            档案，回到这里会自动建一张「仿真」图板，之后每个回合自动记上去。
            <br />
            真机：右上角输入名字点「新建」，然后从数据集里标注方块位置。
          </p>
        </div>
      ) : (
        <main className="mx-auto grid max-w-[1500px] gap-3 p-3 xl:grid-cols-[1fr_22rem]">
          {/* 左：图 */}
          <div className="space-y-3">
            <Panel
              title={
                <span>
                  {board.name}
                  <span className="ml-2 text-xs font-normal text-gray-500">
                    {board.kind === "sim"
                      ? "仿真俯视相机 · 位置是真值"
                      : board.calib
                        ? `已标定 · 单位 cm`
                        : "未标定 · 单位是画面宽度的 %（标定后换成 cm）"}
                  </span>
                </span>
              }
              right={
                <div className="flex gap-1">
                  <Button size="sm" variant="outline" data-dark className="h-7" onClick={exportCsv}>
                    <Download className="mr-1 h-3.5 w-3.5" /> CSV
                  </Button>
                  <Button
                    size="sm"
                    variant="outline" data-dark
                    className="h-7 text-red-300"
                    onClick={() => {
                      if (!window.confirm(`删除图板「${board.name}」和上面所有点？`)) return;
                      void act("删除图板", async () => {
                        await genmapApi.deleteBoard(baseUrl, fetchWithHeaders, board.id);
                        setBoardId("");
                        setBoard(null);
                      });
                    }}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </Button>
                </div>
              }
              testId="genmap-map-panel"
            >
              {/* 图层开关：一行放在图的上方 */}
              <div className="mb-2 flex flex-wrap items-center gap-1.5 text-xs text-gray-400">
                <span>热力：</span>
                {(
                  [
                    ["demo", "示教密度"],
                    ["success", "成功率格子"],
                    ["none", "不显示"],
                  ] as [HeatLayer, string][]
                ).map(([k, l]) => (
                  <Toggle key={k} on={layers.heat === k} onClick={() => setLayers({ ...layers, heat: k })}>
                    {l}
                  </Toggle>
                ))}
                <span className="ml-2">显示：</span>
                <Toggle on={layers.demos} onClick={() => setLayers({ ...layers, demos: !layers.demos })}>
                  示教点
                </Toggle>
                <Toggle on={layers.tests} onClick={() => setLayers({ ...layers, tests: !layers.tests })}>
                  测试点
                </Toggle>
                <Toggle on={layers.coverage} onClick={() => setLayers({ ...layers, coverage: !layers.coverage })}>
                  覆盖范围
                </Toggle>
                <Toggle on={zoom} onClick={() => setZoom(!zoom)}>
                  放大到有点的区域
                </Toggle>
                {space.calibrated && (
                  <Toggle on={layers.grid} onClick={() => setLayers({ ...layers, grid: !layers.grid })}>
                    5 cm 网格
                  </Toggle>
                )}
                <label className="ml-2 flex items-center gap-1" title="测试点离最近的示教点在这个距离以内，算「示教覆盖到了」">
                  覆盖半径
                  <Input
                    className="h-6 w-14 border-gray-700 bg-gray-800 px-1 text-xs"
                    value={coverText}
                    onChange={(e) => setCoverText(e.target.value)}
                    onBlur={() => {
                      const v = Number(coverText);
                      if (v > 0 && v <= 50 && v !== board.coverage_cm)
                        void act("改覆盖半径", () =>
                          genmapApi.patchBoard(baseUrl, fetchWithHeaders, board.id, { coverage_cm: v }),
                        );
                      else setCoverText(String(board.coverage_cm));
                    }}
                    data-testid="genmap-coverage"
                  />
                  {unit}
                </label>
                {layers.heat === "success" && (
                  <label className="flex items-center gap-1">
                    格子
                    <select
                      className="h-6 rounded border border-gray-700 bg-gray-800 px-1 text-xs"
                      value={cellMul}
                      onChange={(e) => setCellMul(Number(e.target.value))}
                    >
                      {[1, 2, 3].map((m) => (
                        <option key={m} value={m}>
                          {(coverage * m).toFixed(1)} {unit}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
              </div>

              <BoardCanvas
                board={board}
                imageUrl={imageUrl}
                space={space}
                analysis={analysis}
                layers={layers}
                coverage={coverage}
                cellSize={coverage * cellMul}
                clickHint={clickHint}
                onClickUV={click === "none" ? undefined : onClickUV}
                selectedId={selected}
                onSelect={setSelected}
                livePoint={livePoint}
                calibPts={tab === "calib" ? calibPts : undefined}
                view={view}
              />

              {/* 图例 */}
              <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-gray-400">
                <span className="flex items-center gap-1">
                  <svg width="12" height="12">
                    <circle cx="6" cy="6" r="4.5" fill={DEMO_COLOR} stroke="#0b0f17" strokeWidth="1.5" />
                  </svg>
                  示教 {demos}
                </span>
                {(["success", "fail", "intervened"] as Outcome[]).map((o) => (
                  <span key={o} className="flex items-center gap-1">
                    <span
                      className="inline-flex h-3.5 w-3.5 items-center justify-center rounded-full text-[9px] font-bold"
                      style={{
                        background: OUTCOME_META[o].color,
                        color: o === "intervened" ? "#111" : "#fff",
                        borderRadius: o === "intervened" ? 2 : 999,
                        transform: o === "intervened" ? "rotate(45deg) scale(.85)" : undefined,
                      }}
                    >
                      <span style={{ transform: o === "intervened" ? "rotate(-45deg)" : undefined }}>
                        {o === "success" ? "✓" : o === "fail" ? "✕" : "!"}
                      </span>
                    </span>
                    {OUTCOME_META[o].label}{" "}
                    {board.records.filter((r) => r.kind === "test" && r.outcome === o).length}
                  </span>
                ))}
                {layers.heat === "demo" && (
                  <span className="flex items-center gap-1">
                    示教密度 稀
                    <span className="inline-block h-2.5 w-20 rounded" style={{ background: DENSITY_CSS }} />
                    密
                  </span>
                )}
                {layers.heat === "success" && (
                  <span className="flex items-center gap-1">
                    成功率 0%
                    <span
                      className="inline-block h-2.5 w-20 rounded"
                      style={{ background: `linear-gradient(90deg, ${rateColor(0)}, ${rateColor(0.5)}, ${rateColor(1)})` }}
                    />
                    100%（格子里写 成功/总数）
                  </span>
                )}
                {layers.coverage && (
                  <span className="flex items-center gap-1">
                    <span className="inline-block h-2.5 w-4 rounded bg-[#9dc8f7]/40" />
                    离示教 ≤ {coverage} {unit}
                  </span>
                )}
              </div>
            </Panel>

            {/* 数据来源 */}
            <Panel
              title="数据从哪来"
              right={
                <div className="flex gap-1">
                  {(
                    [
                      ["sim", "仿真自动记录"],
                      ["dataset", "从数据集标注"],
                      ["manual", "手动加点 / 实测"],
                      ["calib", "标定（cm）"],
                    ] as [Tab, string][]
                  )
                    .filter(([t]) => board.kind === "real" || (t !== "calib" && t !== "dataset"))
                    .map(([t, l]) => (
                      <button
                        key={t}
                        onClick={() => {
                          setTab(t);
                          setClick("none");
                        }}
                        className={cn(
                          "rounded px-2 py-1 text-xs",
                          tab === t ? "bg-blue-600 text-white" : "bg-gray-800 text-gray-300 hover:bg-gray-700",
                        )}
                        data-testid={`genmap-tab-${t}`}
                      >
                        {l}
                      </button>
                    ))}
                </div>
              }
            >
              {tab === "sim" && (
                <div className="grid gap-3 text-sm md:grid-cols-2" data-testid="genmap-sim-tab">
                  <div className="space-y-2">
                    {live ? (
                      <div className="rounded border border-emerald-800 bg-emerald-950/30 p-2 text-xs text-emerald-200">
                        已连接仿真档案 <b>{status?.profile?.name}</b>
                        {sim && (
                          <>
                            {" "}
                            · 第 {sim.episode} 回合 · 方块在 (
                            {sim.cube ? `${(sim.cube[0] * 100).toFixed(1)}, ${(sim.cube[1] * 100).toFixed(1)}` : "—"}) cm
                            {sim.success && " · ✓ 已成功"}
                            {` · 这一回合 人开了 ${(sim.drive_s?.human ?? 0).toFixed(0)} s、策略开了 ${(sim.drive_s?.policy ?? 0).toFixed(0)} s`}
                          </>
                        )}
                      </div>
                    ) : (
                      <div className="rounded border border-gray-700 p-2 text-xs text-gray-400">
                        仿真没连着。去<Link to="/console" className="mx-1 text-blue-400 underline">控制台</Link>
                        选 <code>mujoco-cube</code> 档案点连接，再回来；以前记下的回合照样能看。
                      </div>
                    )}
                    {onSimBoard ? (
                      <div className="flex flex-wrap gap-1.5">
                        <Button
                          size="sm"
                          data-primary
                          className="h-8"
                          onClick={() =>
                            platformApi
                              .simReset(baseUrl, fetchWithHeaders, true)
                              .catch((e) => fail("新回合失败", e))
                          }
                          data-testid="genmap-sim-reset"
                        >
                          <Shuffle className="mr-1 h-4 w-4" /> 新回合（随机）
                        </Button>
                        <Button
                          size="sm"
                          variant={click === "place" ? "default" : "outline"}
                          data-dark={click === "place" ? undefined : true}
                          className={cn("h-8", click === "place" && "bg-amber-600 hover:bg-amber-500")}
                          onClick={() => setClick(click === "place" ? "none" : "place")}
                          data-testid="genmap-sim-place"
                        >
                          <Crosshair className="mr-1 h-4 w-4" /> {click === "place" ? "点图放方块中…" : "点图放方块"}
                        </Button>
                        <Button
                          size="sm"
                          variant="outline" data-dark
                          className="h-8"
                          onClick={() =>
                            platformApi
                              .simPlaceCube(baseUrl, fetchWithHeaders, "target")
                              .catch((e) => fail("放进目标区失败", e))
                          }
                          title="测试用：直接把方块放进目标区，看「成功」怎么判"
                        >
                          <Target className="mr-1 h-4 w-4" /> 方块放进目标区
                        </Button>
                        <Button
                          size="sm"
                          variant="outline" data-dark
                          className="h-8"
                          onClick={() =>
                            act("刷新底图", async () => {
                              await genmapApi.simSync(baseUrl, fetchWithHeaders, true);
                              return genmapApi.board(baseUrl, fetchWithHeaders, board.id);
                            })
                          }
                        >
                          <RefreshCw className="mr-1 h-4 w-4" /> 刷新底图
                        </Button>
                      </div>
                    ) : (
                      board.kind !== "sim" &&
                      live && (
                        <Button
                          size="sm"
                          variant="outline" data-dark
                          onClick={async () => {
                            const r = await genmapApi.simSync(baseUrl, fetchWithHeaders);
                            const id = r.synced.find((s) => s.profile === r.live_profile)?.board_id;
                            if (id) setBoardId(id);
                            void loadBoards();
                          }}
                        >
                          切到仿真图板
                        </Button>
                      )
                    )}
                  </div>
                  <div className="space-y-1 text-xs leading-relaxed text-gray-400">
                    <div className="font-medium text-gray-300">仿真里全自动，规则是：</div>
                    <div>· 每个回合从「新回合」开始，到下一次「新回合」或断开结束；方块起始位置是仿真真值。</div>
                    <div>
                      · 只有人在开（控制台镜像遥操作）≥ 1 s → <b style={{ color: DEMO_COLOR }}>示教点</b>
                    </div>
                    <div>
                      · 策略在开（推理中心 / 接管续训的自主段）≥ 1 s → <b>测试点</b>，成功 = 方块静止在绿色目标区里
                    </div>
                    <div>
                      · 策略开的回合中途有人接管纠正 → <b style={{ color: OUTCOME_META.intervened.color }}>有人接管</b>
                    </div>
                    <div>· 光点「新回合」没人开过的回合不记。删掉的点不会再导回来。</div>
                    <div className="pt-1 text-gray-500">
                      想测泛化：先在出生区里遥操作示教几回合，再用「点图放方块」把方块放到出生区外，跑推理看成功率怎么掉。
                    </div>
                  </div>
                </div>
              )}

              {tab === "dataset" && board.kind === "real" && (
                <DatasetAnnotator board={board} onBoard={(b) => (setBoard(b), void loadBoards())} />
              )}

              {tab === "manual" && (
                <div className="grid gap-3 text-sm md:grid-cols-2">
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center gap-1">
                      <span className="text-xs text-gray-400">加：</span>
                      <Toggle on={addKind === "demo"} onClick={() => setAddKind("demo")}>
                        示教点
                      </Toggle>
                      <Toggle on={addKind === "test"} onClick={() => setAddKind("test")}>
                        测试点
                      </Toggle>
                      {addKind === "test" &&
                        (["success", "fail", "intervened"] as Outcome[]).map((o) => (
                          <button
                            key={o}
                            onClick={() => setAddOutcome(o)}
                            className={cn("rounded px-2 py-1 text-xs", addOutcome === o ? "ring-2 ring-white" : "opacity-70")}
                            style={{ background: OUTCOME_META[o].color, color: o === "intervened" ? "#111" : "#fff" }}
                          >
                            {OUTCOME_META[o].label}
                          </button>
                        ))}
                    </div>
                    {addKind === "test" && (
                      <Input
                        className="h-8 border-gray-700 bg-gray-800 text-sm"
                        placeholder="模型名（可选）"
                        value={addModel}
                        onChange={(e) => setAddModel(e.target.value)}
                      />
                    )}
                    <Button
                      size="sm"
                      data-primary
                      className={cn("h-8", click === "add" && "bg-amber-600 hover:bg-amber-500")}
                      onClick={() => setClick(click === "add" ? "none" : "add")}
                      data-testid="genmap-add-mode"
                    >
                      <Plus className="mr-1 h-4 w-4" /> {click === "add" ? "点图加点中…（再点一次结束）" : "开始在图上点"}
                    </Button>
                  </div>
                  <div className="text-xs leading-relaxed text-gray-400">
                    真机实测最省事的做法：相机不动，每次摆好方块、跑一次推理，然后在这里选「成功 / 失败 / 有人接管」，
                    在图上方块所在的位置点一下。底图上能看到桌面，对着纹理点就行；要更准就先做「标定」，用 cm 网格对位。
                  </div>
                </div>
              )}

              {tab === "calib" && board.kind === "real" && (
                <div className="grid gap-3 text-sm md:grid-cols-2">
                  <div className="space-y-2 text-xs text-gray-400">
                    <div className="leading-relaxed">
                      把一张 A4 纸平放在桌上，让它出现在底图里（可以先拍一张带纸的照片「上传底图」，标定完再换回不带纸的；
                      相机不能动）。依次点纸的四个角：<b className="text-gray-200">① 原点 → ② 沿长边 → ③ 对角 → ④ 沿短边</b>。
                      ①→② 是桌面 x 轴，①→④ 是 y 轴。
                    </div>
                    <div className="flex items-center gap-2">
                      宽
                      <Input
                        className="h-7 w-20 border-gray-700 bg-gray-800 text-xs"
                        type="number"
                        value={rectMM[0]}
                        onChange={(e) => setRectMM([Number(e.target.value), rectMM[1]])}
                      />
                      × 高
                      <Input
                        className="h-7 w-20 border-gray-700 bg-gray-800 text-xs"
                        type="number"
                        value={rectMM[1]}
                        onChange={(e) => setRectMM([rectMM[0], Number(e.target.value)])}
                      />
                      mm
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      <Button
                        size="sm"
                        data-primary
                        className={cn("h-8", click === "calib" && "bg-amber-600 hover:bg-amber-500")}
                        onClick={() => {
                          setCalibPts([]);
                          setClick(click === "calib" ? "none" : "calib");
                        }}
                        data-testid="genmap-calib-start"
                      >
                        <Ruler className="mr-1 h-4 w-4" /> {click === "calib" ? "取消" : "开始点四个角"}
                      </Button>
                      <Button
                        size="sm"
                        data-primary
                        className="h-8"
                        disabled={calibPts.length !== 4}
                        onClick={() =>
                          act("标定", async () => {
                            const b = await genmapApi.calibrate(
                              baseUrl,
                              fetchWithHeaders,
                              board.id,
                              calibPts,
                              rectMM[0],
                              rectMM[1],
                            );
                            setClick("none");
                            setCalibPts([]);
                            toast({ title: "标定完成", description: "距离单位换成 cm，图上出现 5 cm 网格" });
                            return b;
                          })
                        }
                        data-testid="genmap-calib-save"
                      >
                        保存标定
                      </Button>
                      {board.calib && (
                        <Button
                          size="sm"
                          variant="outline" data-dark
                          className="h-8"
                          onClick={() => act("取消标定", () => genmapApi.uncalibrate(baseUrl, fetchWithHeaders, board.id))}
                        >
                          取消标定
                        </Button>
                      )}
                      <label className="inline-flex h-8 cursor-pointer items-center rounded bg-gray-800 px-3 text-xs text-gray-200 hover:bg-gray-700">
                        <Upload className="mr-1 h-4 w-4" /> 上传底图
                        <input
                          type="file"
                          accept="image/*"
                          className="hidden"
                          onChange={(e) => {
                            const f = e.target.files?.[0];
                            if (!f) return;
                            const rd = new FileReader();
                            rd.onload = () =>
                              act("上传底图", () =>
                                genmapApi.setImage(baseUrl, fetchWithHeaders, board.id, {
                                  source: "upload",
                                  data_b64: String(rd.result),
                                }),
                              );
                            rd.readAsDataURL(f);
                            e.target.value = "";
                          }}
                        />
                      </label>
                    </div>
                  </div>
                  <div className="text-xs leading-relaxed text-gray-400">
                    <div className="mb-1 font-medium text-gray-300">要不要标定？</div>
                    不标定也能用：所有点都在同一个相机画面里，热力图照样对；只是距离单位是「画面宽度的 %」，而且透视会让远处的
                    1 cm 看起来比近处小。标定后距离换成 cm、透视被校正，「离示教多远」才有物理意义。
                    {board.calib?.rect_m && (
                      <div className="mt-2 text-emerald-300">
                        已标定：矩形 {(board.calib.rect_m[0] * 1000).toFixed(0)} × {(board.calib.rect_m[1] * 1000).toFixed(0)} mm
                      </div>
                    )}
                  </div>
                </div>
              )}
            </Panel>
          </div>

          {/* 右：统计 */}
          <div className="space-y-3">
            <Panel title="泛化效果" testId="genmap-stats">
              <div className="grid grid-cols-2 gap-2">
                <Tile label="示教点" value={demos} testId="tile-demos" />
                <Tile
                  label="测试成功率"
                  value={pct(analysis.success, tests)}
                  sub={`${analysis.success} / ${tests} 次`}
                  testId="tile-success"
                />
                <Tile
                  label={`示教覆盖内（≤ ${coverage} ${unit}）`}
                  value={pct(analysis.inside.s, analysis.inside.n)}
                  sub={`${analysis.inside.s} / ${analysis.inside.n} 次`}
                  testId="tile-inside"
                />
                <Tile
                  label="示教覆盖外"
                  value={pct(analysis.outside.s, analysis.outside.n)}
                  sub={`${analysis.outside.s} / ${analysis.outside.n} 次`}
                  testId="tile-outside"
                />
              </div>
              <div className="mt-2 text-[11px] leading-relaxed text-gray-500">
                覆盖内成功、覆盖外失败 = 策略只会「背」示教过的位置；覆盖外也成功 = 真的泛化了。
                「有人接管」算没成功。
              </div>
            </Panel>

            <Panel title="离示教越远，成功率怎么变">
              <DistanceBars bins={analysis.bins} unit={unit} />
            </Panel>

            <Panel title={sel ? "选中的点" : "点"}>
              {sel ? (
                <div className="space-y-2 text-xs">
                  {describeRecord(sel, space, selDist).map((l, i) => (
                    <div key={i} className={i === 0 ? "text-sm font-semibold text-white" : "text-gray-400"}>
                      {l}
                    </div>
                  ))}
                  {sel.kind === "test" && (
                    <div className="flex flex-wrap gap-1">
                      {(["success", "fail", "intervened"] as Outcome[]).map((o) => (
                        <button
                          key={o}
                          className={cn("rounded px-2 py-1", sel.outcome === o ? "ring-2 ring-white" : "opacity-70")}
                          style={{ background: OUTCOME_META[o].color, color: o === "intervened" ? "#111" : "#fff" }}
                          onClick={() =>
                            act("改结果", () =>
                              genmapApi.patchRecord(baseUrl, fetchWithHeaders, board.id, sel.id, { outcome: o }),
                            )
                          }
                        >
                          {OUTCOME_META[o].label}
                        </button>
                      ))}
                    </div>
                  )}
                  <div className="flex gap-1">
                    {sel.dataset && (
                      <Link
                        to={`/edit-dataset?dataset=${encodeURIComponent(sel.dataset)}&episode=${sel.episode}`}
                        className="rounded bg-gray-800 px-2 py-1 text-gray-200 hover:bg-gray-700"
                      >
                        在数据集浏览器里看
                      </Link>
                    )}
                    <button
                      className="rounded bg-gray-800 px-2 py-1 text-red-300 hover:bg-gray-700"
                      onClick={() =>
                        act("删除", async () => {
                          const b = await genmapApi.deleteRecords(baseUrl, fetchWithHeaders, board.id, { ids: [sel.id] });
                          setSelected(null);
                          return b;
                        })
                      }
                    >
                      删除这个点
                    </button>
                  </div>
                </div>
              ) : (
                <div className="space-y-2 text-xs text-gray-500">
                  <div>鼠标移到点上看详情，点一下可以改结果、删除。</div>
                  <div className="flex flex-wrap gap-1">
                    {(["test", "demo"] as const).map((k) => (
                      <button
                        key={k}
                        className="rounded bg-gray-800 px-2 py-1 text-gray-300 hover:bg-gray-700"
                        onClick={() => {
                          if (!window.confirm(`清空这张图板上所有${k === "demo" ? "示教" : "测试"}点？`)) return;
                          void act("清空", () => genmapApi.deleteRecords(baseUrl, fetchWithHeaders, board.id, { kind: k }));
                        }}
                      >
                        清空{k === "demo" ? "示教" : "测试"}点
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </Panel>

            <Panel title="怎么读这张图">
              <ul className="list-disc space-y-1 pl-4 text-[11px] leading-relaxed text-gray-400">
                <li>蓝色热力 = 示教时方块常放的地方（越亮越多），浅蓝圈 = 离某个示教点 ≤ 覆盖半径的区域。</li>
                <li>✓ / ✕ / ◆ = 每次测试时方块的起始位置和结果。✕ 都落在蓝色区域外面，说明是位置泛化不够。</li>
                <li>「成功率格子」把测试点分格统计，格子里写 成功/总数；次数少的格子别太当真。</li>
                <li>右上的柱状图：横轴是离最近示教点多远，一般越远越低；掉得越慢，泛化越好。</li>
              </ul>
            </Panel>
          </div>
        </main>
      )}
    </div>
  );
};

export default GenMap;
