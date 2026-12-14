// 从数据集标注物体位置：每条数据的第一帧上点一下方块 → 记成一个示教点（或测试点 + 成功 / 失败）。
// 可以先"取色"再"自动找全部"，用颜色给每条一个建议位置，人看一眼采纳就行。
import React, { useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, ImageIcon, Pipette, Wand2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import { frameUrl, listEpisodes, type EpisodeListResponse } from "@/lib/datasetApi";
import { listLocalDatasets, type DatasetItem } from "@/lib/replayApi";
import {
  type Board,
  type DetectResult,
  type Outcome,
  type PointKind,
  DEMO_COLOR,
  OUTCOME_META,
  genmapApi,
} from "@/lib/genmapApi";
import { cn } from "@/lib/utils";

const ACCEPT_SCORE = 0.6;

const DatasetAnnotator: React.FC<{
  board: Board;
  onBoard: (b: Board) => void;
}> = ({ board, onBoard }) => {
  const { baseUrl, fetchWithHeaders } = useApi();
  const { toast } = useToast();
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [repo, setRepo] = useState<string>("");
  const [listing, setListing] = useState<EpisodeListResponse | null>(null);
  const [camera, setCamera] = useState<string>("");
  const [kind, setKind] = useState<PointKind>("demo");
  const [model, setModel] = useState("");
  const [idx, setIdx] = useState(0);
  const [pending, setPending] = useState<[number, number] | null>(null);
  const [picking, setPicking] = useState(false);
  const [color, setColor] = useState<{ hsv: number[]; rgb: number[] } | null>(null);
  const [suggest, setSuggest] = useState<Record<number, DetectResult>>({});
  const [busy, setBusy] = useState<string | null>(null);

  const fail = (title: string, e: unknown) =>
    toast({ title, description: e instanceof Error ? e.message : String(e), variant: "destructive" });

  useEffect(() => {
    listLocalDatasets(baseUrl, fetchWithHeaders)
      .then(setDatasets)
      .catch((e) => fail("读取本机数据集失败", e));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseUrl]);

  useEffect(() => {
    setListing(null);
    setIdx(0);
    setSuggest({});
    setPending(null);
    if (!repo) return;
    listEpisodes(baseUrl, fetchWithHeaders, repo)
      .then((l) => {
        if (!l.success) throw new Error(l.message || "数据集读不了");
        setListing(l);
        const cams = Object.keys(l.image_features || {});
        // 优先用图板原来的相机，其次名字里带 top / 俯视 的
        const pick =
          cams.find((c) => c === board.camera) ??
          cams.find((c) => /top|overhead|bird/i.test(c)) ??
          cams.find((c) => /front/i.test(c)) ??
          cams[0] ??
          "";
        setCamera(pick);
      })
      .catch((e) => fail("读取数据集失败", e));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [repo, baseUrl]);

  const episodes = listing?.episodes ?? [];
  const ep = episodes[idx]?.episode_index;
  const cams = Object.keys(listing?.image_features ?? {});
  const feat = listing?.image_features?.[camera];
  const camMismatch = !!board.camera && !!camera && board.camera !== camera;

  // 这条数据已经标过的点
  const marked = useMemo(() => {
    const m = new Map<number, (typeof board.records)[number]>();
    for (const r of board.records) if (r.dataset === repo && r.episode !== null && r.kind === kind) m.set(r.episode, r);
    return m;
  }, [board, repo, kind]);

  const cur = ep !== undefined ? marked.get(ep) : undefined;
  const sug = ep !== undefined ? suggest[ep] : undefined;
  const img = ep !== undefined && camera ? frameUrl(baseUrl, repo, ep, camera, 0, 960) : null;

  useEffect(() => setPending(null), [ep, kind]);

  const ensureBackground = async () => {
    if (board.image || ep === undefined) return board;
    const b = await genmapApi.setImage(baseUrl, fetchWithHeaders, board.id, {
      source: "dataset",
      repo_id: repo,
      episode: ep,
      camera,
    });
    onBoard(b);
    toast({ title: "已把这一帧设为图板底图", description: `${repo} 第 ${ep} 条 · 相机 ${camera}` });
    return b;
  };

  const save = async (u: number, v: number, outcome: Outcome | null, source: "manual" | "auto" = "manual") => {
    if (ep === undefined) return;
    setBusy("保存");
    try {
      await ensureBackground();
      const b = await genmapApi.addRecords(baseUrl, fetchWithHeaders, board.id, [
        {
          kind,
          u,
          v,
          outcome: kind === "test" ? outcome : null,
          source,
          dataset: repo,
          episode: ep,
          model: kind === "test" ? model || null : null,
        },
      ]);
      onBoard(b);
      setPending(null);
      if (idx < episodes.length - 1) setIdx(idx + 1);
    } catch (e) {
      fail("保存失败", e);
    } finally {
      setBusy(null);
    }
  };

  const onFrameClick = async (e: React.MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const u = (e.clientX - r.left) / r.width;
    const v = (e.clientY - r.top) / r.height;
    if (picking && ep !== undefined) {
      setPicking(false);
      try {
        const c = await genmapApi.sampleColor(baseUrl, fetchWithHeaders, { repo_id: repo, episode: ep, camera, u, v });
        setColor(c);
        toast({ title: "已取色", description: "现在可以点「自动找全部条目」" });
      } catch (err) {
        fail("取色失败", err);
      }
      return;
    }
    if (kind === "demo") void save(u, v, null);
    else setPending([u, v]);
  };

  const runDetect = async () => {
    if (!color) return;
    setBusy("自动找方块");
    try {
      const res = await genmapApi.detect(baseUrl, fetchWithHeaders, {
        repo_id: repo,
        camera,
        episodes: episodes.map((e) => e.episode_index),
        hsv: color.hsv,
      });
      const m: Record<number, DetectResult> = {};
      for (const r of res.results) m[r.episode] = r;
      setSuggest(m);
      toast({ title: `找到 ${res.found} / ${res.results.length} 条`, description: "黄色虚线圈是建议位置，确认后再采纳" });
    } catch (e) {
      fail("自动找方块失败", e);
    } finally {
      setBusy(null);
    }
  };

  const acceptAll = async () => {
    const items = Object.values(suggest).filter(
      (s) => s.u !== null && s.v !== null && s.score >= ACCEPT_SCORE && !marked.has(s.episode),
    );
    if (!items.length) {
      toast({ title: "没有可以直接采纳的建议", description: `只采纳可信度 ≥ ${ACCEPT_SCORE} 且还没标过的条目` });
      return;
    }
    setBusy("采纳");
    try {
      await ensureBackground();
      const b = await genmapApi.addRecords(
        baseUrl,
        fetchWithHeaders,
        board.id,
        items.map((s) => ({
          kind: "demo" as const,
          u: s.u as number,
          v: s.v as number,
          source: "auto" as const,
          dataset: repo,
          episode: s.episode,
        })),
      );
      onBoard(b);
      toast({ title: `采纳了 ${items.length} 条`, description: "建议翻一遍检查，找错的条目直接在画面上重新点" });
    } catch (e) {
      fail("采纳失败", e);
    } finally {
      setBusy(null);
    }
  };

  const nSug = Object.values(suggest).filter((s) => s.u !== null).length;

  return (
    <div className="grid gap-3 lg:grid-cols-[18rem_1fr]" data-testid="genmap-annotator">
      <div className="space-y-2 text-xs text-gray-400">
        <label className="block">
          <span className="mb-0.5 block">数据集（本机）</span>
          <Select value={repo} onValueChange={setRepo}>
            <SelectTrigger className="h-8 border-gray-700 bg-gray-800 text-sm" data-testid="ann-dataset">
              <SelectValue placeholder="选一个数据集" />
            </SelectTrigger>
            <SelectContent>
              {datasets.map((d) => (
                <SelectItem key={d.repo_id} value={d.repo_id}>
                  {d.repo_id}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </label>
        {listing && (
          <label className="block">
            <span className="mb-0.5 block">相机（要和图板底图是同一个相机）</span>
            <Select value={camera} onValueChange={setCamera}>
              <SelectTrigger className="h-8 border-gray-700 bg-gray-800 text-sm">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {cams.map((c) => (
                  <SelectItem key={c} value={c}>
                    {c}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </label>
        )}
        {camMismatch && (
          <div className="rounded border border-amber-700 bg-amber-950/40 p-2 text-amber-300">
            图板底图来自相机「{board.camera}」，这里选的是「{camera}」：两个视角的画面坐标对不上，点会画错位置。
          </div>
        )}
        <div>
          <span className="mb-0.5 block">这批数据是</span>
          <div className="flex gap-1">
            {(["demo", "test"] as const).map((k) => (
              <button
                key={k}
                onClick={() => setKind(k)}
                className={cn(
                  "flex-1 rounded px-2 py-1.5 text-sm",
                  kind === k ? "bg-blue-600 text-white" : "bg-gray-800 text-gray-300 hover:bg-gray-700",
                )}
                data-testid={`ann-kind-${k}`}
              >
                {k === "demo" ? "示教（训练数据）" : "测试（推理时录的）"}
              </button>
            ))}
          </div>
        </div>
        {kind === "test" && (
          <label className="block">
            <span className="mb-0.5 block">模型名（可选）</span>
            <Input
              className="h-8 border-gray-700 bg-gray-800 text-sm"
              value={model}
              onChange={(e) => setModel(e.target.value)}
              placeholder="例如 act_pick_v2"
            />
          </label>
        )}

        {listing && (
          <div className="space-y-1.5 rounded border border-gray-800 p-2">
            <div className="font-medium text-gray-300">自动找方块（按颜色，给建议）</div>
            <div className="flex items-center gap-2">
              <Button
                size="sm"
                variant="outline" data-dark
                className={cn("h-7", picking && "ring-2 ring-amber-400")}
                onClick={() => setPicking((p) => !p)}
                data-testid="ann-pick-color"
              >
                <Pipette className="mr-1 h-3.5 w-3.5" />
                {picking ? "在画面上点方块…" : "取色"}
              </Button>
              {color && (
                <span className="flex items-center gap-1">
                  <span
                    className="inline-block h-4 w-4 rounded border border-gray-600"
                    style={{ background: `rgb(${color.rgb.join(",")})` }}
                  />
                  H {color.hsv[0].toFixed(0)}
                </span>
              )}
            </div>
            <Button
              size="sm"
              data-primary
              className="h-7 w-full"
              disabled={!color || !!busy}
              onClick={runDetect}
              data-testid="ann-detect"
            >
              <Wand2 className="mr-1 h-3.5 w-3.5" />
              自动找全部条目
            </Button>
            {nSug > 0 && kind === "demo" && (
              <Button size="sm" variant="outline" data-dark className="h-7 w-full" disabled={!!busy} onClick={acceptAll}>
                全部采纳（可信度 ≥ {ACCEPT_SCORE}，没标过的）
              </Button>
            )}
            <div className="text-[11px] leading-snug text-gray-500">
              适合纯色方块、颜色和桌面差别大的情况。方块被夹爪挡住、桌上有同色东西时会找错，所以只当建议。
            </div>
          </div>
        )}
      </div>

      <div>
        {!listing ? (
          <div className="flex h-48 items-center justify-center rounded border border-dashed border-gray-700 text-sm text-gray-500">
            先在左边选一个数据集。每条数据取第一帧，在画面上点一下方块的中心。
          </div>
        ) : (
          <>
            <div className="mb-2 flex flex-wrap items-center gap-2 text-sm">
              <Button size="sm" variant="outline" data-dark className="h-7" disabled={idx === 0} onClick={() => setIdx(idx - 1)}>
                <ChevronLeft className="h-4 w-4" />
              </Button>
              <span className="text-gray-200" data-testid="ann-episode">
                第 {ep} 条（{idx + 1} / {episodes.length}）
              </span>
              <Button
                size="sm"
                variant="outline" data-dark
                className="h-7"
                disabled={idx >= episodes.length - 1}
                onClick={() => setIdx(idx + 1)}
              >
                <ChevronRight className="h-4 w-4" />
              </Button>
              <span className="text-xs text-gray-500">
                已标 {marked.size} / {episodes.length}
              </span>
              <div className="ml-auto flex gap-1">
                <Button
                  size="sm"
                  variant="outline" data-dark
                  className="h-7"
                  disabled={!!busy || ep === undefined}
                  onClick={async () => {
                    try {
                      onBoard(
                        await genmapApi.setImage(baseUrl, fetchWithHeaders, board.id, {
                          source: "dataset",
                          repo_id: repo,
                          episode: ep as number,
                          camera,
                        }),
                      );
                    } catch (e) {
                      fail("设底图失败", e);
                    }
                  }}
                >
                  <ImageIcon className="mr-1 h-3.5 w-3.5" />
                  这一帧设为底图
                </Button>
              </div>
            </div>
            <div className="mb-2 flex flex-wrap gap-0.5">
              {episodes.map((e, i) => {
                const done = marked.has(e.episode_index);
                const s = suggest[e.episode_index];
                return (
                  <button
                    key={e.episode_index}
                    onClick={() => setIdx(i)}
                    title={`第 ${e.episode_index} 条${done ? " · 已标" : s?.u != null ? ` · 有建议（可信度 ${s.score}）` : ""}`}
                    className={cn(
                      "h-3 w-3 rounded-sm",
                      i === idx && "ring-2 ring-white",
                      done ? "bg-blue-500" : s?.u != null ? "bg-amber-500/70" : "bg-gray-700",
                    )}
                  />
                );
              })}
            </div>
            {img && (
              <div
                className={cn("relative w-full cursor-crosshair overflow-hidden rounded border border-gray-800", picking && "ring-2 ring-amber-400")}
                style={{ maxWidth: `${(28 * (feat?.width ?? 4)) / (feat?.height ?? 3)}rem` }}
                onClick={onFrameClick}
                data-testid="ann-frame"
              >
                <img src={img} alt="第一帧" className="block w-full" draggable={false} />
                {cur && (
                  <Dot u={cur.u} v={cur.v} color={cur.kind === "demo" ? DEMO_COLOR : OUTCOME_META[cur.outcome ?? "fail"].color} label="已标" />
                )}
                {sug && sug.u !== null && sug.v !== null && (
                  <div
                    className="pointer-events-none absolute h-9 w-9 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-dashed border-amber-400"
                    style={{ left: `${sug.u * 100}%`, top: `${sug.v * 100}%` }}
                  />
                )}
                {pending && <Dot u={pending[0]} v={pending[1]} color="#fff" label="待定" />}
              </div>
            )}
            <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-gray-400">
              {sug && sug.u !== null && (
                <Button
                  size="sm"
                  variant="outline" data-dark
                  className="h-7"
                  disabled={!!busy}
                  onClick={() => (kind === "demo" ? save(sug.u as number, sug.v as number, null, "auto") : setPending([sug.u as number, sug.v as number]))}
                >
                  采纳建议（可信度 {sug.score}）
                </Button>
              )}
              {kind === "demo" ? (
                <span>点画面上的方块 = 记下这条的位置并跳到下一条</span>
              ) : pending ? (
                <>
                  <span className="text-gray-200">这条推理的结果：</span>
                  {(["success", "fail", "intervened"] as const).map((o) => (
                    <Button
                      key={o}
                      size="sm"
                      className="h-7"
                      style={{ background: OUTCOME_META[o].color, color: o === "intervened" ? "#111" : "#fff" }}
                      onClick={() => save(pending[0], pending[1], o)}
                      data-testid={`ann-outcome-${o}`}
                    >
                      {OUTCOME_META[o].label}
                    </Button>
                  ))}
                </>
              ) : (
                <span>先点方块位置，再选这条的结果（成功 / 失败 / 有人接管）</span>
              )}
              {busy && <span className="text-amber-300">{busy}中…</span>}
            </div>
          </>
        )}
      </div>
    </div>
  );
};

const Dot: React.FC<{ u: number; v: number; color: string; label: string }> = ({ u, v, color, label }) => (
  <div className="pointer-events-none absolute" style={{ left: `${u * 100}%`, top: `${v * 100}%` }}>
    <div
      className="h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-black"
      style={{ background: color }}
    />
    <div className="absolute left-2 top-1 whitespace-nowrap rounded bg-black/70 px-1 text-[10px] text-white">{label}</div>
  </div>
);

export default DatasetAnnotator;
