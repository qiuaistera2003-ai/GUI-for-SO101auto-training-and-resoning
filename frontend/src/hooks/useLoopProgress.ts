import { useEffect, useState } from "react";
import { useApi } from "@/contexts/ApiContext";
import { useOnboardingProgress } from "@/hooks/useOnboardingProgress";

/**
 * 完整闭环里能从现有接口看出来"做过了"的几步。只读，只在 active 时轮询。
 * 标定 / 数据集 / 训练沿用新手导览的 useOnboardingProgress（/robots、本地 /datasets、/jobs），
 * 接管看 /hil/sessions 里有没有存过纠正。遥操作、推理、微调、部署看不出来，不打勾。
 */
export function useLoopProgress(active: boolean): Set<string> {
  const snap = useOnboardingProgress(active);
  const { baseUrl, fetchWithHeaders } = useApi();
  const [hasHil, setHasHil] = useState(false);

  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    const tick = async () => {
      if (document.visibilityState === "hidden") return;
      try {
        const r = await fetchWithHeaders(`${baseUrl}/hil/sessions`);
        if (!r.ok) return;
        const body = await r.json();
        const sessions: { stats?: { interventions?: number } }[] =
          body?.sessions ?? [];
        if (!cancelled)
          setHasHil(sessions.some((s) => (s.stats?.interventions ?? 0) > 0));
      } catch {
        // 后端没起来或没有 /hil：不打勾就是了。
      }
    };
    tick();
    const id = setInterval(tick, 10000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
    // fetchWithHeaders 每次渲染都是新函数，只跟 baseUrl 走。
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, baseUrl]);

  const done = new Set<string>();
  if (snap.robotIsClean) done.add("calibrate");
  if (snap.hasLocalDataset) done.add("record");
  if (snap.hasTrainedModel) done.add("train");
  if (hasHil) done.add("hil");
  return done;
}
