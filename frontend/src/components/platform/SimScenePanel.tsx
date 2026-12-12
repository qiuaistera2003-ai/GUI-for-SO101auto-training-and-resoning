// MuJoCo 仿真画面 + 场景按钮（只在 backend = "mujoco" 的会话里出现）。
// 画面是后端控制进程里渲染的 MJPEG（<img> 直接显示），经 Tailscale 从 Mac 远程也能看。
import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { CheckCircle2, Map as MapIcon, Shuffle, Target, RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import {
  isMujocoSession,
  platformApi,
  type PlatformStatus,
  type SimStatus,
  type Telemetry,
} from "@/lib/platformApi";
import { cn } from "@/lib/utils";

const CAMERAS: { name: string; label: string }[] = [
  { name: "overview", label: "总览" },
  { name: "front", label: "正面" },
  { name: "top", label: "俯视" },
  { name: "wrist", label: "腕部" },
];

const SimScenePanel: React.FC<{
  status: PlatformStatus | null;
  telemetry: Telemetry | null;
  className?: string;
  // 小一点的画面（推理中心、接管续训页）
  compact?: boolean;
}> = ({ status, telemetry, className, compact }) => {
  const { baseUrl, fetchWithHeaders } = useApi();
  const { toast } = useToast();
  const [camera, setCamera] = useState("overview");
  const [streamKey, setStreamKey] = useState(0);
  const [imgError, setImgError] = useState(false);
  const [busy, setBusy] = useState(false);
  const running = isMujocoSession(status);
  const sim = (telemetry?.hw?.sim as SimStatus | undefined) ?? null;
  const started = status?.started_at ?? 0;

  // 换相机 / 重新连接后重新拉流
  useEffect(() => {
    setImgError(false);
    setStreamKey((k) => k + 1);
  }, [camera, started]);

  if (!running) return null;

  const act = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(true);
    try {
      await fn();
    } catch (e) {
      toast({
        title: `${label}失败`,
        description: e instanceof Error ? e.message : String(e),
        variant: "destructive",
      });
    } finally {
      setBusy(false);
    }
  };

  const [w, h] = compact ? [480, 360] : [640, 480];
  const src = `${platformApi.simStreamUrl(baseUrl, camera, w, h, 10)}&k=${streamKey}`;
  const hasCube = sim?.cube !== undefined;

  return (
    <section
      className={cn(
        "bg-gray-900 border border-gray-800 rounded-lg p-3",
        className,
      )}
      data-testid="sim-scene-panel"
    >
      <div className="flex items-center justify-between mb-2 gap-2 flex-wrap">
        <h3 className="text-sm font-semibold text-gray-200">
          MuJoCo 仿真
          {sim && (
            <span className="ml-2 font-normal text-gray-400">
              · {sim.title}
            </span>
          )}
        </h3>
        <div className="flex gap-1">
          {CAMERAS.map((c) => (
            <button
              key={c.name}
              onClick={() => setCamera(c.name)}
              className={cn(
                "px-2 py-0.5 rounded text-xs",
                camera === c.name
                  ? "bg-blue-600 text-white"
                  : "bg-gray-800 text-gray-300 hover:bg-gray-700",
              )}
              data-testid={`sim-cam-${c.name}`}
            >
              {c.label}
            </button>
          ))}
        </div>
      </div>

      <div
        className={cn(
          "relative bg-black rounded overflow-hidden",
          compact ? "h-[22rem]" : "aspect-[4/3]",
        )}
      >
        {!imgError ? (
          <img
            key={streamKey}
            src={src}
            alt="仿真画面"
            className="w-full h-full object-contain"
            onError={() => setImgError(true)}
            data-testid="sim-stream"
          />
        ) : (
          <div className="absolute inset-0 flex flex-col items-center justify-center text-xs text-gray-400 gap-2 p-4 text-center">
            <div>仿真画面断开了（渲染失败或会话重连）。物理仿真不受影响。</div>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => {
                setImgError(false);
                setStreamKey((k) => k + 1);
              }}
            >
              <RotateCcw className="h-3 w-3" /> 重新连接画面
            </Button>
          </div>
        )}
        {sim?.success && (
          <div
            className="absolute top-2 left-2 bg-green-600/90 text-white text-sm font-semibold px-2 py-1 rounded flex items-center gap-1"
            data-testid="sim-success"
          >
            <CheckCircle2 className="h-4 w-4" /> 成功
          </div>
        )}
      </div>

      {sim && (
        <div className="mt-2 grid grid-cols-3 gap-x-3 gap-y-0.5 text-xs text-gray-400 tabular-nums">
          <div>
            回合 <span className="text-white">{sim.episode}</span> ·{" "}
            {sim.episode_t.toFixed(0)} s
          </div>
          <div>
            成功{" "}
            <span className="text-green-400" data-testid="sim-successes">
              {sim.successes}
            </span>{" "}
            / {sim.episode} 回合
          </div>
          <div>仿真时间 {sim.t.toFixed(1)} s</div>
          {hasCube && (
            <>
              <div>
                方块 {sim.cube!.map((v) => (v * 1000).toFixed(0)).join(", ")} mm
              </div>
              <div
                className={cn(
                  sim.lifted ? "text-yellow-300" : "",
                  sim.in_zone ? "text-green-400" : "",
                )}
              >
                {sim.in_zone ? "在目标区" : sim.lifted ? "已抓起" : "在桌上"}
              </div>
              <div>最高抬起 {sim.max_lift_mm ?? 0} mm</div>
            </>
          )}
        </div>
      )}

      <div className="mt-2 flex gap-2 flex-wrap">
        <Button
          size="sm"
          className="bg-blue-700 hover:bg-blue-600"
          disabled={busy}
          onClick={() =>
            act("重置场景", () =>
              platformApi.simReset(baseUrl, fetchWithHeaders),
            )
          }
          data-testid="btn-sim-reset"
        >
          <Shuffle className="h-3 w-3" /> 新回合（方块随机放）
        </Button>
        {hasCube && (
          <>
            <Button
              size="sm"
              variant="secondary"
              disabled={busy}
              onClick={() =>
                act("重置场景", () =>
                  platformApi.simReset(baseUrl, fetchWithHeaders, false),
                )
              }
            >
              <RotateCcw className="h-3 w-3" /> 新回合（固定位置）
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={busy}
              title="直接把方块放进目标区，用来检查成功判定"
              onClick={() =>
                act("放置方块", () =>
                  platformApi.simPlaceCube(baseUrl, fetchWithHeaders),
                )
              }
              data-testid="btn-sim-place"
            >
              <Target className="h-3 w-3" /> 方块放进目标区
            </Button>
            <Link
              to="/genmap"
              className="inline-flex items-center gap-1 rounded-md bg-indigo-700 px-3 text-xs font-medium text-white hover:bg-indigo-600"
              title="每个回合的方块位置、谁在开、成没成功都自动记进泛化热力图"
              data-testid="link-genmap"
            >
              <MapIcon className="h-3 w-3" /> 泛化热力图
            </Link>
          </>
        )}
      </div>
      {!compact && (
        <p className="mt-2 text-[11px] text-gray-500">
          重置只放回方块，不瞬移机械臂（和现实一样，用「回安全位」让臂自己走回去）。
          {sim?.task ? `任务描述：「${sim.task}」。` : ""}
          急停、暂停、浏览器心跳在仿真里和真机一样生效。
        </p>
      )}
    </section>
  );
};

export default SimScenePanel;
