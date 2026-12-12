import React from "react";
import { cn } from "@/lib/utils";
import type { PlatformStatus } from "@/lib/platformApi";

const PAUSE_REASON: Record<string, string> = {
  user: "你点了暂停",
  operator_lost: "控制台页面心跳断开（页面关了、断网或电脑休眠）",
  server_lost: "服务器心跳断开",
  obs_failed: "从臂读数失败或过期",
  mode_request: "模式请求暂停",
};

export function describeState(
  s: PlatformStatus | null,
  modeLabel: (m: string) => string,
) {
  if (!s) return { color: "bg-gray-700", title: "未连接服务器", detail: "" };
  switch (s.state) {
    case "idle":
      return { color: "bg-gray-600", title: "空闲", detail: "没有连接机械臂" };
    case "starting":
      return {
        color: "bg-blue-600 animate-pulse",
        title: "连接中…",
        detail: "",
      };
    case "stopping":
      return {
        color: "bg-blue-600 animate-pulse",
        title: "断开中…",
        detail: "",
      };
    case "fault":
      return { color: "bg-purple-700", title: "故障", detail: s.fault ?? "" };
    case "estop":
      return {
        color: "bg-red-600 animate-pulse",
        title: "急停",
        detail: `原因：${s.control?.estop_reason ?? "?"}。确认安全后点「解除急停」，会回到保持`,
      };
    case "paused":
      return {
        color: "bg-yellow-500",
        title: "暂停（保持）",
        detail: `${PAUSE_REASON[s.control?.pause_reason ?? ""] ?? ""}；继续后进入「${modeLabel(
          s.control?.resume_to ?? "hold",
        )}」`,
      };
    case "active": {
      const m = s.control?.mode ?? "hold";
      return {
        color: m === "hold" ? "bg-emerald-700" : "bg-green-500",
        title: modeLabel(m),
        detail: m === "hold" ? "从臂停在原地" : "从臂在动",
      };
    }
  }
}

const StateBanner: React.FC<{
  status: PlatformStatus | null;
  modeLabel: (m: string) => string;
}> = ({ status, modeLabel }) => {
  const d = describeState(status, modeLabel);
  return (
    <div className="flex items-center gap-3 min-w-0" data-testid="state-banner">
      <div
        className={cn(
          "h-10 w-10 rounded-full shrink-0 border-2 border-white/30",
          d.color,
        )}
      />
      <div className="min-w-0">
        <div
          className="text-xl font-semibold text-white leading-tight"
          data-testid="state-title"
        >
          {d.title}
        </div>
        <div
          className="text-xs text-gray-400 truncate max-w-[42vw]"
          title={d.detail}
        >
          {d.detail}
        </div>
      </div>
    </div>
  );
};

export default StateBanner;
