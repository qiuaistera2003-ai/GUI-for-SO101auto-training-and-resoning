import React, { useCallback, useState } from "react";
import { OctagonX } from "lucide-react";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import { platformApi } from "@/lib/platformApi";
import { cn } from "@/lib/utils";

/**
 * 急停按钮。每个页面左下角都有（App.tsx 挂载），控制台页面顶栏还有一个大的。
 * 一按就同时：让控制进程停止下发并保持（或按档案卸力）+ 停掉 LeLab 原有的遥操作 / 录制 / 回放 / 推理。
 */
export const useEstop = () => {
  const { baseUrl, fetchWithHeaders } = useApi();
  const { toast } = useToast();
  const [busy, setBusy] = useState(false);
  const trigger = useCallback(
    async (reason = "button") => {
      setBusy(true);
      try {
        const r = await platformApi.estop(baseUrl, fetchWithHeaders, reason);
        toast({
          title: "已急停",
          description:
            r.control === "killed"
              ? "控制进程无响应，已强制结束（舵机停在最后的目标上）"
              : `用时 ${r.elapsed_ms} ms`,
          variant: "destructive",
        });
      } catch (e) {
        toast({
          title: "急停请求失败",
          description: `${e}。请直接断电！`,
          variant: "destructive",
        });
      } finally {
        setBusy(false);
      }
    },
    [baseUrl, fetchWithHeaders, toast],
  );
  return { trigger, busy };
};

interface Props {
  size?: "lg" | "fab";
  className?: string;
}

const EstopButton: React.FC<Props> = ({ size = "fab", className }) => {
  const { trigger, busy } = useEstop();
  return (
    <button
      type="button"
      onClick={() =>
        trigger(size === "fab" ? "global_button" : "console_button")
      }
      disabled={busy}
      title="急停（控制台页面也可按 Esc）"
      data-testid={size === "fab" ? "estop-fab" : "estop-main"}
      className={cn(
        "select-none font-bold text-white bg-red-600 hover:bg-red-500 active:bg-red-700 shadow-lg",
        "border-2 border-red-300 flex items-center justify-center gap-2 transition-colors",
        size === "fab"
          ? "fixed bottom-4 left-4 z-50 h-14 w-14 rounded-full text-xs flex-col gap-0"
          : "h-12 px-6 rounded-lg text-lg",
        className,
      )}
    >
      <OctagonX className={size === "fab" ? "h-5 w-5" : "h-6 w-6"} />
      <span>急停</span>
    </button>
  );
};

export default EstopButton;
