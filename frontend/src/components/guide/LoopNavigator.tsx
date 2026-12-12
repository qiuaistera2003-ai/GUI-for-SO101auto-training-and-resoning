import React, { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { ChevronLeft, ChevronRight, CircleCheck, Repeat, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { MAIN_STEPS, nextMainStep, prevMainStep, stepsForPath } from "@/lib/wholeLoop";

const HIDE_KEY = "lelab:loop-nav-min";

const readMin = () => {
  try {
    return localStorage.getItem(HIDE_KEY) === "1";
  } catch {
    return false;
  }
};

/**
 * 每个功能页面底部（急停按钮右边）一条小导航：这是完整闭环的第几步、做完的标志、上一步 / 下一步。
 * 首页本身有完整的流程图，不显示。
 */
const LoopNavigator: React.FC = () => {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const [min, setMin] = useState(readMin);
  const [open, setOpen] = useState(false);

  const steps = stepsForPath(pathname);
  if (!steps.length) return null;
  const first = steps[0];
  const last = steps[steps.length - 1];
  const prev = prevMainStep(first.id);
  // 接管续训页本身就是 6–8 步的循环，"下一步"回到的还是这一页，不画。
  const nextStep = nextMainStep(last.id);
  const next = nextStep && !steps.includes(nextStep) ? nextStep : null;
  const label =
    steps.length > 1
      ? `第 ${first.n}–${last.n} 步 · ${steps.map((s) => s.title).join(" → ")}`
      : `第 ${first.n}/${MAIN_STEPS.length} 步 · ${first.title}`;

  const setMinimized = (v: boolean) => {
    setMin(v);
    setOpen(false);
    try {
      localStorage.setItem(HIDE_KEY, v ? "1" : "0");
    } catch {
      // ignore
    }
  };

  if (min) {
    return (
      <button
        onClick={() => setMinimized(false)}
        title={`完整闭环：${label}`}
        className="fixed bottom-4 left-20 z-40 flex h-10 items-center gap-1 rounded-full border border-gray-600 bg-gray-900/95 px-3 text-xs text-gray-200 shadow-lg hover:bg-gray-800"
        data-testid="loop-nav-min"
      >
        <Repeat className="h-4 w-4 text-rose-300" />
        {first.n}
        {steps.length > 1 ? `–${last.n}` : ""}/{MAIN_STEPS.length}
      </button>
    );
  }

  return (
    <div className="fixed bottom-4 left-20 z-40 max-w-[calc(100vw-6rem)]" data-testid="loop-nav">
      {open && (
        <div className="mb-2 w-[min(28rem,calc(100vw-6rem))] rounded-lg border border-gray-600 bg-gray-900/95 p-3 text-sm text-gray-200 shadow-xl backdrop-blur">
          {steps.map((s) => (
            <div key={s.id} className="mb-2 last:mb-0">
              <div className="font-semibold">
                第 {s.n} 步：{s.title}
              </div>
              <div className="mt-0.5 flex gap-1 text-xs text-gray-300">
                <CircleCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-green-400" />
                <span>做完的标志：{s.done}</span>
              </div>
            </div>
          ))}
          <ol className="mt-3 flex flex-wrap gap-1 border-t border-gray-700 pt-2 text-xs">
            {MAIN_STEPS.map((s) => (
              <li key={s.id}>
                <button
                  onClick={() => s.route && navigate(s.route)}
                  className={cn(
                    "rounded px-1.5 py-0.5",
                    steps.includes(s)
                      ? "bg-gray-200 text-gray-900"
                      : "text-gray-400 hover:bg-gray-800 hover:text-white",
                  )}
                >
                  {s.n} {s.title}
                </button>
              </li>
            ))}
          </ol>
          <button
            className="mt-2 text-xs text-blue-300 hover:text-blue-200"
            onClick={() => navigate("/", { state: { loopStep: first.id } })}
            data-testid="loop-nav-full"
          >
            回首页看完整流程和每一步怎么做 →
          </button>
        </div>
      )}
      <div className="flex h-10 items-center rounded-full border border-gray-600 bg-gray-900/95 text-xs text-gray-200 shadow-lg backdrop-blur">
        {prev && (
          <button
            onClick={() => navigate(prev.route!)}
            title={`上一步：${prev.title}`}
            className="flex h-full items-center rounded-l-full pl-2 pr-1 text-gray-400 hover:text-white"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
        )}
        <button
          onClick={() => setOpen((o) => !o)}
          className={cn("flex h-full items-center gap-1.5 px-2 hover:text-white", !prev && "pl-3")}
          data-testid="loop-nav-toggle"
        >
          <Repeat className="h-4 w-4 shrink-0 text-rose-300" />
          <span className="truncate">完整闭环 {label}</span>
        </button>
        {next && (
          <button
            onClick={() => navigate(next.route!)}
            className="flex h-full items-center gap-0.5 border-l border-gray-700 px-2 text-blue-300 hover:text-blue-200"
            data-testid="loop-nav-next"
          >
            <span className="hidden sm:inline">
              下一步：{next.title}
            </span>
            <ChevronRight className="h-4 w-4" />
          </button>
        )}
        <button
          onClick={() => setMinimized(true)}
          title="收小"
          className="flex h-full items-center rounded-r-full border-l border-gray-700 px-2 text-gray-500 hover:text-white"
          data-testid="loop-nav-minimize"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
};

export default LoopNavigator;
