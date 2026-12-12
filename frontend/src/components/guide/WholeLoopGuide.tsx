import React, { useEffect, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import {
  ArrowRight,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  CircleCheck,
  OctagonX,
  Repeat,
} from "lucide-react";
import { cn } from "@/lib/utils";
import {
  LOOP_STEPS,
  LoopStep,
  LoopTrack,
  MAIN_STEPS,
  nextMainStep,
  prevMainStep,
} from "@/lib/wholeLoop";
import { useLoopProgress } from "@/hooks/useLoopProgress";

const OPEN_KEY = "lelab:whole-loop-open";
const TRACK_KEY = "lelab:whole-loop-track";
const STEP_KEY = "lelab:whole-loop-step";

const read = (k: string): string | null => {
  try {
    return localStorage.getItem(k);
  } catch {
    return null;
  }
};
const write = (k: string, v: string) => {
  try {
    localStorage.setItem(k, v);
  } catch {
    // 存不了就不记，下次回到默认值。
  }
};

/** 四段，颜色和首页顶栏的入口按钮对应：控制台蓝、推理中心绿、接管续训红。 */
const GROUPS: { label: string; ids: string[]; tone: string; bar: string }[] = [
  {
    label: "准备",
    ids: ["calibrate", "teleop"],
    tone: "text-sky-300",
    bar: "bg-sky-500",
  },
  {
    label: "示教学习",
    ids: ["record", "train"],
    tone: "text-amber-300",
    bar: "bg-amber-500",
  },
  {
    label: "上线运行",
    ids: ["sim-test", "infer"],
    tone: "text-emerald-300",
    bar: "bg-emerald-500",
  },
  {
    label: "越用越好（循环）",
    ids: ["hil", "finetune", "deploy"],
    tone: "text-rose-300",
    bar: "bg-rose-500",
  },
];

const groupOf = (id: string) => GROUPS.find((g) => g.ids.includes(id))!;

/**
 * 首页最上面的"完整闭环"：一条可点的步骤条 + 选中步骤的说明卡。
 * 每一步写清楚在哪点、怎么做、做完是什么样，"去这一步"直达对应页面。
 */
const WholeLoopGuide: React.FC = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const stateStep = (location.state as { loopStep?: string } | null)?.loopStep;

  const [open, setOpen] = useState(() => read(OPEN_KEY) !== "0");
  const [track, setTrack] = useState<LoopTrack>(() =>
    read(TRACK_KEY) === "sim" ? "sim" : "real",
  );
  const [selected, setSelected] = useState<string>(() => {
    const saved = stateStep ?? read(STEP_KEY);
    return LOOP_STEPS.some((s) => s.id === saved) ? saved! : "calibrate";
  });

  // 从别的页面的闭环导航点"看完整流程"回来时，展开并选中那一步。
  useEffect(() => {
    if (stateStep && LOOP_STEPS.some((s) => s.id === stateStep)) {
      setSelected(stateStep);
      setOpen(true);
    }
  }, [stateStep]);

  useEffect(() => write(OPEN_KEY, open ? "1" : "0"), [open]);
  useEffect(() => write(TRACK_KEY, track), [track]);
  useEffect(() => write(STEP_KEY, selected), [selected]);

  const done = useLoopProgress(open);
  const step = LOOP_STEPS.find((s) => s.id === selected) ?? LOOP_STEPS[0];

  if (!open) {
    return (
      <section
        className="border-b border-gray-800 bg-gray-950"
        data-testid="whole-loop-collapsed"
      >
        <div className="mx-auto max-w-7xl px-4 py-2 flex items-center gap-3 text-sm">
          <Repeat className="h-4 w-4 text-rose-300 shrink-0" />
          <span className="font-semibold shrink-0">完整闭环</span>
          <span className="text-gray-400 truncate">
            {MAIN_STEPS.map((s) => `${s.n} ${s.title}`).join(" → ")} ↺
          </span>
          <button
            className="ml-auto shrink-0 flex items-center gap-1 text-blue-300 hover:text-blue-200"
            onClick={() => setOpen(true)}
            data-testid="whole-loop-expand"
          >
            展开 <ChevronDown className="h-4 w-4" />
          </button>
        </div>
      </section>
    );
  }

  return (
    <section
      className="border-b border-gray-800 bg-gradient-to-b from-gray-900 to-black"
      data-testid="whole-loop"
      aria-label="完整闭环流程"
    >
      <div className="mx-auto max-w-7xl px-4 py-4">
        {/* 标题行 */}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <div className="flex items-center gap-2">
            <Repeat className="h-5 w-5 text-rose-300" />
            <h2 className="text-lg font-bold">完整闭环 · 新手照着走</h2>
          </div>
          <p className="text-sm text-gray-400">
            从标定到模型越用越好，一共 8 步；点一步看怎么做，「去这一步」直达对应页面。
          </p>
          <div className="ml-auto flex items-center gap-2">
            <div
              className="flex rounded-md border border-gray-700 p-0.5 text-sm"
              role="tablist"
            >
              {(
                [
                  ["real", "接真臂"],
                  ["sim", "模拟臂演练（不接臂）"],
                ] as [LoopTrack, string][]
              ).map(([k, label]) => (
                <button
                  key={k}
                  role="tab"
                  aria-selected={track === k}
                  onClick={() => setTrack(k)}
                  className={cn(
                    "rounded px-2.5 py-1",
                    track === k
                      ? "bg-gray-200 text-gray-900 font-medium"
                      : "text-gray-300 hover:text-white",
                  )}
                  data-testid={`whole-loop-track-${k}`}
                >
                  {label}
                </button>
              ))}
            </div>
            <button
              className="flex items-center gap-1 text-sm text-gray-400 hover:text-white"
              onClick={() => setOpen(false)}
              data-testid="whole-loop-collapse"
            >
              收起 <ChevronUp className="h-4 w-4" />
            </button>
          </div>
        </div>

        {track === "sim" && (
          <p className="mt-2 text-sm text-emerald-300/90">
            第一次用建议先走这条：不接臂、不要模型和 GPU，用模拟臂和演示模型把 2→8 步完整走一遍，大约 10 分钟。
          </p>
        )}

        {/* 步骤条 */}
        <ol
          className="mt-4 grid gap-2 grid-cols-2 sm:grid-cols-4 lg:grid-cols-[repeat(4,minmax(0,1fr))_minmax(0,0.7fr)_repeat(4,minmax(0,1fr))]"
          data-testid="whole-loop-steps"
        >
          {LOOP_STEPS.map((s) => (
            <StepChip
              key={s.id}
              step={s}
              active={s.id === selected}
              done={done.has(s.id)}
              onClick={() => setSelected(s.id)}
            />
          ))}
          {/* 循环回到第 6 步 */}
          <li
            className="col-span-2 sm:col-span-4 lg:col-span-3 lg:col-start-7 flex items-center gap-2 text-xs text-rose-300"
            data-testid="whole-loop-back"
          >
            <span className="h-3 flex-1 rounded-b-md border-x-2 border-b-2 border-rose-500/60" />
            <Repeat className="h-3.5 w-3.5 shrink-0" />
            <span className="shrink-0">第 8 步做完回到第 6 步，每一轮要人接管的次数越来越少</span>
            <span className="h-3 flex-1 rounded-b-md border-x-2 border-b-2 border-rose-500/60" />
          </li>
        </ol>

        {/* 选中步骤的说明 */}
        <StepDetail
          step={step}
          track={track}
          done={done.has(step.id)}
          onGo={() => step.route && navigate(step.route)}
          onSelect={setSelected}
        />

        <p className="mt-3 flex items-center gap-1.5 text-xs text-gray-500">
          <OctagonX className="h-3.5 w-3.5 text-red-400" />
          任何时候：按 Esc 或每页左下角红色「急停」。臂动的时候人在旁边，手边能断电。真机细节和待测清单见仓库里的 PLATFORM_M1–M4.md。
        </p>
      </div>
    </section>
  );
};

const StepChip: React.FC<{
  step: LoopStep;
  active: boolean;
  done: boolean;
  onClick: () => void;
}> = ({ step, active, done, onClick }) => {
  const g = groupOf(step.id);
  return (
    <li className="min-w-0">
      <button
        onClick={onClick}
        aria-current={active ? "step" : undefined}
        data-testid={`whole-loop-step-${step.id}`}
        className={cn(
          "relative flex h-full w-full flex-col justify-start rounded-lg border px-2.5 pb-2 pt-3 text-left transition-colors overflow-hidden",
          step.optional ? "border-dashed" : "",
          active
            ? "border-white bg-gray-800"
            : "border-gray-700 bg-gray-900 hover:border-gray-500 hover:bg-gray-800/70",
        )}
      >
        <span className={cn("absolute inset-x-0 top-0 h-1", g.bar, step.optional && "opacity-40")} />
        <span className={cn("block text-[11px]", g.tone)}>{g.label}</span>
        <span className="mt-0.5 flex items-center gap-1.5">
          <span
            className={cn(
              "flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-xs font-bold",
              done
                ? "bg-green-500 text-black"
                : step.optional
                  ? "border border-dashed border-gray-500 text-gray-400"
                  : "bg-gray-200 text-gray-900",
            )}
          >
            {done ? <Check className="h-3.5 w-3.5" /> : step.optional ? "?" : step.n}
          </span>
          <span
            className={cn(
              "font-semibold leading-tight",
              step.optional ? "text-sm text-gray-400" : "text-sm",
            )}
          >
            {step.title}
          </span>
        </span>
        <span className="mt-1 block text-xs leading-snug text-gray-400">
          {step.wip ? "开发中" : step.short}
        </span>
      </button>
    </li>
  );
};

const StepDetail: React.FC<{
  step: LoopStep;
  track: LoopTrack;
  done: boolean;
  onGo: () => void;
  onSelect: (id: string) => void;
}> = ({ step, track, done, onGo, onSelect }) => {
  const prev = step.optional ? MAIN_STEPS.find((s) => s.id === "train")! : prevMainStep(step.id);
  const next = step.optional ? MAIN_STEPS.find((s) => s.id === "infer")! : nextMainStep(step.id);
  const howto = track === "sim" ? step.sim : step.real;
  return (
    <div
      className="mt-3 rounded-lg border border-gray-700 bg-gray-900 p-4"
      data-testid="whole-loop-detail"
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <h3 className="text-base font-bold">
          {step.optional ? "可选" : `第 ${step.n} 步`}：{step.title}
          {step.wip && "（开发中）"}
        </h3>
        {done && (
          <span className="flex items-center gap-1 rounded bg-green-900/60 px-2 py-0.5 text-xs text-green-300">
            <CircleCheck className="h-3.5 w-3.5" /> 检测到已经做过
          </span>
        )}
        <span className="text-sm text-gray-400">在哪：{step.where}</span>
        <div className="ml-auto flex items-center gap-2">
          {prev && (
            <button
              className="flex items-center text-sm text-gray-400 hover:text-white"
              onClick={() => onSelect(prev.id)}
            >
              <ChevronLeft className="h-4 w-4" /> 上一步
            </button>
          )}
          {next && (
            <button
              className="flex items-center text-sm text-gray-400 hover:text-white"
              onClick={() => onSelect(next.id)}
              data-testid="whole-loop-next"
            >
              {step.id === "deploy" ? "回到第 6 步" : "下一步"}
              <ChevronRight className="h-4 w-4" />
            </button>
          )}
          {step.route && (
            <button
              onClick={onGo}
              className="flex items-center gap-1 rounded-md bg-blue-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-blue-500"
              data-testid="whole-loop-go"
            >
              去这一步 <ArrowRight className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      <div className="mt-3 grid gap-4 md:grid-cols-[1.6fr_1fr]">
        <div>
          <div className="mb-1 text-xs font-semibold text-gray-400">
            怎么做{track === "sim" ? "（模拟臂演练）" : "（接真臂）"}
          </div>
          <ol className="list-decimal space-y-1 pl-5 text-sm text-gray-200">
            {howto.map((t, i) => (
              <li key={i}>{t}</li>
            ))}
          </ol>
        </div>
        <div className="space-y-3">
          <div className="rounded-md border border-green-800 bg-green-950/40 p-3">
            <div className="mb-1 flex items-center gap-1 text-xs font-semibold text-green-300">
              <CircleCheck className="h-3.5 w-3.5" /> 做完的标志
            </div>
            <p className="text-sm text-gray-200">{step.done}</p>
          </div>
          {step.tips && step.tips.length > 0 && (
            <div>
              <div className="mb-1 text-xs font-semibold text-amber-300">注意</div>
              <ul className="list-disc space-y-1 pl-5 text-sm text-gray-300">
                {step.tips.map((t, i) => (
                  <li key={i}>{t}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default WholeLoopGuide;
