// @vitest-environment jsdom
import React, { act } from "react";
import { createRoot, Root } from "react-dom/client";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import WholeLoopGuide from "./WholeLoopGuide";
import LoopNavigator from "./LoopNavigator";
import { LOOP_STEPS, MAIN_STEPS, nextMainStep, stepsForPath } from "@/lib/wholeLoop";

vi.mock("@/hooks/useLoopProgress", () => ({
  useLoopProgress: () => new Set(["calibrate"]),
}));

let root: Root;
let container: HTMLDivElement;

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  localStorage.clear();
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});
afterEach(() => {
  act(() => root.unmount());
  container.remove();
});

const q = (id: string) => container.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;
const click = (el: HTMLElement | null) => act(() => el!.click());

test("八个主线步骤，每一步都有页面、做法和完成标志；第 8 步回到第 6 步", () => {
  expect(MAIN_STEPS.map((s) => s.n)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  for (const s of MAIN_STEPS) {
    expect(s.route).toMatch(/^\//);
    expect(s.real.length).toBeGreaterThan(0);
    expect(s.sim.length).toBeGreaterThan(0);
    expect(s.done).not.toBe("");
  }
  expect(nextMainStep("deploy")?.id).toBe("hil");
  expect(stepsForPath("/inference-center")[0].id).toBe("infer");
  expect(stepsForPath("/inference")[0].id).toBe("infer");
  expect(stepsForPath("/training/abc")[0].id).toBe("train");
  expect(stepsForPath("/hil").map((s) => s.id)).toEqual(["hil", "finetune", "deploy"]);
  expect(stepsForPath("/")).toEqual([]);
});

test("首页流程图：点步骤看说明，切换模拟臂，去这一步，收起后记住", () => {
  act(() =>
    root.render(
      <MemoryRouter>
        <WholeLoopGuide />
      </MemoryRouter>,
    ),
  );
  expect(container.querySelectorAll('[data-testid^="whole-loop-step-"]').length).toBe(
    LOOP_STEPS.length,
  );
  // 默认第 1 步，检测到已标定
  expect(q("whole-loop-detail")!.textContent).toContain("第 1 步：标定两条臂");
  expect(q("whole-loop-detail")!.textContent).toContain("检测到已经做过");

  click(q("whole-loop-step-infer"));
  expect(q("whole-loop-detail")!.textContent).toContain("第 5 步：推理");
  expect(q("whole-loop-detail")!.textContent).toContain("云端 AutoDL");

  click(q("whole-loop-track-sim"));
  expect(q("whole-loop-detail")!.textContent).toContain("用演示模型");

  click(q("whole-loop-next"));
  expect(q("whole-loop-detail")!.textContent).toContain("第 6 步：接管纠正");

  click(q("whole-loop-collapse"));
  expect(q("whole-loop")).toBeNull();
  expect(q("whole-loop-collapsed")).not.toBeNull();
  expect(localStorage.getItem("lelab:whole-loop-open")).toBe("0");
});

test("功能页底部的闭环导航：推理中心显示第 5 步和下一步", () => {
  act(() =>
    root.render(
      <MemoryRouter initialEntries={["/inference-center"]}>
        <LoopNavigator />
      </MemoryRouter>,
    ),
  );
  expect(q("loop-nav")!.textContent).toContain("第 5/8 步 · 推理");
  expect(q("loop-nav-next")!.textContent).toContain("接管纠正");
  click(q("loop-nav-toggle"));
  expect(q("loop-nav")!.textContent).toContain("做完的标志");
  click(q("loop-nav-minimize"));
  expect(q("loop-nav")).toBeNull();
  expect(q("loop-nav-min")!.textContent).toContain("5/8");
});

test("接管续训页是 6–8 步的循环，不画下一步；首页不显示导航", () => {
  act(() =>
    root.render(
      <MemoryRouter initialEntries={["/hil"]}>
        <LoopNavigator />
      </MemoryRouter>,
    ),
  );
  expect(q("loop-nav")!.textContent).toContain("第 6–8 步");
  expect(q("loop-nav-next")).toBeNull();
  act(() => root.unmount());
  root = createRoot(container);
  act(() =>
    root.render(
      <MemoryRouter initialEntries={["/"]}>
        <LoopNavigator />
      </MemoryRouter>,
    ),
  );
  expect(q("loop-nav")).toBeNull();
});
