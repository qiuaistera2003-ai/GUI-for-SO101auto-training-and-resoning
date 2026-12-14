import { useEffect, useState } from "react";
import type { Fetcher } from "./apiClient";

// 模型精度开关（和后端 lelab/precision.py 对应）。
// auto：不改，跟模型 / 检查点自己的设置；fp32：32 位；half：16 位
// （π0.5 这类大模型把参数存成 bfloat16，ACT 这类小模型只能用 fp16 混合精度 AMP）。
export type Precision = "auto" | "fp32" | "half";

export const PRECISION_OPTIONS: { value: Precision; label: string }[] = [
  { value: "auto", label: "跟检查点 / 模型默认" },
  { value: "fp32", label: "32 位（float32）" },
  { value: "half", label: "16 位（省显存、更快）" },
];

export const PRECISION_HINT =
  "模型参数用多少位来存和算。16 位：π0.5 等大模型参数换成 bfloat16，显存约减半、推理更快；" +
  "ACT 等小模型只能用混合精度（AMP），只在 NVIDIA 显卡上生效。";

// 后端 PrecisionPlan.to_dict()
export interface PrecisionPlan {
  requested: Precision;
  method: "checkpoint" | "weights" | "amp" | "none" | "server";
  dtype: string | null;
  use_amp: boolean | null;
  mixed_precision: string | null;
  effective: string;
  warning: string | null;
}

export type TrainingPrecisionPlan = PrecisionPlan & {
  device: string | null;
  weights: boolean;
};

// 训练 / 微调：这个模型选这一档实际会怎么训练（后端 GET /system/precision-plan）
export function useTrainingPrecisionPlan(
  baseUrl: string,
  fetcher: Fetcher,
  policyType: string | null | undefined,
  precision: Precision,
  runner: string = "local",
  device?: string | null,
): TrainingPrecisionPlan | null {
  const [plan, setPlan] = useState<TrainingPrecisionPlan | null>(null);
  useEffect(() => {
    if (!policyType) {
      setPlan(null);
      return;
    }
    const q = new URLSearchParams({ policy_type: policyType, precision, runner });
    if (device) q.set("device", device);
    let alive = true;
    fetcher(`${baseUrl}/system/precision-plan?${q}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => alive && setPlan(d))
      .catch(() => alive && setPlan(null));
    return () => {
      alive = false;
    };
  }, [baseUrl, fetcher, policyType, precision, runner, device]);
  return plan;
}
