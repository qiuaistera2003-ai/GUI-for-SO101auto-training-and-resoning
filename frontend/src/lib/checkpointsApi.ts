import { Fetcher, apiRequest } from "./apiClient";

export interface JobCheckpoint {
  step: number;
  // ssh：云端（SSH）训练、还没取回本机的检查点
  source: "local" | "hub" | "ssh";
  ref: string;
  // 云端（SSH）训练：检查点在云端的目录（取回后也保留）
  remote_path?: string | null;
  fetch_state?: "running" | "failed" | null;
  fetch_progress?: number | null;
  fetch_error?: string | null;
}

/** Camera name → the resolution a checkpoint was trained or a dataset recorded at. */
export type ImageFeatures = Record<string, { height: number; width: number }>;

export interface PolicyConfigSummary {
  policy_type: string | null;
  image_features: ImageFeatures;
  requires_task: boolean;
}

export async function listJobCheckpoints(
  baseUrl: string,
  fetcher: Fetcher,
  jobId: string,
  signal?: AbortSignal,
): Promise<JobCheckpoint[]> {
  const body = await apiRequest<{ checkpoints: JobCheckpoint[] }>(
    baseUrl,
    fetcher,
    `/jobs/${jobId}/checkpoints`,
    { signal, action: "List checkpoints" },
  );
  return body.checkpoints;
}

export async function getCheckpointPolicyConfig(
  baseUrl: string,
  fetcher: Fetcher,
  jobId: string,
  step: number,
  signal?: AbortSignal,
): Promise<PolicyConfigSummary> {
  return apiRequest<PolicyConfigSummary>(
    baseUrl,
    fetcher,
    `/jobs/${jobId}/checkpoints/${step}/policy-config`,
    { signal, action: "Load policy config" },
  );
}
