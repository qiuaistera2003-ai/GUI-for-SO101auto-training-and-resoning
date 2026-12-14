import React from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Input } from "@/components/ui/input";
import { ConfigComponentProps } from "../types";
import { RunnerFlavor } from "@/lib/jobsApi";
import SshTargetFields from "./SshTargetFields";

interface TargetCardProps extends ConfigComponentProps {
  authenticated: boolean;
  flavors: RunnerFlavor[];
  loading: boolean;
}

const formatHourly = (unitCostUsd: number, unitLabel: string): string => {
  const hourly = unitLabel === "minute" ? unitCostUsd * 60 : unitCostUsd;
  return `$${hourly.toFixed(2)}/hr`;
};

const formatFlavorLine = (f: RunnerFlavor): string => {
  const accel = f.accelerator ? f.accelerator : f.cpu;
  return `${f.pretty_name} · ${accel} · ${formatHourly(f.unit_cost_usd, f.unit_label)}`;
};

const TargetCard: React.FC<TargetCardProps> = ({
  config,
  updateConfig,
  authenticated,
  flavors,
  loading,
}) => {
  const target = config.target;
  const value =
    target.runner === "local"
      ? "local"
      : target.runner === "ssh_cloud"
      ? "ssh"
      : `hf:${target.flavor ?? ""}`;

  const handleChange = (v: string) => {
    // 设备选项在本机和云端不一样（本机 auto/cpu，云端 cuda/mps/cpu），换位置时清掉
    if (v !== value) updateConfig("policy_device", undefined);
    if (v === "local") {
      updateConfig("target", { runner: "local" });
    } else if (v === "ssh") {
      updateConfig("target", { runner: "ssh_cloud", ssh: target.ssh, fetch_final: target.fetch_final ?? false });
    } else if (v.startsWith("hf:")) {
      const flavor = v.slice("hf:".length);
      updateConfig("target", { runner: "hf_cloud", flavor });
    }
  };

  return (
    <Card className="bg-slate-800/50 border-slate-700 rounded-xl">
      <CardHeader>
        <CardTitle className="text-white">Compute target</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <div>
          <Label className="text-slate-300">Run training on</Label>
          <Select value={value} onValueChange={handleChange}>
            <SelectTrigger className="bg-slate-900 border-slate-600 text-white rounded-lg mt-1">
              <SelectValue placeholder={loading ? "Loading…" : "Select target"} />
            </SelectTrigger>
            <SelectContent className="bg-slate-800 border-slate-600 text-white">
              <SelectItem value="local">Local — your machine (free)</SelectItem>
              <SelectItem value="ssh">云端（SSH）— AutoDL 或任何能 SSH 登录的机器</SelectItem>
              {flavors.map((f) => (
                <SelectItem
                  key={f.name}
                  value={`hf:${f.name}`}
                  disabled={!authenticated}
                >
                  {formatFlavorLine(f)}
                  {!authenticated && (
                    <span className="text-amber-300 ml-2 text-xs">
                      log in to HF
                    </span>
                  )}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {target.runner === "hf_cloud" && (
            <p className="text-xs text-slate-500 mt-1">
              Cost shown is per running hour. Final policy uploads to your HF
              account when training completes.
            </p>
          )}
        </div>
        {target.runner === "ssh_cloud" && (
          <SshTargetFields config={config} updateConfig={updateConfig} />
        )}
        {target.runner !== "hf_cloud" && (
          <div>
            <Label className="text-slate-300">从已有模型继续训（微调，可选）</Label>
            <Input
              value={config.policy_path ?? ""}
              onChange={(e) => updateConfig("policy_path", e.target.value || undefined)}
              placeholder={
                target.runner === "ssh_cloud"
                  ? "本机检查点目录（会上传）、云端路径，或 Hugging Face 模型名，如 lerobot/pi05_base"
                  : "本机检查点目录（…/pretrained_model），或 Hugging Face 模型名"
              }
              className="bg-slate-900 border-slate-600 text-white rounded-lg mt-1"
              data-testid="policy-path"
            />
            <p className="text-xs text-slate-500 mt-1">
              填了就用 --policy.path 从这个模型接着训，结构和策略类型都按它的 config.json；空着就按上面选的策略从头训。
            </p>
          </div>
        )}
      </CardContent>
    </Card>
  );
};

export default TargetCard;
