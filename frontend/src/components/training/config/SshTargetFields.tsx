import React, { useEffect, useState } from "react";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Loader2, PlugZap, CheckCircle2, XCircle, AlertTriangle } from "lucide-react";
import { useApi } from "@/contexts/ApiContext";
import {
  EMPTY_SSH,
  SshCheckResult,
  SshPreset,
  SshSettings,
  checkSshRunner,
  getSshRunners,
  parseSshCommand,
} from "@/lib/jobsApi";
import { ConfigComponentProps } from "../types";

/**
 * 「在哪训练」选了云端（SSH）时的设置：目标机（可从推理中心某个档案的「云端」导入，或粘贴 AutoDL 登录命令）、
 * 测试连接、云端用的设备、训练完是否自动取回。
 */
const SshTargetFields: React.FC<ConfigComponentProps> = ({ config, updateConfig }) => {
  const { baseUrl, fetchWithHeaders } = useApi();
  const target = config.target;
  const ssh: SshSettings = target.ssh ?? EMPTY_SSH;
  const [presets, setPresets] = useState<SshPreset[]>([]);
  const [loginCmd, setLoginCmd] = useState("");
  const [parseError, setParseError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [check, setCheck] = useState<SshCheckResult | null>(null);
  const [checkError, setCheckError] = useState<string | null>(null);

  const setSsh = (patch: Partial<SshSettings>) => {
    updateConfig("target", { ...target, ssh: { ...ssh, ...patch } });
    setCheck(null);
    setCheckError(null);
  };

  useEffect(() => {
    let cancelled = false;
    getSshRunners(baseUrl, fetchWithHeaders)
      .then((r) => {
        if (cancelled) return;
        setPresets(r.presets);
        // 第一次切到云端：用上次训练用的那台；没有就用推理中心第一个填过云端的档案
        if (!target.ssh?.host) {
          const init = r.last ?? r.presets[0]?.ssh;
          if (init) updateConfig("target", { ...target, ssh: { ...EMPTY_SSH, ...init } });
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseUrl, fetchWithHeaders]);

  const applyLogin = async () => {
    setParseError(null);
    try {
      const parsed = await parseSshCommand(baseUrl, fetchWithHeaders, loginCmd);
      setSsh(parsed);
      setLoginCmd("");
    } catch (e) {
      setParseError(e instanceof Error ? e.message : String(e));
    }
  };

  const runCheck = async () => {
    setChecking(true);
    setCheck(null);
    setCheckError(null);
    try {
      setCheck(await checkSshRunner(baseUrl, fetchWithHeaders, ssh));
    } catch (e) {
      setCheckError(e instanceof Error ? e.message : String(e));
    } finally {
      setChecking(false);
    }
  };

  const field = (
    key: keyof SshSettings,
    label: string,
    placeholder: string,
    opts: { type?: string; className?: string } = {},
  ) => (
    <div className={opts.className}>
      <Label className="text-slate-300 text-xs">{label}</Label>
      <Input
        type={opts.type ?? "text"}
        value={String(ssh[key] ?? "")}
        placeholder={placeholder}
        onChange={(e) =>
          setSsh({
            [key]: opts.type === "number" ? Number(e.target.value) || 22 : e.target.value,
          } as Partial<SshSettings>)
        }
        className="bg-slate-900 border-slate-600 text-white rounded-lg mt-1 h-8 text-sm"
        data-testid={`ssh-${key}`}
      />
    </div>
  );

  const info = check?.info ?? {};
  const ok = check && check.code === 0;

  return (
    <div className="space-y-3 rounded-lg border border-slate-700 bg-slate-900/40 p-3" data-testid="ssh-target">
      <p className="text-xs text-slate-400">
        平台会把数据集（和微调的起点模型）经 SSH 传到这台机器，在那里用 nohup 跑 lerobot-train。
        SSH 断线、关掉本机平台都不影响训练，重新连上后接着看进度。只支持密钥登录；目标机要是 Linux 或 macOS，
        并且装好 LeRobot v0.7.0。
      </p>

      {presets.length > 0 && (
        <div>
          <Label className="text-slate-300 text-xs">用推理中心里填过的云端</Label>
          <Select
            value=""
            onValueChange={(v) => {
              const p = presets.find((x) => x.profile === v);
              if (p) setSsh({ ...EMPTY_SSH, ...p.ssh });
            }}
          >
            <SelectTrigger className="bg-slate-900 border-slate-600 text-white rounded-lg mt-1 h-8 text-sm">
              <SelectValue placeholder="选一个档案…" />
            </SelectTrigger>
            <SelectContent className="bg-slate-800 border-slate-600 text-white">
              {presets.map((p) => (
                <SelectItem key={p.profile} value={p.profile}>
                  {p.profile} · {p.ssh.user}@{p.ssh.host}:{p.ssh.port}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      )}

      <div>
        <Label className="text-slate-300 text-xs">或粘贴登录命令（AutoDL 控制台「登录指令」）</Label>
        <div className="flex gap-2 mt-1">
          <Input
            value={loginCmd}
            placeholder="ssh -p 12345 root@connect.xxx.seetacloud.com"
            onChange={(e) => setLoginCmd(e.target.value)}
            className="bg-slate-900 border-slate-600 text-white rounded-lg h-8 text-sm"
            data-testid="ssh-login-cmd"
          />
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={!loginCmd.trim()}
            onClick={applyLogin}
            className="h-8 border-slate-600 bg-slate-800 text-slate-200"
          >
            填入
          </Button>
        </div>
        {parseError && <p className="text-xs text-red-300 mt-1">{parseError}</p>}
      </div>

      <div className="grid grid-cols-6 gap-2">
        {field("host", "主机", "connect.xxx.seetacloud.com", { className: "col-span-3" })}
        {field("port", "端口", "22", { type: "number", className: "col-span-1" })}
        {field("user", "用户", "root", { className: "col-span-2" })}
      </div>
      {field("key_path", "私钥路径（空 = ssh 默认密钥）", "~/.ssh/id_ed25519")}
      {field("activate", "激活命令（启动训练前执行）", "source /root/miniconda3/bin/activate lerobot07")}
      {field("workdir", "工作目录（数据集、模型、训练输出放这里）", "/root/autodl-tmp/lelab")}

      <div className="flex items-center gap-3">
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={!ssh.host.trim() || checking}
          onClick={runCheck}
          className="h-8 border-slate-600 bg-slate-800 text-slate-200"
          data-testid="ssh-check"
        >
          {checking ? <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" /> : <PlugZap className="w-3.5 h-3.5 mr-1.5" />}
          测试连接
        </Button>
        {check && (
          <span className={`text-xs flex items-center gap-1 ${ok ? "text-green-400" : "text-red-300"}`}>
            {ok ? <CheckCircle2 className="w-3.5 h-3.5" /> : <XCircle className="w-3.5 h-3.5" />}
            {ok ? `已连上 ${info.host ?? ""}（${check.elapsed_ms} ms）` : check.hint || check.stderr.trim().split("\n").pop()}
          </span>
        )}
        {checkError && <span className="text-xs text-red-300">{checkError}</span>}
      </div>
      {ok && (
        <div className="text-xs text-slate-300 space-y-0.5" data-testid="ssh-check-info">
          <div>系统：{String(info.os ?? "?")} · 工作目录：{String(info.workdir ?? "?")}（剩 {String(info.disk_free_gb ?? "?")} GB）</div>
          <div>显卡：{Array.isArray(info.gpu) ? info.gpu.join("；") : "无"}</div>
          <div>LeRobot：{String(info.lerobot ?? "?")} · {String(info.torch ?? "")}</div>
          {check!.warnings.map((w) => (
            <div key={w} className="text-amber-300 flex items-center gap-1">
              <AlertTriangle className="w-3 h-3" /> {w}
            </div>
          ))}
        </div>
      )}

      <div className="grid grid-cols-2 gap-3 items-end">
        <div>
          <Label className="text-slate-300 text-xs">云端训练用的设备</Label>
          <Select
            value={config.policy_device ?? "cuda"}
            onValueChange={(v) => updateConfig("policy_device", v)}
          >
            <SelectTrigger className="bg-slate-900 border-slate-600 text-white rounded-lg mt-1 h-8 text-sm">
              <SelectValue />
            </SelectTrigger>
            <SelectContent className="bg-slate-800 border-slate-600 text-white">
              <SelectItem value="cuda">cuda（NVIDIA 显卡，AutoDL）</SelectItem>
              <SelectItem value="mps">mps（Apple 芯片的 Mac）</SelectItem>
              <SelectItem value="cpu">cpu（只用来试流程）</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <label className="flex items-center gap-2 text-xs text-slate-300 pb-1.5">
          <Checkbox
            checked={!!target.fetch_final}
            onCheckedChange={(v) => updateConfig("target", { ...target, fetch_final: v === true })}
            className="border-slate-400"
            data-testid="ssh-fetch-final"
          />
          训练完自动取回最后一个检查点（大模型建议不勾，直接在云端推理）
        </label>
      </div>
    </div>
  );
};

export default SshTargetFields;
