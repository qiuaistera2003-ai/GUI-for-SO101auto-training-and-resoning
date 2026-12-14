import React, { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Download, Loader2, Cloud, Copy } from "lucide-react";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import { JobCheckpoint, listJobCheckpoints } from "@/lib/checkpointsApi";
import { fetchJobCheckpoint } from "@/lib/jobsApi";

interface Props {
  jobId: string;
  checkpoint: JobCheckpoint | undefined;
  /** 取回过程中轮询到的新检查点列表 */
  onCheckpoints: (cks: JobCheckpoint[]) => void;
  compact?: boolean;
}

/**
 * 云端（SSH）训练的检查点：还在云端的显示「取回本机」（带进度），已取回的显示"本机 + 云端"。
 * 云端路径可以复制，推理中心「云端检查点路径」填它就能直接在云端推理，不用取回。
 */
const SshCheckpointFetch: React.FC<Props> = ({ jobId, checkpoint, onCheckpoints, compact }) => {
  const { baseUrl, fetchWithHeaders } = useApi();
  const { toast } = useToast();
  const [starting, setStarting] = useState(false);
  const fetching = checkpoint?.fetch_state === "running";
  const onCheckpointsRef = useRef(onCheckpoints);
  onCheckpointsRef.current = onCheckpoints;

  useEffect(() => {
    if (!fetching) return;
    const id = setInterval(() => {
      listJobCheckpoints(baseUrl, fetchWithHeaders, jobId)
        .then((cks) => onCheckpointsRef.current(cks))
        .catch(() => {});
    }, 1500);
    return () => clearInterval(id);
  }, [fetching, baseUrl, fetchWithHeaders, jobId]);

  if (!checkpoint?.remote_path) return null;

  const copyRemote = (e: React.MouseEvent) => {
    e.stopPropagation();
    navigator.clipboard?.writeText(checkpoint.remote_path ?? "").then(
      () => toast({ title: "已复制云端路径", description: checkpoint.remote_path ?? "" }),
      () => {},
    );
  };

  const start = async (e: React.MouseEvent) => {
    e.stopPropagation();
    setStarting(true);
    try {
      await fetchJobCheckpoint(baseUrl, fetchWithHeaders, jobId, checkpoint.step);
      onCheckpoints(await listJobCheckpoints(baseUrl, fetchWithHeaders, jobId));
    } catch (err) {
      toast({
        title: "取回失败",
        description: err instanceof Error ? err.message : String(err),
        variant: "destructive",
      });
    } finally {
      setStarting(false);
    }
  };

  const copyBtn = (
    <Button
      size="icon"
      variant="ghost"
      onClick={copyRemote}
      className="h-8 w-8 text-slate-400 hover:text-white"
      title={`复制云端路径：${checkpoint.remote_path}`}
      aria-label="复制云端路径"
    >
      <Copy className="w-3.5 h-3.5" />
    </Button>
  );

  if (checkpoint.source !== "ssh") {
    return (
      <span className="flex items-center gap-1 text-xs text-slate-400" data-testid="ckpt-fetched">
        <Cloud className="w-3.5 h-3.5 text-sky-400" />
        {!compact && "已取回本机"}
        {copyBtn}
      </span>
    );
  }

  const pct = checkpoint.fetch_progress != null ? Math.round(checkpoint.fetch_progress * 100) : null;
  return (
    <span className="flex items-center gap-1.5" data-testid="ckpt-remote">
      <Button
        size="sm"
        onClick={start}
        disabled={fetching || starting}
        className="h-8 bg-sky-600 hover:bg-sky-700 text-white text-xs px-2"
        title="把这个检查点从云端下载到本机（推理位置是本机时要先取回）"
        data-testid="btn-fetch-ckpt"
      >
        {fetching || starting ? (
          <Loader2 className="w-3.5 h-3.5 mr-1 animate-spin" />
        ) : (
          <Download className="w-3.5 h-3.5 mr-1" />
        )}
        {fetching ? `取回中${pct != null ? ` ${pct}%` : "…"}` : "取回本机"}
      </Button>
      {copyBtn}
      {checkpoint.fetch_state === "failed" && (
        <span className="text-xs text-red-300 truncate max-w-[180px]" title={checkpoint.fetch_error ?? ""}>
          {checkpoint.fetch_error}
        </span>
      )}
    </span>
  );
};

export default SshCheckpointFetch;
