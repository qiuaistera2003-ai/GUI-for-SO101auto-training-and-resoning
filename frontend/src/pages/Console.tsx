import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  ArrowLeft,
  Copy,
  Pause,
  Pencil,
  Play,
  Plug,
  PlugZap,
  RotateCcw,
  ShieldAlert,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import DualArmViewer from "@/components/platform/DualArmViewer";
import ArmControlPanel from "@/components/platform/ArmControlPanel";
import type { TelemetryM2 } from "@/lib/m2Api";
import EstopButton, { useEstop } from "@/components/platform/EstopButton";
import StateBanner from "@/components/platform/StateBanner";
import ProfileEditor from "@/components/platform/ProfileEditor";
import SimScenePanel from "@/components/platform/SimScenePanel";
import { isMujocoSession } from "@/lib/platformApi";
import TelemetryTable from "@/components/platform/TelemetryTable";
import TrackingChart from "@/components/platform/TrackingChart";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import { usePlatform } from "@/hooks/usePlatform";
import {
  MOTORS,
  MOTOR_LABELS,
  platformApi,
  type EquivalentCommand,
  type ModeInfo,
  type Profile,
} from "@/lib/platformApi";
import { cn } from "@/lib/utils";

const BACKEND_LABEL: Record<string, string> = {
  sim: "模拟臂",
  fakebus: "假总线（真 LeRobot 类）",
  real: "真机",
  mujoco: "MuJoCo 仿真",
};

const Panel: React.FC<{
  title: string;
  children: React.ReactNode;
  className?: string;
  right?: React.ReactNode;
}> = ({ title, children, className, right }) => (
  <section
    className={cn(
      "bg-gray-900 border border-gray-800 rounded-lg p-3",
      className,
    )}
  >
    <div className="flex items-center justify-between mb-2">
      <h3 className="text-sm font-semibold text-gray-200">{title}</h3>
      {right}
    </div>
    {children}
  </section>
);

const ConsolePage: React.FC = () => {
  const navigate = useNavigate();
  const { toast } = useToast();
  const { baseUrl, fetchWithHeaders } = useApi();
  const { connected, status, telemetry, events, history } =
    usePlatform("operator");
  const { trigger: estop } = useEstop();

  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [selected, setSelected] = useState<string>("sim-default");
  const [modes, setModes] = useState<ModeInfo[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [chartJoint, setChartJoint] = useState<string>("shoulder_pan");
  const [cmd, setCmd] = useState<EquivalentCommand | null>(null);
  const [editing, setEditing] = useState(false);

  const lifecycle = status?.lifecycle ?? "idle";
  const state = status?.state ?? "idle";
  const running = lifecycle === "running";
  const activeProfile =
    status?.profile ?? profiles.find((p) => p.name === selected) ?? null;
  const isSimLike =
    activeProfile?.backend === "sim" ||
    activeProfile?.backend === "fakebus" ||
    activeProfile?.backend === "mujoco";
  // 模拟主臂（sim 后端，或 mujoco 后端没接真主臂）才能注入主臂故障
  const simLeader =
    activeProfile?.backend === "sim" ||
    (activeProfile?.backend === "mujoco" && !telemetry?.hw?.leader_real);

  const modeLabel = useCallback(
    (m: string) => modes.find((x) => x.name === m)?.label || m,
    [modes],
  );

  const reloadProfiles = useCallback(() => {
    platformApi
      .profiles(baseUrl, fetchWithHeaders)
      .then((r) => setProfiles(r.profiles))
      .catch(() => {});
  }, [baseUrl, fetchWithHeaders]);

  // 初始数据
  useEffect(() => {
    reloadProfiles();
    platformApi
      .modes(baseUrl, fetchWithHeaders)
      .then((r) => setModes(r.modes))
      .catch(() => {});
  }, [baseUrl, fetchWithHeaders, reloadProfiles]);

  // 会话在跑时，下拉框跟着当前档案
  useEffect(() => {
    if (status?.profile?.name) setSelected(status.profile.name);
  }, [status?.profile?.name]);

  // 等价命令：跟着"当前模式"（没有模式时看镜像遥操作）
  const cmdMode =
    status?.control?.mode && status.control.mode !== "hold"
      ? status.control.mode
      : "teleop_mirror";
  useEffect(() => {
    if (!selected) return;
    platformApi
      .command(baseUrl, fetchWithHeaders, selected, cmdMode)
      .then(setCmd)
      .catch(() => setCmd(null));
  }, [baseUrl, fetchWithHeaders, selected, cmdMode]);

  // Esc = 急停（只在控制台页面；编辑档案对话框开着时 Esc 只关对话框——那时一定没连接）
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !editing) {
        e.preventDefault();
        estop("keyboard_esc");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [estop, editing]);

  const run = useCallback(
    async (label: string, fn: () => Promise<unknown>) => {
      setBusy(label);
      try {
        await fn();
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        toast({
          title: `${label}失败`,
          description: msg.replace(/^.*failed: /, ""),
          variant: "destructive",
        });
      } finally {
        setBusy(null);
      }
    },
    [toast],
  );

  const api = useMemo(
    () => ({
      start: () =>
        run("连接", () =>
          platformApi.start(baseUrl, fetchWithHeaders, selected),
        ),
      stop: () =>
        run("断开", () => platformApi.stop(baseUrl, fetchWithHeaders)),
      mode: (m: string) =>
        run(modeLabel(m), () =>
          platformApi.setMode(baseUrl, fetchWithHeaders, m),
        ),
      pause: () =>
        run("暂停", () => platformApi.pause(baseUrl, fetchWithHeaders)),
      resume: () =>
        run("继续", () => platformApi.resume(baseUrl, fetchWithHeaders)),
      resetEstop: () =>
        run("解除急停", () =>
          platformApi.resetEstop(baseUrl, fetchWithHeaders),
        ),
      resetFault: () =>
        run("故障复位", () =>
          platformApi.resetFault(baseUrl, fetchWithHeaders),
        ),
      sim: (kind: string, d = 2, args: Record<string, unknown> = {}) =>
        run("模拟故障", () =>
          platformApi.sim(baseUrl, fetchWithHeaders, kind, d, args),
        ),
    }),
    [run, baseUrl, fetchWithHeaders, selected, modeLabel],
  );

  const phase = status?.control?.phase;
  const hasLeader = !!activeProfile?.leader;
  const operatorOk = status?.operator.ok ?? false;
  const disconnectWarn = activeProfile?.safety.disconnect_torque_off;

  const m1Modes = modes.filter((m) => m.module === "M1");
  const laterModes: { label: string; module: string; to: string }[] = [
    {
      label: "本机 / 局域网 / 云端推理（含 RTC）→ 推理中心",
      module: "M3",
      to: "/inference-center",
    },
    { label: "DAgger 接管纠正与续训 → 接管续训", module: "M4", to: "/hil" },
    { label: "示教 / 测试的物体位置与成败 → 泛化热力图", module: "泛化", to: "/genmap" },
  ];

  return (
    <div className="min-h-screen bg-black text-white flex flex-col">
      {/* 顶栏：状态灯 + 大急停 */}
      <header className="sticky top-0 z-30 border-b border-gray-800 bg-black/95 px-4 py-2 flex items-center gap-4">
        <Button
          variant="ghost"
          size="icon"
          onClick={() => navigate("/")}
          className="text-gray-400 hover:text-white hover:bg-gray-800"
        >
          <ArrowLeft className="h-5 w-5" />
        </Button>
        <div className="text-sm text-gray-400 hidden md:block">
          SO101 控制台 <span className="text-gray-600">· M2 主从臂</span>
        </div>
        <div className="flex-1 min-w-0">
          <StateBanner status={status} modeLabel={modeLabel} />
        </div>
        <div className="flex flex-col items-end text-xs text-gray-400">
          <span className={cn(connected ? "text-green-400" : "text-red-400")}>
            {connected ? "● 已连上服务器" : "● 未连上服务器"}
          </span>
          <span
            className={cn(operatorOk ? "text-green-400" : "text-yellow-400")}
            data-testid="operator-chip"
          >
            心跳 {operatorOk ? "正常" : "无"}
            {status?.operator.rtt_ms != null &&
              ` · ${status.operator.rtt_ms.toFixed(0)} ms`}
          </span>
        </div>
        <EstopButton size="lg" />
      </header>

      {status?.legacy_owner && (
        <div className="bg-orange-900/60 text-orange-200 text-sm px-4 py-1">
          LeLab 原有功能「{status.legacy_owner}
          」正在占用机械臂；先在原页面停掉它，才能在这里连接。急停按钮对它同样有效。
        </div>
      )}
      {running && activeProfile && !activeProfile.safety.require_operator && (
        <div className="bg-red-900/60 text-red-200 text-sm px-4 py-1">
          这个档案关闭了"浏览器心跳"保护：页面关掉后机械臂不会自动暂停。只用于脚本测试。
        </div>
      )}

      <div className="flex-1 grid gap-3 p-3 grid-cols-1 xl:grid-cols-[300px_1fr_380px] min-h-0">
        {/* 左：档案与按钮 */}
        <div className="flex flex-col gap-3">
          <Panel title="① 档案">
            <div className="flex gap-2">
              <Select
                value={selected}
                onValueChange={setSelected}
                disabled={lifecycle !== "idle"}
              >
                <SelectTrigger
                  className="bg-gray-800 border-gray-700 flex-1"
                  data-testid="profile-select"
                >
                  <SelectValue placeholder="选择档案" />
                </SelectTrigger>
                <SelectContent>
                  {profiles.map((p) => (
                    <SelectItem key={p.name} value={p.name}>
                      {p.name}（{BACKEND_LABEL[p.backend]}）
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <Button
                size="icon"
                variant="secondary"
                title="编辑档案"
                disabled={lifecycle !== "idle" || !activeProfile}
                onClick={() => setEditing(true)}
                data-testid="btn-edit-profile"
              >
                <Pencil />
              </Button>
            </div>
            <ProfileEditor
              open={editing}
              onOpenChange={setEditing}
              profile={activeProfile}
              onSaved={(p) => {
                reloadProfiles();
                setSelected(p.name);
              }}
            />
            {activeProfile && (
              <div className="mt-2 text-xs text-gray-400 space-y-1">
                <div>{activeProfile.description}</div>
                <div>
                  从臂：{activeProfile.follower.port || "—"} /{" "}
                  {activeProfile.follower.calibration || "—"}
                </div>
                <div>
                  主臂：
                  {activeProfile.leader
                    ? `${activeProfile.leader.port || "—"} / ${activeProfile.leader.calibration || "—"}`
                    : "无"}
                </div>
                <div>
                  {activeProfile.fps} Hz · 心跳超时{" "}
                  {activeProfile.safety.operator_timeout_ms} ms · 急停
                  {activeProfile.safety.estop_action === "hold"
                    ? "原地保持"
                    : "卸力"}
                </div>
              </div>
            )}
            <div className="mt-3 flex gap-2">
              {lifecycle === "idle" || lifecycle === "starting" ? (
                <Button
                  className="flex-1 bg-blue-600 hover:bg-blue-500"
                  onClick={api.start}
                  disabled={
                    lifecycle !== "idle" || !!busy || !!status?.legacy_owner
                  }
                  data-testid="btn-connect"
                >
                  <Plug /> {lifecycle === "starting" ? "连接中…" : "连接"}
                </Button>
              ) : (
                <Button
                  variant="secondary"
                  className="flex-1"
                  onClick={() => {
                    if (
                      disconnectWarn &&
                      activeProfile?.backend === "real" &&
                      !window.confirm(
                        "断开后从臂会卸力掉下来。请先扶住从臂或让它停在安全姿态，确定断开？",
                      )
                    )
                      return;
                    api.stop();
                  }}
                  disabled={lifecycle !== "running" || !!busy}
                  data-testid="btn-disconnect"
                >
                  <PlugZap /> 断开
                </Button>
              )}
            </div>
            {lifecycle === "fault" && (
              <Button
                className="mt-2 w-full bg-purple-700 hover:bg-purple-600"
                onClick={api.resetFault}
              >
                <RotateCcw /> 故障复位
              </Button>
            )}
          </Panel>

          <Panel title="② 操作">
            <div className="grid grid-cols-2 gap-2">
              {m1Modes.map((m) => {
                const current =
                  status?.control?.mode === m.name && phase === "active";
                return (
                  <Button
                    key={m.name}
                    title={m.description}
                    onClick={() => api.mode(m.name)}
                    disabled={
                      !running ||
                      phase === "estop" ||
                      !!busy ||
                      (m.needs_leader && !hasLeader)
                    }
                    className={cn(
                      "h-14 text-base",
                      current
                        ? "bg-green-600 hover:bg-green-600 ring-2 ring-green-300"
                        : "bg-gray-700 hover:bg-gray-600",
                    )}
                    data-testid={`btn-mode-${m.name}`}
                  >
                    {m.label}
                  </Button>
                );
              })}
              {phase === "paused" ? (
                <Button
                  className="h-14 text-base bg-green-700 hover:bg-green-600 col-span-2"
                  onClick={api.resume}
                  disabled={!!busy}
                  data-testid="btn-resume"
                >
                  <Play /> 继续
                </Button>
              ) : (
                <Button
                  className="h-14 text-base bg-yellow-600 hover:bg-yellow-500 col-span-2"
                  onClick={api.pause}
                  disabled={!running || phase !== "active" || !!busy}
                  data-testid="btn-pause"
                >
                  <Pause /> 暂停（保持）
                </Button>
              )}
              {phase === "estop" && (
                <Button
                  className="h-12 col-span-2 bg-red-800 hover:bg-red-700"
                  onClick={api.resetEstop}
                  disabled={!!busy}
                  data-testid="btn-reset-estop"
                >
                  <ShieldAlert /> 解除急停（回到保持）
                </Button>
              )}
            </div>
            <div className="mt-3 text-xs text-gray-500 space-y-0.5">
              {laterModes.map((m) => (
                <div key={m.module}>
                  <button
                    className="text-blue-400 hover:underline"
                    onClick={() => navigate(m.to)}
                  >
                    {m.module}：{m.label}
                  </button>
                </div>
              ))}
            </div>
          </Panel>

          <Panel title="③ 主从臂分别操控">
            <ArmControlPanel
              status={status}
              telemetry={telemetry as TelemetryM2 | null}
              modes={modes}
              profile={activeProfile}
            />
          </Panel>

          {running && isSimLike && (
            <Panel title="④ 模拟故障（测试守卫和看门狗）">
              <div className="grid grid-cols-2 gap-2 text-xs">
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => api.sim("read_error", 0.5)}
                >
                  读数失败 0.5 s
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => api.sim("latency", 2, { latency_ms: 300 })}
                >
                  总线卡顿 2 s
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() =>
                    api.sim("leader_jump", 0, {
                      motor: "shoulder_pan",
                      delta: 60,
                    })
                  }
                  disabled={!simLeader || !hasLeader}
                >
                  主臂跳变 60°
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => api.sim("clear", 0)}
                >
                  清除故障
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  className="col-span-2"
                  disabled={!hasLeader || !simLeader}
                  onClick={() =>
                    api.sim("leader_script", 0, {
                      enabled: !(telemetry?.hw?.leader_script as boolean),
                    })
                  }
                >
                  模拟主臂：
                  {telemetry?.hw?.leader_script
                    ? "自动摆动中（点击停住）"
                    : "停住（点击自动摆动）"}
                </Button>
              </div>
              <p className="mt-2 text-xs text-gray-500">
                关掉这个页面或切到别的标签页可以测"浏览器心跳"：0.5 s
                内应自动暂停。
              </p>
            </Panel>
          )}
        </div>

        {/* 中：三维 + 曲线（MuJoCo 档案多一块仿真画面） */}
        <div className="flex flex-col gap-3 min-h-[60vh]">
          {isMujocoSession(status) && (
            <SimScenePanel status={status} telemetry={telemetry} />
          )}
          <div className="flex-1 bg-gray-900 border border-gray-800 rounded-lg overflow-hidden min-h-[40vh] relative">
            <DualArmViewer
              telemetry={telemetry as TelemetryM2 | null}
              running={running}
            />
          </div>
          <Panel
            title="跟随曲线（最近 6 秒）"
            right={
              <Select value={chartJoint} onValueChange={setChartJoint}>
                <SelectTrigger className="h-7 w-32 bg-gray-800 border-gray-700 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {MOTORS.map((m) => (
                    <SelectItem key={m} value={m}>
                      {MOTOR_LABELS[m]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            }
          >
            <div className="h-32">
              <TrackingChart history={history} joint={chartJoint} />
            </div>
            <div className="mt-1 text-xs text-gray-500 flex gap-4">
              <span className="text-sky-400">— 主臂</span>
              <span className="text-gray-400">- - 下发目标</span>
              <span className="text-white">— 从臂实测</span>
            </div>
          </Panel>
        </div>

        {/* 右：遥测、等价命令、事件 */}
        <div className="flex flex-col gap-3 min-w-0">
          <Panel title="遥测">
            <TelemetryTable t={running ? telemetry : null} />
            {running && telemetry && (
              <div className="mt-2 grid grid-cols-3 gap-2 text-xs text-gray-400 tabular-nums">
                <div>
                  循环 <span className="text-white">{telemetry.loop.hz}</span>/
                  {telemetry.loop.fps_target} Hz
                </div>
                <div>周期 P95 {telemetry.loop.period_p95_ms} ms</div>
                <div>读数 {telemetry.loop.read_ms} ms</div>
                <div>超时帧 {telemetry.loop.overruns}</div>
                <div
                  className={cn(telemetry.loop.read_fail ? "text-red-400" : "")}
                >
                  读失败 {telemetry.loop.read_fail}
                </div>
                <div
                  className={cn(
                    telemetry.watchdog.server_ok ? "" : "text-red-400",
                  )}
                >
                  服务器心跳 {telemetry.watchdog.server_hb_age_ms} ms
                </div>
              </div>
            )}
          </Panel>

          <Panel
            title="等价命令"
            right={
              cmd?.shell ? (
                <Button
                  size="sm"
                  variant="ghost"
                  className="h-6 text-xs text-gray-400"
                  onClick={() =>
                    navigator.clipboard?.writeText(cmd.shell ?? "")
                  }
                >
                  <Copy className="h-3 w-3" /> 复制
                </Button>
              ) : null
            }
          >
            <div className="text-xs text-gray-500 mb-1">
              模式：{modeLabel(cmd?.mode ?? cmdMode)}
            </div>
            {cmd?.shell ? (
              <pre
                className="text-xs bg-black rounded p-2 whitespace-pre-wrap break-all text-green-300"
                data-testid="equiv-cmd"
              >
                {cmd.argv?.join(" \\\n  ")}
              </pre>
            ) : (
              <div className="text-xs text-gray-500">（没有对应命令）</div>
            )}
            {cmd?.notes.map((n, i) => (
              <p key={i} className="text-xs text-gray-500 mt-1">
                {n}
              </p>
            ))}
          </Panel>

          <Panel title="事件" className="flex-1 min-h-[160px] flex flex-col">
            <div
              className="flex-1 overflow-auto text-xs font-mono space-y-0.5 max-h-72"
              data-testid="event-log"
            >
              {[...events].reverse().map((e) => (
                <div
                  key={e.seq}
                  className={cn(
                    e.level === "error"
                      ? "text-red-400"
                      : e.level === "warn"
                        ? "text-yellow-300"
                        : "text-gray-300",
                  )}
                >
                  <span className="text-gray-600">
                    {new Date(e.t * 1000).toLocaleTimeString()}
                  </span>{" "}
                  {e.msg}
                </div>
              ))}
              {events.length === 0 && <div className="text-gray-600">暂无</div>}
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
};

export default ConsolePage;
