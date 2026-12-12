// M2：主从臂分别操控面板。
//
// 上面一排模式按钮（只动从臂 / 只动主臂 / 反向镜像 / 冻结 / 回安全位），下面按当前模式显示控件：
//   - 点动类：速度、每个关节一行（滑块 + −5 −1 +1 +5）、末端点动（前后左右上下）、对齐、停；
//   - 回安全位：进度、速度、停；
//   - 位姿：存当前位姿（只存实测）、选一个回去、删除。
// 所有动作都经过后端的平滑轨迹（限速 + 限加速度）和安全守卫，界面只发"目标"。
import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  Hand,
  Home,
  Lock,
  LogOut,
  Move3d,
  Save,
  Snowflake,
  Square,
  Trash2,
  Unlock,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import {
  MOTORS,
  MOTOR_LABELS,
  platformApi,
  type ModeInfo,
  type PlatformStatus,
  type Profile,
} from "@/lib/platformApi";
import {
  CART_DIRS,
  m2Api,
  m2Of,
  type SavedPose,
  type TelemetryM2,
} from "@/lib/m2Api";
import { cn } from "@/lib/utils";

const MODE_ICON: Record<string, React.ReactNode> = {
  follower_jog: <Move3d className="h-4 w-4" />,
  leader_jog: <Hand className="h-4 w-4" />,
  reverse_mirror: <Move3d className="h-4 w-4 -scale-x-100" />,
  freeze: <Snowflake className="h-4 w-4" />,
  go_home: <Home className="h-4 w-4" />,
};

const JOG_MODES = new Set(["follower_jog", "leader_jog", "reverse_mirror"]);
const SEND_INTERVAL_MS = 100; // 滑块拖动时最多 10 次/秒

const errMsg = (e: unknown) =>
  (e instanceof Error ? e.message : String(e)).replace(/^.*failed: /, "");

const ArmControlPanel: React.FC<{
  status: PlatformStatus | null;
  telemetry: TelemetryM2 | null;
  modes: ModeInfo[];
  profile: Profile | null;
}> = ({ status, telemetry, modes, profile }) => {
  const { baseUrl, fetchWithHeaders } = useApi();
  const { toast } = useToast();

  const running = status?.lifecycle === "running";
  const phase = status?.control?.phase;
  const mode = status?.control?.mode ?? "hold";
  const active = running && phase === "active";
  const hasLeader = !!profile?.leader;
  const m2 = m2Of(telemetry);
  const leaderTorque = telemetry?.torque?.leader ?? false;
  const m2Modes = modes.filter((m) => m.module === "M2");
  const modeInfo = modes.find((m) => m.name === mode);

  const [busy, setBusy] = useState<string | null>(null);
  const [step, setStep] = useState(0.01); // 末端点动步长（米）
  const [nudgeStep, setNudgeStep] = useState(5); // 关节 ± 按钮步长（度）
  const [keepOrient, setKeepOrient] = useState(true);
  const [speed, setSpeed] = useState(40); // %
  const [drag, setDrag] = useState<Record<string, number>>({}); // 正在拖的滑块
  const [poses, setPoses] = useState<Record<string, SavedPose>>({});
  const [poseSel, setPoseSel] = useState<string>("");
  const [poseName, setPoseName] = useState("安全位");
  const lastSend = useRef(0);
  const pendingGoal = useRef<Record<string, number> | null>(null);
  const flushTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const fail = useCallback(
    (title: string, e: unknown) =>
      toast({ title, description: errMsg(e), variant: "destructive" }),
    [toast],
  );

  const run = useCallback(
    async (label: string, fn: () => Promise<unknown>) => {
      setBusy(label);
      try {
        await fn();
      } catch (e) {
        fail(`${label}失败`, e);
      } finally {
        setBusy(null);
      }
    },
    [fail],
  );

  // ---------------------------------------------------------------- 位姿列表
  const reloadPoses = useCallback(() => {
    if (!profile?.name) return;
    m2Api
      .poses(baseUrl, fetchWithHeaders, profile.name)
      .then((r) => {
        setPoses(r.poses);
        setPoseSel((cur) =>
          cur && r.poses[cur] ? cur : (Object.keys(r.poses)[0] ?? ""),
        );
      })
      .catch(() => {});
  }, [baseUrl, fetchWithHeaders, profile?.name]);
  useEffect(reloadPoses, [reloadPoses]);

  // 进入点动模式时，速度滑块跟着后端
  useEffect(() => {
    if (m2?.speed) setSpeed(Math.round(m2.speed * 100));
    // 只在切模式时同步，拖动速度滑块时不被遥测覆盖
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [m2?.mode]);

  // ---------------------------------------------------------------- 发命令
  const cmd = useCallback(
    (name: string, args: Record<string, unknown> = {}) =>
      m2Api.cmd(baseUrl, fetchWithHeaders, mode, name, args),
    [baseUrl, fetchWithHeaders, mode],
  );

  const flushGoal = useCallback(() => {
    const g = pendingGoal.current;
    pendingGoal.current = null;
    if (flushTimer.current) {
      clearTimeout(flushTimer.current);
      flushTimer.current = null;
    }
    if (!g) return;
    lastSend.current = performance.now();
    cmd("goal", { joints: g }).catch((e) => fail("设置目标失败", e));
  }, [cmd, fail]);

  const sendGoalThrottled = useCallback(
    (joints: Record<string, number>) => {
      pendingGoal.current = { ...(pendingGoal.current ?? {}), ...joints };
      const wait = SEND_INTERVAL_MS - (performance.now() - lastSend.current);
      if (wait <= 0) flushGoal();
      else if (!flushTimer.current)
        flushTimer.current = setTimeout(flushGoal, wait);
    },
    [flushGoal],
  );

  const setMode = (name: string, args: Record<string, unknown> = {}) =>
    run(modes.find((m) => m.name === name)?.label ?? name, () =>
      platformApi.setMode(baseUrl, fetchWithHeaders, name, args),
    );

  // ---------------------------------------------------------------- 当前模式的数据
  const isJog = JOG_MODES.has(mode) && active;
  const arm = m2?.arm ?? (mode === "leader_jog" ? "leader" : "follower");
  const measured = arm === "leader" ? telemetry?.leader : telemetry?.follower;
  const goal = m2?.goal;
  const limits = profile?.safety.joint_limits;

  const canEnter = (m: ModeInfo) =>
    running && phase !== "estop" && !busy && !(m.needs_leader && !hasLeader);

  const poseNames = useMemo(() => Object.keys(poses), [poses]);

  // 正处在某个 M2 模式（运行中或暂停中）：再点一次那个按钮、或点"退出"按钮，回到"保持"
  const inM2Mode = running && phase !== "estop" && modeInfo?.module === "M2";
  const exitToHold = () =>
    run("退出，回到保持", () =>
      platformApi.setMode(baseUrl, fetchWithHeaders, "hold", {}),
    );

  return (
    <div className="space-y-3" data-testid="arm-control-panel">
      {/* 模式按钮 */}
      <div className="grid grid-cols-3 gap-2">
        {m2Modes.map((m) => {
          const current = mode === m.name && phase === "active";
          const selected = inM2Mode && mode === m.name;
          const isHome = m.name === "go_home";
          return (
            <Button
              key={m.name}
              title={
                selected
                  ? `正在「${m.label}」：再点一次退出，回到保持`
                  : m.description
              }
              disabled={
                selected ? !!busy : !canEnter(m) || (isHome && !poseSel)
              }
              onClick={() =>
                selected
                  ? exitToHold()
                  : isHome
                    ? run("回安全位", () =>
                        m2Api.goHome(
                          baseUrl,
                          fetchWithHeaders,
                          poseSel,
                          speed / 100,
                        ),
                      )
                    : setMode(m.name, { speed: speed / 100 })
              }
              className={cn(
                "h-12 text-sm flex-col gap-0.5 px-1",
                current
                  ? "bg-green-600 hover:bg-green-700 ring-2 ring-green-300"
                  : selected
                    ? "bg-yellow-700 hover:bg-yellow-800 ring-2 ring-yellow-300"
                    : "bg-gray-700 hover:bg-gray-600",
              )}
              data-testid={`btn-mode-${m.name}`}
            >
              {MODE_ICON[m.name]}
              <span>{m.label}</span>
              {selected && (
                <span className="text-[10px] leading-none opacity-80">
                  再点退出
                </span>
              )}
            </Button>
          );
        })}
        {hasLeader && (
          <Button
            variant="secondary"
            className="h-12 text-xs flex-col gap-0.5 px-1"
            disabled={!running || !!busy || phase === "estop"}
            title="主臂力矩：上力矩时主臂锁在原位；卸力后可以用手拉"
            onClick={() =>
              run(leaderTorque ? "主臂卸力" : "主臂上力矩", () =>
                m2Api.leaderTorque(baseUrl, fetchWithHeaders, !leaderTorque),
              )
            }
            data-testid="btn-leader-torque"
          >
            {leaderTorque ? (
              <Lock className="h-4 w-4" />
            ) : (
              <Unlock className="h-4 w-4" />
            )}
            <span>主臂{leaderTorque ? "已上力矩" : "已卸力"}</span>
          </Button>
        )}
      </div>

      {inM2Mode && (
        <Button
          variant="outline"
          className="w-full h-10 border-yellow-500 text-yellow-200 bg-transparent hover:bg-yellow-900/40"
          disabled={!!busy}
          onClick={exitToHold}
          title="停在当前位置，回到「保持」模式（与 ② 的「保持」按钮相同）"
          data-testid="btn-m2-exit"
        >
          <LogOut className="h-4 w-4 mr-2" />
          退出「{modeInfo?.label ?? mode}」，回到保持
        </Button>
      )}
      {running &&
        hasLeader &&
        leaderTorque &&
        mode === "hold" &&
        phase !== "estop" && (
          <p className="text-xs text-gray-400">
            主臂现在上着力矩（锁在原位）。要用手拉主臂，点上面的「主臂已上力矩」卸力。
          </p>
        )}

      {!hasLeader && (
        <p className="text-xs text-gray-500">
          这个档案没有主臂：只动主臂、反向镜像不可用。
        </p>
      )}
      {running &&
        phase === "paused" &&
        JOG_MODES.has(status?.control?.resume_to ?? "") && (
          <p className="text-xs text-yellow-300">
            暂停中：点"继续"后才能点动（继续时目标会清成当前位置，不会自己走）。
          </p>
        )}

      {/* 速度 */}
      {running && (
        <div className="flex items-center gap-2 text-xs text-gray-300">
          <span className="w-10 shrink-0">速度</span>
          <input
            type="range"
            min={5}
            max={100}
            step={5}
            value={speed}
            onChange={(e) => setSpeed(Number(e.target.value))}
            onPointerUp={() => {
              if ((isJog || (mode === "go_home" && active)) && m2)
                cmd("speed", { speed: speed / 100 }).catch((e) =>
                  fail("调速失败", e),
                );
            }}
            onKeyUp={() => {
              if ((isJog || (mode === "go_home" && active)) && m2)
                cmd("speed", { speed: speed / 100 }).catch((e) =>
                  fail("调速失败", e),
                );
            }}
            className="flex-1 accent-sky-500"
            data-testid="speed-slider"
          />
          <span className="w-10 text-right tabular-nums">{speed}%</span>
        </div>
      )}

      {/* 点动：关节 */}
      {isJog && (
        <div className="space-y-1.5" data-testid="jog-joints">
          <div className="flex items-center justify-between text-xs text-gray-400">
            <span>{arm === "leader" ? "主臂" : "从臂"}关节（目标 / 实测）</span>
            <span className="flex items-center gap-1">
              {m2?.moving && (
                <span className="text-sky-300 mr-1">
                  移动中 剩 {m2.remaining_deg.toFixed(0)}°
                </span>
              )}
              ± 步长
              {[1, 5].map((v) => (
                <button
                  key={v}
                  onClick={() => setNudgeStep(v)}
                  className={cn(
                    "px-1.5 rounded border",
                    nudgeStep === v
                      ? "border-sky-400 text-sky-300"
                      : "border-gray-700 text-gray-500",
                  )}
                >
                  {v}°
                </button>
              ))}
            </span>
          </div>
          {MOTORS.map((m) => {
            const [lo, hi] = limits?.[m] ?? [-180, 180];
            const g = drag[m] ?? goal?.[m] ?? measured?.[m] ?? 0;
            const hit = m2?.limit_hits?.includes(m);
            const nudge = (sign: number) =>
              cmd("nudge", { joint: m, delta: sign * nudgeStep }).catch((e) =>
                fail("点动失败", e),
              );
            return (
              <div key={m} className="flex items-center gap-1 text-xs">
                <span className="w-[3.25rem] shrink-0 whitespace-nowrap text-gray-300">
                  {MOTOR_LABELS[m]}
                </span>
                <button
                  className="w-6 h-6 shrink-0 rounded bg-gray-800 hover:bg-gray-700 text-gray-200"
                  onClick={() => nudge(-1)}
                  title={`-${nudgeStep}`}
                  data-testid={`nudge-${m}-minus`}
                >
                  −
                </button>
                <input
                  type="range"
                  min={lo}
                  max={hi}
                  step={0.5}
                  value={g}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setDrag((d) => ({ ...d, [m]: v }));
                    sendGoalThrottled({ [m]: v });
                  }}
                  onPointerUp={() => {
                    flushGoal();
                    setTimeout(
                      () =>
                        setDrag((d) => {
                          const n = { ...d };
                          delete n[m];
                          return n;
                        }),
                      300,
                    );
                  }}
                  className={cn(
                    "flex-1 min-w-0 h-1.5",
                    arm === "leader" ? "accent-sky-400" : "accent-purple-400",
                  )}
                  data-testid={`slider-${m}`}
                />
                <button
                  className="w-6 h-6 shrink-0 rounded bg-gray-800 hover:bg-gray-700 text-gray-200"
                  onClick={() => nudge(1)}
                  title={`+${nudgeStep}`}
                  data-testid={`nudge-${m}-plus`}
                >
                  +
                </button>
                <span
                  className={cn(
                    "w-[4.5rem] shrink-0 text-right tabular-nums",
                    hit ? "text-red-400" : "text-gray-400",
                  )}
                  title="目标 / 实测"
                >
                  {g.toFixed(0)}
                  <span className="text-gray-600"> / </span>
                  <span className="text-white">
                    {measured?.[m]?.toFixed(0) ?? "—"}
                  </span>
                </span>
              </div>
            );
          })}
        </div>
      )}

      {/* 点动：末端 */}
      {isJog && (
        <div className="space-y-1.5" data-testid="jog-cartesian">
          <div className="flex items-center justify-between text-xs text-gray-400">
            <span>末端点动（站在臂后面看：前 = 臂伸出的方向）</span>
            <label className="flex items-center gap-1">
              <input
                type="checkbox"
                checked={keepOrient}
                onChange={(e) => setKeepOrient(e.target.checked)}
                className="accent-sky-500"
              />
              保持夹爪朝向
            </label>
          </div>
          <div className="flex items-center gap-2">
            <div className="grid grid-cols-3 gap-1 flex-1">
              {CART_DIRS.map((d) => (
                <Button
                  key={d.key}
                  size="sm"
                  variant="secondary"
                  className="h-9"
                  onClick={() =>
                    cmd("cartesian", {
                      dx: d.d[0] * step,
                      dy: d.d[1] * step,
                      dz: d.d[2] * step,
                      keep_orientation: keepOrient,
                    }).catch((e) => fail("末端点动失败", e))
                  }
                  data-testid={`cart-${d.key}`}
                >
                  {d.label}
                </Button>
              ))}
            </div>
            <div className="flex flex-col gap-1">
              {[0.005, 0.01, 0.02].map((s) => (
                <button
                  key={s}
                  onClick={() => setStep(s)}
                  className={cn(
                    "text-xs px-2 py-0.5 rounded border",
                    step === s
                      ? "border-sky-400 text-sky-300"
                      : "border-gray-700 text-gray-500",
                  )}
                >
                  {s * 1000} mm
                </button>
              ))}
            </div>
          </div>
          {m2?.ik && !m2.ik.ok && (
            <p className="text-xs text-red-400">{m2.ik.reason}</p>
          )}
        </div>
      )}

      {/* 对齐 / 停 */}
      {isJog && (
        <div className="grid grid-cols-2 gap-2">
          <Button
            size="sm"
            className="bg-indigo-700 hover:bg-indigo-600"
            disabled={!hasLeader}
            onClick={() => cmd("align").catch((e) => fail("对齐失败", e))}
            data-testid="btn-align"
          >
            {arm === "leader" ? "主臂对齐到从臂" : "从臂对齐到主臂"}
          </Button>
          <Button
            size="sm"
            variant="secondary"
            onClick={() => cmd("stop").catch((e) => fail("停止失败", e))}
            data-testid="btn-jog-stop"
          >
            <Square className="h-3 w-3" /> 平稳停下
          </Button>
        </div>
      )}

      {mode === "go_home" && active && m2 && (
        <div className="text-xs text-gray-300 space-y-1">
          <div>
            回到「{m2.pose_name}」：
            {m2.arrived ? (
              <span className="text-green-400">已到达，原地保持</span>
            ) : (
              <span className="text-sky-300">
                剩 {m2.remaining_deg.toFixed(0)}°
              </span>
            )}
          </div>
          <Button
            size="sm"
            variant="secondary"
            onClick={() => cmd("stop").catch((e) => fail("停止失败", e))}
          >
            <Square className="h-3 w-3" /> 平稳停下
          </Button>
        </div>
      )}
      {mode === "freeze" && active && (
        <p className="text-xs text-gray-400">
          两条臂都上力矩停在原地；页面关掉也不会暂停（因为本来就不动）。
        </p>
      )}
      {mode === "reverse_mirror" && active && (
        <p className="text-xs text-amber-300">
          反向镜像：主臂上力矩跟着从臂动，别用手顶主臂；主臂会发热，用完切回别的模式。
        </p>
      )}
      {modeInfo &&
        modeInfo.module === "M2" &&
        !active &&
        running &&
        phase !== "paused" && (
          <p className="text-xs text-gray-500">{modeInfo.description}</p>
        )}

      {/* 位姿 */}
      <div className="border-t border-gray-800 pt-2 space-y-1.5">
        <div className="text-xs text-gray-400">
          命名位姿（只存实测读数，回安全位用）
        </div>
        <div className="flex gap-1">
          <Select
            value={poseSel}
            onValueChange={setPoseSel}
            disabled={poseNames.length === 0}
          >
            <SelectTrigger
              className="h-8 bg-gray-800 border-gray-700 text-xs flex-1"
              data-testid="pose-select"
            >
              <SelectValue placeholder="还没有保存位姿" />
            </SelectTrigger>
            <SelectContent>
              {poseNames.map((n) => (
                <SelectItem key={n} value={n}>
                  {n}（{poses[n].arm === "leader" ? "主臂" : "从臂"} ·{" "}
                  {poses[n].saved_at.slice(5, 16)}）
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Button
            size="icon"
            variant="ghost"
            className="h-8 w-8 text-gray-400"
            disabled={!poseSel || !!busy}
            title="删除这个位姿"
            onClick={() =>
              window.confirm(`删除位姿「${poseSel}」？`) &&
              run("删除位姿", async () => {
                await m2Api.deletePose(
                  baseUrl,
                  fetchWithHeaders,
                  poseSel,
                  profile?.name,
                );
                reloadPoses();
              })
            }
          >
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
        <div className="flex gap-1">
          <Input
            value={poseName}
            onChange={(e) => setPoseName(e.target.value)}
            className="h-8 bg-gray-800 border-gray-700 text-xs"
            maxLength={32}
            data-testid="pose-name"
          />
          <Button
            size="sm"
            className="h-8 bg-gray-700 hover:bg-gray-600 shrink-0"
            disabled={!running || !!busy || !poseName.trim()}
            onClick={() =>
              run("保存位姿", async () => {
                await m2Api.savePose(
                  baseUrl,
                  fetchWithHeaders,
                  poseName,
                  "follower",
                );
                setPoseSel(poseName.trim());
                reloadPoses();
              })
            }
            data-testid="btn-save-pose"
          >
            <Save className="h-3 w-3" /> 存从臂当前位姿
          </Button>
        </div>
      </div>
    </div>
  );
};

export default ArmControlPanel;
