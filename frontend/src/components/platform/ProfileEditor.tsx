import React, { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import {
  platformApi,
  type Profile,
  type SimSceneInfo,
} from "@/lib/platformApi";

// macOS 的 /dev/tty* 有上百个，只列出像 USB 串口的
const looksLikeArmPort = (p: string) => /usb|ACM|COM\d/i.test(p);

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  profile: Profile | null;
  onSaved: (p: Profile) => void;
}

/** 编辑档案：端口、标定从下拉里选，安全参数几个常用项。完整字段在 JSON 文件里（见说明文档）。 */
const ProfileEditor: React.FC<Props> = ({
  open,
  onOpenChange,
  profile,
  onSaved,
}) => {
  const { baseUrl, fetchWithHeaders } = useApi();
  const { toast } = useToast();
  const [draft, setDraft] = useState<Profile | null>(profile);
  const [ports, setPorts] = useState<string[]>([]);
  const [followerCals, setFollowerCals] = useState<string[]>([]);
  const [leaderCals, setLeaderCals] = useState<string[]>([]);
  const [scenes, setScenes] = useState<SimSceneInfo[]>([]);
  const [mujocoMissing, setMujocoMissing] = useState(false);

  useEffect(() => {
    if (!open) return;
    setDraft(profile ? JSON.parse(JSON.stringify(profile)) : null);
    fetchWithHeaders(`${baseUrl}/available-ports`)
      .then((r) => r.json())
      .then((d) => setPorts((d.ports ?? []).filter(looksLikeArmPort)))
      .catch(() => setPorts([]));
    fetchWithHeaders(`${baseUrl}/get-configs`)
      .then((r) => r.json())
      .then((d) => {
        setFollowerCals(d.follower_configs ?? []);
        setLeaderCals(d.leader_configs ?? []);
      })
      .catch(() => {});
    platformApi
      .simInfo(baseUrl, fetchWithHeaders)
      .then((d) => {
        setScenes(d.scenes);
        setMujocoMissing(!d.mujoco);
      })
      .catch(() => {});
  }, [open, profile, baseUrl, fetchWithHeaders]);

  if (!draft) return null;
  const set = (fn: (p: Profile) => void) =>
    setDraft((prev) => {
      if (!prev) return prev;
      const next: Profile = JSON.parse(JSON.stringify(prev));
      fn(next);
      return next;
    });

  const save = async () => {
    try {
      const saved = await platformApi.saveProfile(
        baseUrl,
        fetchWithHeaders,
        draft,
      );
      toast({ title: `档案「${saved.name}」已保存` });
      onSaved(saved);
      onOpenChange(false);
    } catch (e) {
      toast({
        title: "保存失败",
        description: String(e),
        variant: "destructive",
      });
    }
  };

  const field = "bg-gray-800 border-gray-700 text-white h-8 text-sm";
  const isReal = draft.backend === "real";
  const isMujoco = draft.backend === "mujoco";

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="bg-gray-900 text-white border-gray-700 max-w-lg">
        <DialogHeader>
          <DialogTitle>编辑档案</DialogTitle>
          <DialogDescription className="text-gray-400">
            改名字等于另存一份。标定文件在 LeLab 的标定页生成（或
            lerobot-calibrate 之后复制过去）。
          </DialogDescription>
        </DialogHeader>

        <datalist id="arm-ports">
          {ports.map((p) => (
            <option key={p} value={p} />
          ))}
        </datalist>
        <datalist id="follower-cals">
          {followerCals.map((c) => (
            <option key={c} value={c} />
          ))}
        </datalist>
        <datalist id="leader-cals">
          {leaderCals.map((c) => (
            <option key={c} value={c} />
          ))}
        </datalist>

        <div className="grid grid-cols-[110px_1fr] items-center gap-2 text-sm">
          <Label>名字</Label>
          <Input
            className={field}
            value={draft.name}
            onChange={(e) => set((p) => (p.name = e.target.value))}
          />
          <Label>后端</Label>
          <select
            className={`${field} rounded-md px-2`}
            value={draft.backend}
            onChange={(e) =>
              set((p) => (p.backend = e.target.value as Profile["backend"]))
            }
          >
            <option value="sim">模拟臂</option>
            <option value="fakebus">假总线（真 LeRobot 类）</option>
            <option value="real">真机</option>
            <option value="mujoco">
              MuJoCo 仿真（需要 pip install mujoco）
            </option>
          </select>
          {isMujoco && (
            <>
              <Label>仿真场景</Label>
              <select
                className={`${field} rounded-md px-2`}
                value={draft.sim.scene ?? "cube_pick"}
                onChange={(e) => set((p) => (p.sim.scene = e.target.value))}
                data-testid="sim-scene-select"
              >
                {(scenes.length
                  ? scenes
                  : [{ name: "cube_pick", title: "抓方块放进目标区" }]
                ).map((sc) => (
                  <option key={sc.name} value={sc.name}>
                    {sc.title}
                  </option>
                ))}
              </select>
              <Label>方块随机放</Label>
              <Switch
                checked={draft.sim.randomize ?? true}
                onCheckedChange={(v) => set((p) => (p.sim.randomize = v))}
              />
              <Label>随机种子</Label>
              <Input
                className={field}
                type="number"
                placeholder="留空 = 每次不一样"
                value={draft.sim.seed ?? ""}
                onChange={(e) =>
                  set(
                    (p) =>
                      (p.sim.seed =
                        e.target.value === "" ? null : Number(e.target.value)),
                  )
                }
              />
              {mujocoMissing && (
                <p className="col-span-2 text-xs text-yellow-300">
                  后端还没装 mujoco：在跑平台的环境里执行 pip install mujoco（约
                  10 MB，不需要显卡），然后重启平台。
                </p>
              )}
            </>
          )}

          <Label>从臂端口</Label>
          <Input
            className={field}
            list="arm-ports"
            placeholder={
              isReal ? "/dev/tty.usbmodem…" : "（模拟臂 / 仿真不用填）"
            }
            value={draft.follower.port}
            onChange={(e) => set((p) => (p.follower.port = e.target.value))}
          />
          <Label>从臂标定</Label>
          <Input
            className={field}
            list="follower-cals"
            placeholder="white_follower_v07.json"
            value={draft.follower.calibration}
            onChange={(e) =>
              set((p) => (p.follower.calibration = e.target.value))
            }
          />

          <Label>有主臂</Label>
          <Switch
            checked={!!draft.leader}
            onCheckedChange={(v) =>
              set((p) => (p.leader = v ? { port: "", calibration: "" } : null))
            }
          />
          {draft.leader && (
            <>
              <Label>主臂端口</Label>
              <Input
                className={field}
                list="arm-ports"
                placeholder={
                  isMujoco
                    ? "留空 = 模拟主臂；填真主臂端口 = 用真主臂遥操作仿真"
                    : undefined
                }
                value={draft.leader.port}
                onChange={(e) =>
                  set((p) => p.leader && (p.leader.port = e.target.value))
                }
              />
              <Label>主臂标定</Label>
              <Input
                className={field}
                list="leader-cals"
                placeholder="black_leader_v07.json"
                value={draft.leader.calibration}
                onChange={(e) =>
                  set(
                    (p) => p.leader && (p.leader.calibration = e.target.value),
                  )
                }
              />
            </>
          )}

          <Label>控制频率</Label>
          <Input
            className={field}
            type="number"
            min={5}
            max={200}
            value={draft.fps}
            onChange={(e) => set((p) => (p.fps = Number(e.target.value)))}
          />
          <Label>心跳超时 ms</Label>
          <Input
            className={field}
            type="number"
            min={100}
            max={10000}
            value={draft.safety.operator_timeout_ms}
            onChange={(e) =>
              set(
                (p) => (p.safety.operator_timeout_ms = Number(e.target.value)),
              )
            }
          />
          <Label>急停动作</Label>
          <select
            className={`${field} rounded-md px-2`}
            value={draft.safety.estop_action}
            onChange={(e) =>
              set(
                (p) =>
                  (p.safety.estop_action = e.target
                    .value as Profile["safety"]["estop_action"]),
              )
            }
          >
            <option value="hold">原地保持（推荐）</option>
            <option value="torque_off">卸力（臂会掉，手要扶着）</option>
          </select>
          <Label>断开时卸力</Label>
          <Switch
            checked={draft.safety.disconnect_torque_off}
            onCheckedChange={(v) =>
              set((p) => (p.safety.disconnect_torque_off = v))
            }
          />
        </div>
        <p className="text-xs text-gray-500">
          关节限位、每帧限速等其余安全参数在档案 JSON
          里改：~/.cache/huggingface/lerobot/lelab_platform/profiles/
        </p>
        <DialogFooter>
          <Button variant="secondary" onClick={() => onOpenChange(false)}>
            取消
          </Button>
          <Button
            className="bg-blue-600 hover:bg-blue-500"
            onClick={save}
            data-testid="btn-save-profile"
          >
            保存
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
};

export default ProfileEditor;
