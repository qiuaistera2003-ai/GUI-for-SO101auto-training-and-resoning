# SO101 一键操作平台 · M3 推理中心（无臂版）

> 2026-12-12 · 分支 `m3-inference`（基于 `m1-skeleton` 的 `efab049`；LeRobot v0.7.0）
> 对应方案：`SO101一键操作平台方案-2026-12-12.md` 第 4.4、4.5、6 节 M3。
> 部署形态：机械臂接 Windows（4060 8 GB），后端跑在 Windows；Mac 经 Tailscale 用浏览器操作；π0.5 在 AutoDL。

---

## 0. 结论

- 推理中心在**不接臂**的情况下已经跑通，页面在 `/inference-center`（首页右上角「推理中心」按钮）。
  点按钮就能切换「在哪跑」和「怎么跑」，运行中实时画延迟、队列、RTC 可行域、接缝。
- 四种位置都通了（用仿真臂 + 演示策略）：
  - **本机**（模型加载进控制进程）：同步、RTC、异步不引导三种都能跑；
  - **本机服务**（另起 `lerobot-policy-server` 进程，走远程推理协议）：普通分块和 RTC 引导两种模式；
  - **云端 AutoDL**：在容器里起了一个 sshd 当"假 AutoDL"，测试 SSH → 上传模型 → 远程启动服务 → 建隧道 → 测延迟 → 推理，整条链路通了；
  - **局域网**：填地址直连，和本机服务是同一条代码路径。
- **RTC 的效果看得见**：同一个演示策略、约 150 ms 推理延迟下，
  开 RTC 时每次换块的接缝跳变 0.02–0.3°，关掉引导时最大到 48°（页面上的「接缝记录」和「最近一次接缝」图直接能对比）。
- M1 的安全机制原样沿用：推理就是 M1 状态机里的一个模式（「策略推理」），动作先过安全守卫再下发；
  浏览器心跳断了自动暂停，Esc / 急停按钮照常有效；推理加载失败或推理服务断了 → 自动暂停并保持。
- 测试：新增 17 项（`tests/test_inference_m3.py`）全过；全量 **474 passed**（M1 时是 457）；前端 60 项全过。
- 还没做的：真机、真模型（ACT / SmolVLA / π0.5）、真 AutoDL。见第 7 节真机待测清单。

## 1. 怎么跑

和 M1 完全一样，不需要装任何新东西（Windows 上照 `PLATFORM_M1.md` 第 1 节：设 `PYTHONPATH`，`python -m lelab.scripts.lelab --host <Tailscale IP> --no-open`）。
Mac 浏览器打开 `http://<Windows 的 Tailscale IP>:8000/inference-center`。

最快的体验路径（模拟臂，不用模型、不用 GPU）：

1. 运行区选 `sim-default` → **连接机械臂**；
2. ① 模型 → **用演示模型**（几 KB 的演示策略，沿固定路线搬方块，支持 RTC）；
3. ② 在哪跑 → **本机**；③ 怎么跑 → **RTC 实时分块**；
4. **开始推理**。几秒后右上方的曲线开始动；
5. 想看对照：**停止推理** → ③ 选 **异步不引导** → 再开始，看「接缝记录」里跳变变大。

## 2. 页面

| 区域 | 内容 |
|---|---|
| ① 模型 | 自动扫描本机检查点（`~/.cache/huggingface/lerobot/outputs`、`./outputs`、平台目录，环境变量 `LELAB_CHECKPOINT_ROOTS` 可加目录）；也可以填路径或 HF 仓库名。选中后显示类型、块长 H、需要的相机、是否支持 RTC、建议放本机还是云端；openpi（JAX）格式会直接说"不能加载"而不是开始后报错 |
| ② 在哪跑 | 本机 / 本机服务 / 云端 AutoDL / 局域网，四个按钮；下面是对应的设置和服务器、隧道的启停按钮、日志、**测延迟** |
| ③ 怎么跑 | 同步 / RTC 实时分块 / 异步不引导；RTC 预设「平滑优先 / 反应优先 / 关闭 RTC（对照）」；高级参数折叠 |
| ④ 相机 | 推理用的相机（名字要和训练时一致）；模型要的相机没配会标黄 |
| 运行 | 连接机械臂、**开始推理 / 暂停 / 继续 / 停止推理 / 重新开始一段**、运行中改任务（不重新加载模型） |
| 指标卡 | 推理耗时（P50/P95）、延迟步数 d、每隔 s 步要新块、队列剩余、断粮次数、接缝跳变 P95 |
| RTC 可行域 | 学案第 5 课的 `d ≤ s ≤ H − d`：横轴 s，绿色是可行区，竖线是测到的 d 和平台实际的 s；落到区外变黄 / 红并说明原因。下面一条是一个块的示意（前 d 步冻结、d…s 执行、s 之后被替换） |
| 动作轨迹 | 选一个关节：过去 2 秒从臂实测 + 队列里还没执行的动作 |
| 最近一次接缝 | 新块到达那一刻，旧块剩余部分和新块叠在一起画 |
| 右栏 | 推理耗时曲线（带 H/2 上限线）、队列剩余曲线（带"到这就要新块"线）、最近 20 块的接缝表、等价命令（机器人端 `lerobot-rollout` / 服务器 `server.yaml` / SSH 隧道命令）、事件 |

所有设置按档案各存一份：`~/.cache/huggingface/lerobot/lelab_platform/inference/<档案名>.json`，改完自动保存，**下次「开始推理」时生效**。

## 3. 在哪跑

### 本机
模型加载进控制进程（LeRobot 的 `sync` / `rtc` 引擎），设备 auto（有 CUDA 用 CUDA）。ACT、SmolVLA 这类在 4060 8 GB 上首选这里。
每次「开始推理」都重新加载模型；加载期间从臂保持不动。

### 本机服务
平台在本机起一个 `lerobot-policy-server` 子进程（`python -m lelab.inference.serve`，只多做一件事：先登记演示策略），
再按远程推理连 `127.0.0.1`。好处：服务崩了不拖垮控制进程；也用它在接云端之前先把远程链路验证一遍。
不用手动启动：点「开始推理」时会自动启动并等它就绪。

### 云端 AutoDL（SSH 隧道）
AutoDL 只开放 SSH，所以平台用 `ssh -N -L 127.0.0.1:17447:127.0.0.1:7447` 把云端服务映射到本机，然后当作本机端口连。
页面上的步骤：

1. 把 AutoDL 控制台给的登录命令（`ssh -p 12345 root@connect.xxx.com`）粘进去 → **填入**；
2. 填「云端激活环境的命令」（例如 `source /root/miniconda3/bin/activate lerobot`）和「云端检查点路径」；
3. **① 测试 SSH**：显示云端主机名、GPU、云端 LeRobot 版本；
4. 想先验证链路：**传演示模型**（几 KB，会自动填好云端检查点路径）；
5. **② 启动服务** → **查看服务** 看到"就绪"；
6. **③ 连接隧道** → **测延迟**（显示往返时间和服务器声明的块长、模式）；
7. **开始推理**。

**只支持密钥登录**（平台不保存密码）。第一次在 Windows 上配一次（会问一次 AutoDL 的密码）：
```powershell
# 没有密钥才需要这一行；一路回车
ssh-keygen -t ed25519
# 把公钥追加到 AutoDL（把端口和主机换成你的）
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh -p 12345 root@connect.xxx.com "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"
```
云端需要 LeRobot v0.7.0 和它的 `remote` 扩展（Zenoh、msgpack）。**云端环境装不装、装在哪个 conda 环境由你决定**，平台只在你填的激活命令之后运行，不会自己装东西。
服务进程用 `nohup` 跑在云端，日志在「云端工作目录」/server.log，关掉平台不会自动停它（点「停止服务」才停）。

### 局域网 / Tailscale
填对方 `lerobot-policy-server` 的地址（`tcp/100.x.y.z:7447`）。对方的 `server.yaml` 里 `transport.listen` 要是 `tcp/0.0.0.0:7447`。
对方机器上的服务要自己启动（「等价命令 → 服务器 yaml」可以直接复制）。

## 4. 学案里的量和 LeRobot 参数怎么对应

| 学案 | 含义 | 平台里怎么来的 |
|---|---|---|
| H | 动作块长度 | 模型的 `chunk_size`（远程时用服务器声明的 `prediction_steps`） |
| d | 推理延迟折算成步数 | `ceil(最近一次推理往返时间 × fps)`，每块更新 |
| s | 每隔多少步发起一次新推理 | 本机 RTC：`H − queue_threshold`；远程：`H − max(refill_seconds × fps, 往返步数 + 1)`；同步：`n_action_steps` |
| 可行域 | `d ≤ s ≤ H − d` | 页面上的可行域图 |

| 页面选项 | LeRobot 参数 |
|---|---|
| 本机 · 同步 | `--inference.type=sync` |
| 本机 · RTC | `--inference.type=rtc --inference.rtc.enabled=true --inference.rtc.execution_horizon=… --inference.rtc.max_guidance_weight=… --inference.rtc.prefix_attention_schedule=… --inference.queue_threshold=…` |
| 本机 · 异步不引导 | 同上但 `--inference.rtc.enabled=false` |
| 远程 · RTC | 客户端 `--inference.type=remote --inference.mode=rtc_guided`；服务器 `execution.modes: [rtc_guided]` + RTC 参数 |
| 远程 · 异步不引导 | 客户端 `--inference.mode=chunk --inference.chunk_merge=aligned`（可选 `blend_steps`） |

RTC 预设：「平滑优先」引导前缀 20 步、权重 10；「反应优先」前缀 8 步、权重 5、更早要新块；「关闭 RTC（对照）」不引导。
（方案里写的"关闭 RTC 用同步做对照"，在「怎么跑」里单独点「同步」即可；预设里的"关闭"是异步不引导，更能看出 RTC 本身的作用。）

## 5. 已验证（仿真臂 + 演示策略，演示策略的推理耗时模拟成 150 ± 40 ms）

| 场景 | 结果 |
|---|---|
| 本机 RTC | d = 6–7，s = 20，在可行域 [7, 43] 内；0 次断粮；接缝跳变 0.02–0.19°；加载约 4–5 s（CPU） |
| 本机 异步不引导 | 接缝跳变最大 48°，P95 3.4°（对照） |
| 本机 同步 | 能跑，推理时原地等，动作一顿一顿（符合预期） |
| 本机服务 RTC 引导 | 往返 2.5 ms；推理 160–215 ms；d = 6，s = 35；0 次断粮；接缝 0.02–0.94° |
| 本机服务 普通分块 | 能跑；接缝最大约 28°（对照） |
| 假 AutoDL（容器内 sshd） | 测试 SSH 0.25 s；上传演示模型 8.8 KB；远程启动 → 就绪；隧道就绪；测延迟 2.7 ms；推理 8 块 0 断粮 |
| 状态机 | 暂停后不出动作、会话保留；继续后清空旧块重新推理；Esc 急停 → 退出推理；推理加载失败 → 自动暂停并在事件里给出原因 |
| 浏览器实测 | Chrome 跑完整流程（连接 → 本机 RTC → 对照 → 本机服务 → 测延迟 → 暂停 → Esc 急停 → 解除），控制台无报错 |

截图在共享文件夹 `m3-inference/`。

## 6. 实现

新文件（都在 `lelab/inference/`，前端在 `frontend/src/{pages/InferenceCenter.tsx, components/inference/, lib/inferenceCenterApi.ts}`）：

| 文件 | 作用 |
|---|---|
| `mode.py` | 在 M1 模式表里登记「策略推理」（`policy`）和它的等价命令 |
| `session.py` | 推理会话：后台加载、调用 LeRobot 的 `build_rollout_context` 和推理引擎、按 `lerobot-rollout` 的节奏每帧出一个动作、记录每次换块的接缝、整理遥测 |
| `proxy_robot.py` | 一个"代理机器人"：LeRobot 引擎从它读观测、往它写动作，真正读写机械臂的仍是 M1 的控制进程（所以守卫、看门狗都在） |
| `cameras.py` | 相机（真相机走 LeRobot 的 OpenCVCamera；模拟臂档案画一个简笔机械臂当画面） |
| `settings.py` | 推理设置、预设、按档案保存 |
| `commands.py` | 等价命令：`lerobot-rollout` 参数、`server.yaml`、隧道命令 |
| `servers.py` | 本机服务进程、SSH（测试 / 上传 / 远程启动停止 / 查看日志）、隧道、测延迟 |
| `checkpoints.py` | 扫描和识别检查点 |
| `api.py` | `/inference/*` 接口 |
| `demo/` | 演示策略 `lelab_demo`：解析式的流匹配（两种绕法的混合），支持 LeRobot 的 RTC 引导；推理耗时用 sleep 模拟 |

改动的 M1 文件只有三个，都是加几行：
- `lelab/control/process.py`：加 `mode_cmd`（运行中发给当前模式的命令，**和 M2 分支的实现逐行一致**）；暂停 / 急停时调用模式的 `background()`，让加载进度和失败原因照常出现在遥测里；
- `lelab/control/__init__.py`：末尾一行登记 `policy` 模式；
- `lelab/server.py`：挂上 `/inference/*` 路由，关闭时停掉本机服务和隧道。
前端只改了 `App.tsx`（加路由）和首页顶栏（加按钮），没碰 `Console.tsx`。

**和 M2 合并时**：`process.py` 的 `mode_cmd` 两边一样，取 M2 的即可（M2 还给 `ControlMode` 加了默认的 `command()`）；
`__init__.py` 末尾两边各加一行，都保留；`frontend/dist` 两边都重新打包过，合并后在 `frontend/` 里 `npm run build` 一次。

## 7. 已知限制

- 控制频率 = 档案 fps，`interpolation_multiplier` 固定为 1（方案里的"补帧"没做）。
- 同步模式下推理在控制线程里做，推理期间控制循环也在等（和 `lerobot-rollout` 的同步一样）。急停仍然有效（急停走另一条路），但控制循环的"超时帧"计数会涨。
- 每次「开始推理」都重新加载模型；暂停 / 继续不重新加载。
- 「测延迟」量的是网络往返（发现握手），不含模型推理时间；完整的 d 要开始推理后才有。
- 局域网那台机器上的服务要自己启动（SSH 远程启动只针对 Linux / AutoDL）。
- openpi（JAX）格式的 π0.5 检查点不能直接用：LeRobot 服务器只认 LeRobot 格式。平台会在选模型时直接提示。
- 演示策略不是训练出来的，只用来验证链路和 RTC，不代表真模型的效果。

## 8. 真机待测清单

### C. 不接臂（Windows，先做这些）

| # | 做什么 | 通过标准 |
|---|---|---|
| C1 | 按第 1 节启动，Mac 打开 `/inference-center`，`sim-default` 连接 → 用演示模型 → 本机 → RTC → 开始推理 | 30 s 内无报错；断粮 0；接缝跳变 P95 < 2°；可行域图显示"在可行域内" |
| C2 | 同上，③ 依次换「同步」「异步不引导」 | 同步一顿一顿；异步不引导的接缝记录里出现明显更大的跳变 |
| C3 | 本机 · 设备 auto，记下事件里「推理已就绪 … cuda」 | 显示的设备是 cuda（说明 4060 被用上了） |
| C4 | ② 本机服务 → 开始推理（会自动启动服务） | 「本机服务：就绪」；测延迟显示往返 < 10 ms；推理正常。若报 `msgpack is required`：环境里没有 LeRobot 的 remote 扩展，**先只用「本机」**，要不要补装由你决定 |
| C5 | 推理中在 Mac 上关掉页面 | 1 s 内暂停（保持）；重新打开页面点「继续推理」能接着跑 |
| C6 | 推理中按 Esc | 急停；解除后回到保持；再开始推理正常 |

### D. 接真臂 + 真模型

| # | 做什么 | 通过标准 |
|---|---|---|
| D1 | `real-so101` 档案连接；④ 相机把名字改成训练时用的（例如 `front`、`wrist`），编号填对 | 选模型后「需要相机」和「已配置」对得上，不标黄 |
| D2 | 选一个 ACT 检查点（SO101 上训的）→ 本机 → 同步 → 开始推理，**手放在急停上** | 加载完成后从臂开始动，方向正确；守卫没有频繁报"限速" |
| D3 | 同一个 ACT → 异步不引导（ACT 不支持 RTC 引导） | 能跑；记下断粮次数和接缝跳变 |
| D4 | SmolVLA（若有）→ 本机 → RTC，三个预设各跑一次 | 记下三档的推理耗时、d、接缝跳变 P95，对比"平滑优先"和"关闭 RTC" |
| D5 | 运行中改任务（SmolVLA） | 不重新加载就换任务，动作随之变化 |
| D6 | 推理中拔掉相机 USB | 从臂不乱动（应自动暂停并保持，或停在原地）；记下事件里的提示（这一项在无臂时没法验证） |

### E. 云端 AutoDL

| # | 做什么 | 通过标准 |
|---|---|---|
| E1 | 按第 3 节配好 SSH 密钥 → ① 测试 SSH | 显示主机名、GPU 型号、LeRobot 0.7.0 |
| E2 | 传演示模型 → 启动服务 → 连接隧道 → 测延迟 → 用仿真臂档案开始推理 | 整条链路通；记下往返时间（UR5 上测过约 197 ms，这里应该同量级或更好） |
| E3 | 用 M0 的 `check_pi05_ckpt.py` 看云端 π0.5 检查点格式 | LeRobot 格式 → 继续 E4；openpi 格式 → 记下来，需要另做适配器（接口已留） |
| E4 | 云端检查点路径填 LeRobot 版 π0.5 → 启动服务 → 仿真臂推理 | 服务就绪；可行域图里 d 落在可行域内；若 d > H/2，换 `refill_seconds` 或考虑更近的服务器 |
| E5 | 真臂 + 云端 π0.5，手放急停 | 记录推理耗时、断粮、接缝跳变；断网（关 Wi-Fi 几秒）时应自动暂停 |
