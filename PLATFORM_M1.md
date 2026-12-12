# SO101 一键操作平台 · M1 平台骨架（无臂版）

> 2026-12-12 · 分支 `m1-skeleton`（基于 LeLab `1dcaf42` + LeRobot v0.7.0）
> 对应方案：`SO101一键操作平台方案-2026-12-12.md` 第 6 节 M1。
> 部署形态：**机械臂接 Windows，后端跑在 Windows；Mac 经 Tailscale 用浏览器远程控制。**

---

## 0. 结论

- 骨架已经在**不接臂**的情况下跑通：模拟主从臂、控制台页面、急停、看门狗、安全守卫、配置档案、等价命令都能用。
- 方案里 M1 的三条验收，在模拟臂上都过了：
  - **浏览器关掉 → 机器人自动保持**：关页面 0.07–0.27 s 内暂停；页面卡死（JS 冻住但连接还在）0.58 s 内暂停；
  - **急停可用**：接口 33 ms 返回，状态锁存，必须手动解除，解除后只回到"保持"；控制进程没响应时直接杀掉它；
  - **原有功能不坏**：LeLab 原有 428 个测试全过；平台和原有的遥操作 / 录制 / 回放 / 推理互斥；急停按钮对原有功能同样有效。
- 真机部分（串口、标定、力矩、Windows 计时、Tailscale 远程）还没测，见第 6 节真机待测清单。

## 1. 怎么跑

### Windows（接臂的机器，后端）

前提：M0 的 Windows 环境装好（LeRobot v0.7.0 + LeLab 依赖，Python ≥ 3.12），并且装了 `sitecustomize.py`（`timeBeginPeriod(1)`）。

```powershell
# 1) 取代码（路径不要有中文和空格）
git clone https://github.com/qiuaistera2003-ai/GUI-for-SO101auto-training-and-resoning.git E:\so101\lelab-platform
cd E:\so101\lelab-platform

# 2) 用 M0 现成的环境直接跑，不往环境里装任何东西
<激活 M0 环境>
$env:PYTHONPATH = "E:\so101\lelab-platform"   # 只对当前窗口有效，关掉窗口就没了

# 3) 查 Windows 的 Tailscale 地址，然后只在这个地址上监听
tailscale ip -4            # 例如 100.101.102.103
python -m lelab.scripts.lelab --host 100.101.102.103 --no-open
```

这样不会 `pip install`，也不会改动环境里原有的 `lelab` 命令；平台代码只在设了 PYTHONPATH 的这个窗口里生效。

前端已经打包好放在仓库里（`frontend/dist`），Windows 上不用装 Node。
第一次运行时 Windows 防火墙会弹窗，允许"专用网络"；如果 Mac 连不上，看 Tailscale 网卡被归到了"公用"还是"专用"。

### Mac（浏览器）

浏览器打开 `http://100.101.102.103:8000/console`（换成 Windows 的 Tailscale 地址）。首页右上角也有"控制台"按钮。

### 只想在一台机器上试（模拟臂）

```bash
lelab            # 本机 http://localhost:8000/console
```

选档案 `sim-default` → 连接 → 镜像遥操作。

## 2. 控制台怎么用

| 区域 | 内容 |
|---|---|
| 顶栏 | 大状态灯（空闲 / 保持 / 镜像遥操作 / 暂停 / 急停 / 故障）、服务器连接、浏览器心跳和往返时间、**大急停按钮**（键盘 Esc 也是急停） |
| ① 档案 | 选档案、编辑（端口和标定从下拉选）、连接 / 断开、故障复位 |
| ② 操作 | 保持、镜像遥操作、暂停 / 继续、解除急停；下面列着 M2–M4 以后会加的模式 |
| ③ 模拟故障 | 只在模拟臂 / 假总线档案出现：读数失败、总线卡顿、主臂跳变 60°、主臂自动摆动开关 |
| 中间 | 三维（LeLab 原来的视图，显示从臂实测）+ 单关节跟随曲线（主臂、下发目标、从臂实测） |
| 右侧 | 遥测表（实测 / 主臂 / 目标 / 跟踪误差，被守卫限位或限速时标出来）、循环频率与周期 P95、**等价命令**（可复制到命令行复现）、事件日志 |

其它每个页面左下角都有一个圆形急停按钮。

三种档案（第一次打开自动生成，在 `~/.cache/huggingface/lerobot/lelab_platform/profiles/`）：

| 档案 | 后端 | 用途 |
|---|---|---|
| `sim-default` | 纯模拟臂 | 熟悉按钮、测急停和看门狗 |
| `fakebus-default` | **真 LeRobot `SO101Follower` / `SO101Leader` 类 + 内存假总线**（M0 的 FakeBus 思路） | 不接臂走一遍真机代码路径（连接顺序、写标定、configure、send_action） |
| `real-so101` | 真机 | 端口待填；标定名按 M0 约定预填 `white_follower_v07.json` / `black_leader_v07.json` |

## 3. 架构

```
浏览器（Mac，经 Tailscale）
   │ REST：按钮命令                 WebSocket /ws/platform：状态、30 Hz 遥测、事件、心跳 ping/pong
   ▼
FastAPI（Windows，LeLab 的 server.py）
   ├─ lelab/control/api.py       /platform/* 路由、/ws/platform
   └─ lelab/control/manager.py   会话管理器：全局唯一的硬件所有者，拉起 / 停止控制进程，心跳，急停
          │ 本地 TCP 127.0.0.1，一行一个 JSON（protocol.py）
          ▼
控制进程（每个会话一个子进程，崩溃不拖垮网页）lelab/control/process.py
   ├─ state.py     显式状态机
   ├─ safety.py    下发前守卫
   ├─ modes.py     控制模式注册表（hold、teleop_mirror）
   └─ hardware.py  后端：sim / fakebus / real（sim_arm.py 是模拟臂和假总线）
```

### 状态机

会话生命周期（服务器里）：`idle → starting → running → stopping → idle`，任何时候子进程崩溃或连接失败 → `fault`，点"故障复位"回 `idle`。

控制相位（控制进程里，只在 running 时有意义）：

| 从 | 事件 | 到 | 说明 |
|---|---|---|---|
| active(模式) | 切模式 | active(新模式) | 会动的模式要求浏览器心跳在 |
| active | 暂停 / 看门狗 / 读数失败 | paused | 停在**当前实测位置**；记下 resume_to |
| paused | 继续 | active(resume_to) | 要求服务器心跳和浏览器心跳都在、从臂读数正常 |
| paused | 切模式 | paused | 只改 resume_to，不动 |
| active / paused | 急停 | estop | 锁存；模式、继续都被拒 |
| estop | 解除急停 | active(**hold**) | 绝不自动恢复之前的模式 |

### 安全机制一览

| 机制 | 触发 | 动作 | 默认值（档案里可改） |
|---|---|---|---|
| 下发前守卫 | 每一帧 | NaN / inf 整帧丢弃并暂停；关节限位夹住；相对上一帧下发值限速；漏掉的关节保持 | 限位较宽（见 safety.py）；每帧 6°（30 Hz ≈ 180°/s），腕 8–10°，夹爪 8 |
| 夹爪下限 | 每一帧 | 夹爪目标不低于 2 | 防止扣死顶着发热（旧环境的老问题） |
| 浏览器心跳 | 控制台页面关闭、断网、标签页被冻结 | 暂停并保持 | 500 ms |
| 服务器心跳 | 网页后端卡死或崩溃 | 控制进程自己暂停并保持 | 500 ms |
| 服务器失联 | 超过 30 s | 控制进程断开并退出，**不卸力** | 30 s |
| 从臂读数 | 连续失败或单次读数 > 200 ms | 3 帧 → 暂停；300 帧（10 s）→ 故障退出，**不卸力** | |
| 急停 | 按钮、Esc、接口 | 停止下发并原地保持；可选卸力；同时停 LeLab 原有功能；控制进程 0.5 s 不回应就杀掉 | 原地保持 |
| 断开 | 点"断开" | 按档案：默认卸力（LeRobot 默认行为，臂会掉，界面会先确认） | 卸力 |

浏览器心跳用的是"服务器发 ping、页面立刻回 pong"，不是页面自己定时发：浏览器会把后台标签页的定时器降到 1 Hz，但收消息的回调不受影响。看的是 pong 之间的间隔，不是往返时间，所以 Tailscale 的延迟本身不会触发，只有抖动或断流超过 500 ms 才会。

**注意**：心跳只能说明"控制台页面还活着"，不能说明"有人在臂旁边"。从 Mac 远程操作时，臂旁边要有人，手边能断电。

## 4. 给后续模块的接口

| 模块 | 怎么接 |
|---|---|
| M2 主从臂操控 + 三维双臂 | 在 `modes.py` 里 `@register_mode` 新模式（只动从臂、只动主臂、反向镜像、回安全位）。需要驱动主臂的模式设 `leader_torque=True` 并覆盖 `leader_target()`。遥测里已经同时有 follower / leader / target，三维双臂直接用 `/ws/platform` 的 telemetry。 |
| M3 推理中心 | 注册 `policy` 类模式：`on_enter` 加载 / 连接推理引擎，`step()` 出动作，`on_pause` / `on_resume` 处理动作队列（暂停时模式对象保留，不会重新加载模型），延迟、队列深度、预测动作块放进 `ctx.telemetry_extra`（原样出现在遥测的 `extra` 里）。等价命令用 `commands.register_command_builder("policy")` 登记 `lerobot-rollout ...`。推理参数放 `Profile.extensions["inference"]`。 |
| M4 接管续训 | DAgger 的暂停 / 纠正映射到 `paused` 与一个 `correction` 模式；模式可以 `ctx.pause_request = "原因"` 主动请求暂停。 |
| M6 复盘 | 遥测已有循环频率、周期 P95、守卫触发、跟踪误差；会话报告可以直接从遥测流落盘。 |

协议（`protocol.py` 顶部有完整说明）和遥测字段（`process.py` 的 `_telemetry()`）都带版本号 `v: 1`。

## 5. 改了 LeLab 原有代码的地方

都是小改，方便以后合并上游：

| 文件 | 改动 |
|---|---|
| `server.py` | 挂上 `/platform/*` 和 `/ws/platform`；退出时断开平台会话；**修了一个原有 bug**：三维视图的广播线程在页面跳转时可能出现两个线程同时写同一个 WebSocket（前端偶发收到拼坏的 JSON），改成每个线程自己的停止信号 |
| `teleoperate.py` / `record.py` / `replay.py` / `rollout.py` | 开始前多查一项"平台控制台是否占着机械臂" |
| `utils/devices.py` | 加 `platform_session_active()` |
| `scripts/lelab.py` | 加 `--host`（从别的机器访问时用） |
| 前端 `ApiContext.tsx` | 页面由后端自己发出时，接口地址用页面来源地址（原来固定 `localhost:8000`，从 Mac 打开 Windows 的页面会打到 Mac 自己） |
| 前端 `SingleTabGuard.tsx`、`useCameraStream.ts`、`useAvailableCameras.ts` | `crypto.randomUUID`、`navigator.mediaDevices` 只在 https 或 localhost 下才有；用 `http://100.x` 打开时原版会**整页白屏**，加了兜底 |
| 前端 `App.tsx`、`LandingTopBar.tsx` | 加 `/console` 路由、首页"控制台"按钮、每页左下角急停 |

## 6. 真机待测清单

前提：M0 的接臂清单 1–4 步（找串口、两条臂按 `_v07` 新名字标定、命令行遥操作正常）在 **Windows** 上做完。
**臂动的时候人在旁边，手边能断电。** 每一步记下结果（通过 / 不通过 / 现象）。

### A. 先不动臂

| # | 做什么 | 通过标准 |
|---|---|---|
| A1 | Windows 上 `pytest tests -k "platform or host_flag" -q`（同样先设好 PYTHONPATH；环境里没有 pytest 就跳过这一项，不要为它装包） | 全部通过（Windows 上子进程、socket、计时第一次验证） |
| A2 | 按上面第 2、3 步启动（`python -m lelab.scripts.lelab --host <Tailscale IP> --no-open`），Mac 打开 `/console` | 页面正常，右上角"已连上服务器""心跳 正常"；记下往返 ms |
| A3 | 选 `sim-default` → 连接 → 镜像遥操作，看遥测 | 循环约 30/30 Hz，周期 P95 < 40 ms（Windows 计时是否正常就看这里） |
| A4 | 在 Mac 上切到别的标签页 30 s、最小化浏览器、让 Mac 锁屏 | 记录哪种会触发"浏览器心跳断开"。切标签页不应触发；锁屏 / 休眠触发是对的。若切标签页也误触发，把档案的心跳超时改到 1500 |
| A5 | 镜像中直接关掉 Mac 上的页面 | 1 s 内变"暂停（保持）"，原因是"控制台页面心跳断开" |
| A6 | 选 `fakebus-default` 连接、镜像、急停 | 和 sim 一样能用（真 LeRobot 类在 Windows 上走通） |

### B. 接真臂

| # | 做什么 | 通过标准 |
|---|---|---|
| B1 | 编辑 `real-so101`：从下拉选两条臂的 COM 口和 `_v07` 标定 → 保存 → 连接 | 进入"保持"，从臂**不跳**；遥测里读数 < 10 ms、循环接近 30 Hz |
| B2 | 镜像遥操作，慢慢拉主臂 | 方向全对，三维模型和真臂姿态一致（零点约定对不对就看这里） |
| B3 | 快速甩主臂 | 遥测表出现"限速"标记，从臂有点跟不上但不抖。手感太慢就把档案 JSON 里的 `max_step` 调大，记下合适的值 |
| B4 | 把主臂每个关节拉到极限 | 看从臂会不会碰到自己或桌子。按真实行程收紧 `joint_limits`（默认值是宽的） |
| B5 | 扣死主臂扳机 10 s | 从臂夹爪停在 2 附近，不顶死、不发热（摸一下） |
| B6 | 暂停 → 拉主臂 → 继续 | 暂停时从臂不动；继续后从臂限速追上主臂，不猛冲 |
| B7 | 镜像中关掉 Mac 上的页面 | 从臂 1 s 内停住，不掉 |
| B8 | 镜像中拔掉 Mac 的网络（或断 Tailscale） | 同 B7 |
| B9 | 镜像中按急停（按钮和 Esc 各一次） | 从臂立刻停在原地，不掉；"解除急停"后进入保持，不跳 |
| B10 | 档案改成"急停卸力"，**手扶着从臂**按急停 | 从臂卸力；解除急停时重新上力矩**不跳**（代码先把目标写成当前位置再上力矩，这一条最需要真机确认） |
| B11 | 保持状态下拔从臂 USB | 0.1 s 内"读数失败"暂停；插回去看能否恢复，10 s 内没恢复会转"故障"（不卸力）。记录实际行为 |
| B12 | 保持状态下断从臂电源再接上 | 同上，记录 |
| B13 | 镜像中在 Windows 终端 Ctrl+C 停掉 lelab | 从臂 0.5 s 内停住；30 s 后控制进程退出，从臂**不掉** |
| B14 | 在任务管理器里结束控制进程（PID 在状态里） | 页面显示"故障"，从臂停在最后位置；"故障复位"后能重新连接 |
| B15 | 点"断开" | 先弹确认（会卸力），手扶着，从臂落下 |
| B16 | 平台连着时打开 LeLab 原来的遥操作页 | 被拒绝（提示平台占着臂） |
| B17 | 断开平台后用 LeLab 原来的遥操作，按左下角急停 | 原遥操作停止（注意：LeLab 原功能停止时会卸力） |
| B18 | 复制"等价命令"，停掉 lelab，在终端跑 | 命令能跑，效果和平台镜像一致 |

### C. 已知限制（不在 M1 范围）

- 三维只显示从臂实测；主臂半透明模型和目标轮廓在 M2。
- LeLab 原来的**相机绑定和浏览器相机预览**依赖"浏览器和相机在同一台电脑"：从 Mac 远程打开时看不到 Windows 上的相机。录制前绑相机这一步先在 Windows 本机浏览器里做，或者后面改成用后端 MJPEG 画面（建议放进 M2/M3）。
- 用 `http://100.x` 打开不是"安全上下文"，浏览器的剪贴板等功能受限（"复制"按钮可能没反应，手动选中复制即可）。想要完整功能可以用 `tailscale serve` 给 Windows 开 HTTPS。
- 模拟臂的动力学只是粗略近似（一阶跟随 + 限速 + 1° 重力下垂），不能用来调控制参数。

## 7. 测试

```bash
pytest tests/test_platform_state_safety.py tests/test_platform_controller.py tests/test_platform_session.py -q
pytest -q   # 全部（LeLab 原有 + 平台）
```

| 文件 | 内容 |
|---|---|
| `test_platform_state_safety.py` | 状态机每条转移、守卫限位 / 限速 / NaN |
| `test_platform_controller.py` | 控制器同进程跑：镜像跟随、浏览器心跳断、服务器心跳断、失联退出、急停保持 / 卸力、读数失败恢复、主臂跳变限速、无主臂拒绝、假总线后端 |
| `test_platform_session.py` | 端到端（真的拉起控制进程）：档案增删、等价命令被 LeRobot 解析器接受、关页面自动暂停、急停、子进程被杀转故障、与原有功能互斥 |
| `test_scripts_lelab.py`（新增一条） | `--host` 传到 uvicorn |
