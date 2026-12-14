# SO101 一键操作平台 · MuJoCo 仿真测试环境

> 2026-12-12 · 分支 `claude/project-thread-kj8w2i`（基于 PR 1 的 `claude/project-thread-e7f3kh`：M2 + M3 + M4 集成版；LeRobot v0.7.0）
> 对应方案：`SO101一键操作平台方案-2026-12-12.md` 第 160 行"仿真（可选，后期）"；背景见 `hku-visit-2026-12-12/3-仿真分辨率与环境复刻.md`。

---

## 0. 结论

- 平台多了一种机械臂后端 **`mujoco`**，和"模拟臂、假总线、真机"并列。选档案 **`mujoco-cube`** → 连接，从臂就换成了 MuJoCo 物理仿真里的 SO-101：
  桌上有一个 3 cm 的红色方块和一个绿色目标区，有正面、俯视、总览、腕部四个相机。
- **遥操作、点动、推理（含 RTC）、接管续训、急停、看门狗都不用改**：仿真从臂和真从臂对外接口一样（度、夹爪 0–100、`<关节>.pos`），所有模式照常走安全守卫。
- 控制台、推理中心、接管续训三个页面在 mujoco 档案下多一块"**MuJoCo 仿真**"面板：实时画面（四个相机切换）、回合数、成功次数、方块位置，
  按钮"新回合（方块随机放）/ 新回合（固定位置）/ 方块放进目标区"。方块静止在目标区里自动判"成功"。
- 推理用的相机画面就是仿真相机渲染出来的（不是简笔画），所以视觉策略在仿真里真的"看得到"方块。
- **主臂两种接法**：端口留空 = 模拟主臂（和 sim-default 一样会自己摆、能"模拟人手"）；**填上真主臂的端口和标定 = 用真主臂遥操作仿真里的从臂**（真从臂不用接、不会动）。
- 物理是真的：关节阻尼和摩擦、重力、位置伺服的力矩上限、夹爪和方块的接触。自动测试里仿真臂能从上方把方块夹起来抬到 5 cm 以上。急停选"卸力"时臂会在重力下往下掉，和真机一样。
- **只多一个可选依赖 `mujoco`**（约 10 MB，Windows / macOS / Linux 都有现成安装包，不需要显卡和 CUDA）。不装的话平台其它功能完全照常，只有连接 mujoco 档案时会提示安装。
- 测试：新增 21 项（`tests/test_sim_mujoco.py`），全量通过；前端 60 项通过；浏览器里走了控制台（镜像遥操作、重置、成功判定）、推理中心（演示策略 + RTC 在仿真里跑）、接管续训页（截图在共享文件夹 `so101-platform-fangan/sim-mujoco/`）。

## 1. 在 mjlab / MuJoCo 上建测试环境：最快的路线

| 方案 | 结论 |
|---|---|
| **原生 MuJoCo + Menagerie 的 SO-101 模型**（本分支用的） | 只装 `mujoco` 一个包；模型现成（MuJoCo Menagerie `robotstudio_so101`，比官方 MJCF 多了夹爪碰撞体和腕部相机，能抓东西）；单个环境实时跑、能渲染、能人工接管，正好是平台要的 |
| mjlab（Isaac Lab 接口 + MuJoCo Warp） | 面向"GPU 上几千个环境并行训强化学习"：训练要 NVIDIA 显卡，macOS 只能看评测结果，没写支持 Windows，自带任务都是 Unitree G1 人形。**以后要在仿真里大规模训强化学习策略时再考虑** |
| LeIsaac（LeRobot EnvHub 里的 SO-101 抓橙子 / 抓方块等） | 要 Isaac Sim + NVIDIA 显卡，太重 |
| PyPI 上的 `so101-nexus-mujoco` | 没有说明文档，不建议依赖 |

## 2. 怎么跑

### 2.1 先装 mujoco（只需一次，自己决定装在哪个环境）

平台后端跑在哪个环境，就在哪个环境里装：

```bash
pip install mujoco          # 或者在仓库目录里：pip install -e ".[sim]"
```

**这一步会往环境里装包**（mujoco、glfw、pyopengl 三个小包，不动 torch / lerobot）。如果不想动 Windows 上 M0 的环境，可以：
- 只在 Mac 上试（Mac 上另建一个环境，或者在现有环境里装）；
- 或者在 Windows 上把 M0 环境复制一份再装（`conda create --clone` 或者 venv）。

### 2.2 不开平台，先自检

```bash
python -m lelab.sim.check        # 加载场景、跑 2 秒物理、四个相机各出一张图，最后一行"全部通过"
python -m lelab.sim.view         # MuJoCo 自带的交互窗口（macOS 要用 mjpython -m lelab.sim.view）
```

`check` 的图存在 `./lelab_sim_check/`。哪一步失败会直接说原因（没装 mujoco / 场景加载失败 / 没有 OpenGL 出不了图）。

### 2.3 在平台里用

照 `PLATFORM_M1.md` 第 1 节启动（Windows 上设 `PYTHONPATH`，`python -m lelab.scripts.lelab --host <Tailscale IP> --no-open`），然后：

1. 控制台 → 档案选 **`mujoco-cube`** → **连接**（加载场景约 1 秒）；
2. 中间出现仿真画面。点**镜像遥操作**，仿真从臂跟着模拟主臂动；
3. 点 **新回合（方块随机放）** 换一个方块位置；**方块放进目标区** 可以直接看"成功"标记是怎么亮的；
4. 推理中心：**用演示模型** → **开始推理**，策略在仿真里跑，右边的 RTC 指标照常；
5. 接管续训：和模拟臂一样，`④ 模拟人手` 也能用（主臂是模拟主臂时）。

想用真主臂遥操作仿真：编辑档案（铅笔按钮）→ 主臂端口选真主臂的 COM 口、主臂标定选 `black_leader_v07.json` → 保存 → 连接。

### 2.4 档案里的仿真选项

| 字段 | 默认 | 说明 |
|---|---|---|
| `backend` | `mujoco` | |
| `sim.scene` | `cube_pick` | `cube_pick`：抓方块放进目标区；`empty`：空桌面（只练遥操作 / 急停） |
| `sim.randomize` | `true` | 新回合时方块位置随机（左侧 10 cm × 9 cm 范围内，带随机转角） |
| `sim.seed` | 空 | 填数字 = 每次连接后方块位置的顺序一样，方便对比两个模型 |
| `leader.port` | 空 | 空 = 模拟主臂；填了 = 真主臂 |

## 3. 设计

```
浏览器 ──REST──► /platform/sim/reset、place_cube、info
       ──<img>─► /platform/sim/stream.mjpg（MJPEG，经 Tailscale 也能看）
                       │ 本地 TCP 命令 sim_frame（不进控制线程，见下）
控制进程 ─────────────┴─────────────────────────────────────────────
  Hardware(backend="mujoco")
    ├─ 从臂 MujocoSO101Follower（lelab/control/mujoco_arm.py）—— 接口同 SO101Follower
    ├─ 主臂 SimSO101Leader 或 真 SO101Leader
    └─ MujocoWorld（lelab/sim/world.py）
         ├─ MjModel / MjData + 锁；物理按墙上时钟惰性推进（每次读写时补算，5 ms 步长）
         ├─ 场景（scenes.py）：Menagerie so101.xml + 桌子、方块、目标区、相机
         ├─ 任务状态：回合、成功判定（方块静止在目标区里）、抬起高度
         └─ 渲染线程：持有 OpenGL 上下文，所有画面请求排队渲染
  推理相机 MujocoCamera（lelab/inference/cameras.py）：后台线程按帧率渲染，read() 只拿最新一帧
```

要点：

- **单位**：LeRobot 读数（度，标定中点为 0）直接换成弧度就是 MJCF 关节角；夹爪 0–100 也按度换算（和 M2 三维视图、运动学一致），超出行程的夹到行程里。测试检查了仿真末端位置和 M2 运动学算的差在 3 cm 以内（两边"末端点"定义略不同）。
- **卸力** = 把位置伺服的增益清零，臂在重力下掉；**上力矩**前先把目标写成当前位置，不跳（和真机代码一样）。
- **重置只放回方块，不瞬移机械臂**：瞬移会让"下发目标"和"实测位置"突然对不上；让臂回去用 M2 的"回安全位"，和现实一样。
- **渲染不拖慢控制循环**：画面请求（`sim_frame`）在控制进程的读线程里就被分到一个后台线程，不进 30 Hz 控制线程；
  新建 OpenGL 上下文会卡住整个 Python 进程零点几秒，所以连接时（控制循环开始前）先建好 640×480 和 320×240 两个渲染器，其它较小尺寸从它们裁切缩放。
- **渲染不了不影响物理**：没有 OpenGL（远程桌面、无显卡驱动的服务器）时，连接照样成功，事件里提示"仿真画面不可用"。Linux 无显示器时自动用 EGL。

## 4. 顺手修的两个问题（不只影响仿真）

| 问题 | 原因 | 改法 |
|---|---|---|
| 连接后立刻显示"服务器心跳断开，已自动暂停" | 控制进程在**连接硬件之前**就开始计服务器心跳，但服务器要等连接完成（ready）才开始发心跳。连接超过 0.5 s 就会误报。真机连接要几秒，同样会遇到 | `Controller.connect()` 结束时重新开始计时（`process.py`） |
| 推理中相机读不到画面时整个控制进程报"故障" | 相机 `read()` 抛的异常没人接，一路冒到控制循环。真相机线松了也会这样 | 策略模式、接管纠正录制时接住，改成"暂停并保持"，原因写进事件（`inference/mode.py`、`hil/mode.py`） |

## 5. 改了哪些文件

新文件：`lelab/sim/`（`__init__.py`、`scenes.py`、`world.py`、`check.py`、`view.py`、`assets/`）、`lelab/control/mujoco_arm.py`、`lelab/control/api_sim.py`、
前端 `SimScenePanel.tsx`、`tests/test_sim_mujoco.py`、本文件。

| 文件 | 改动 |
|---|---|
| `lelab/control/hardware.py` | 新后端 `mujoco`：建仿真世界、从臂、主臂（模拟或真）；场景命令、仿真画面；状态里带 `sim`；断开时收掉仿真世界 |
| `lelab/control/profiles.py` | `backend` 加 `mujoco`；`SimSettings` 加 `scene`、`randomize`、`seed`；默认档案 `mujoco-cube` |
| `lelab/control/process.py` | `sim` 命令返回场景结果；`sim_frame` 命令走后台线程；连接事件写明后端；连接后重新计服务器心跳 |
| `lelab/control/manager.py` | 加 `request()`：发命令并拿回结果（画面） |
| `lelab/control/api.py` | 末尾挂上 `/platform/sim/*` |
| `lelab/control/commands.py`、`lelab/hil/commands.py` | 等价命令的说明里加 mujoco 档案 |
| `lelab/inference/cameras.py`、`settings.py` | `MujocoCamera`；mujoco 档案的推理默认值和模拟臂一样（演示模型 + front 320×240） |
| `lelab/inference/mode.py`、`lelab/hil/mode.py` | 相机读取失败改成暂停（见第 4 节） |
| `pyproject.toml` | 可选依赖 `sim = ["mujoco>=3.3"]`；打包时带上 `lelab/sim/assets` |
| 前端 `Console.tsx`、`InferenceCenter.tsx`、`HilLoop.tsx` | mujoco 档案下显示仿真面板；后端名称 |
| 前端 `ProfileEditor.tsx` | 后端下拉加 MuJoCo；场景、随机、种子；没装 mujoco 时提示 |
| 前端 `platformApi.ts`、`inferenceCenterApi.ts` | 类型和接口 |
| `frontend/dist/` | 重新打包 |

## 6. 待测清单

**不需要接臂。** 每步记下 通过 / 不通过 / 现象。

### A. 装好 mujoco 的那台电脑上

| # | 做什么 | 通过标准 |
|---|---|---|
| A1 | `python -m lelab.sim.check` | 最后一行"全部通过"；四张图能打开、看得到黄色的臂、红色方块、绿色圆圈。记下每个相机的渲染毫秒数（有显卡时应该 < 10 ms） |
| A2 | `python -m lelab.sim.view`（Mac：`mjpython -m lelab.sim.view`） | 弹出 MuJoCo 窗口，能转视角，双击方块后 Ctrl + 右键能推它 |
| A3 | 环境里已有 pytest 时：`python -m pytest tests/test_sim_mujoco.py -q` | 全部通过 |

### B. 平台里（模拟主臂）

| # | 做什么 | 通过标准 |
|---|---|---|
| B1 | 控制台选 `mujoco-cube` → 连接 | 1–2 秒内进入"保持"，**不出现"服务器心跳断开"**；中间出现仿真画面；遥测循环约 30 Hz |
| B2 | 镜像遥操作 | 仿真从臂跟着模拟主臂动，三维视图和仿真画面姿态一致 |
| B3 | 四个相机按钮来回切 | 画面切换；腕部相机跟着手腕动 |
| B4 | 新回合（随机）点 3 次；方块放进目标区 | 方块每次换位置，回合数 +1；放进目标区后左上角亮"成功"，成功次数 +1 |
| B5 | 急停档案改成"卸力"，按急停 | 仿真臂在重力下往下掉；解除急停后重新上力、不跳 |
| B6 | 推理中心：用演示模型 → RTC → 开始推理 | 仿真臂动起来；推理耗时、接缝和模拟臂上差不多；**没有出现"故障"** |
| B7 | 从 Mac 经 Tailscale 打开控制台 | 仿真画面能看到（画面是服务器推过来的，不依赖浏览器所在的电脑） |
| B8 | 打开仿真画面的同时看遥测的"周期 P95" | 和不看画面时相比没有明显变大（< 40 ms） |

### C. 真主臂 + 仿真从臂（可选，主臂要接上）

| # | 做什么 | 通过标准 |
|---|---|---|
| C1 | 编辑档案：主臂端口、`black_leader_v07.json` → 连接 | 事件里写"MuJoCo 仿真 + 真主臂" |
| C2 | 镜像遥操作，一个关节一个关节拉主臂 | 仿真从臂方向全对（这一步同时也在核对 M2 三维视图的方向） |
| C3 | 试着用主臂在仿真里抓方块放进目标区 | 能抓起来；放进去后亮"成功"。记下手感（仿真夹爪的力和摩擦是估的） |

## 7. 已知限制 / 以后可以做

- 仿真动力学参数（舵机力矩、摩擦）来自 TheRobotStudio / Menagerie 的估计值，不是对你这两条臂辨识出来的；**适合测流程和逻辑，不适合调控制参数**。
- 仿真相机的位置是按常见 SO-101 布置估的，不是你的真实相机。等 `4-相机标定` 做完，可以把标定出的内外参写进 `scenes.py`，再按 `3-仿真分辨率与环境复刻.md` 做真图 / 仿真图叠图检验。
- 接管续训里"生成演示示教集"仍然用简笔画相机，和仿真画面不一样（演示策略不看画面，不影响演示闭环）。要在仿真里录真正的示教数据，下一步可以把录制接到仿真相机上。
- 成功判定目前只在仿真面板里显示，没接进 `/hil` 的统计（例如"每轮成功率"）。需要的话下一步加。
- 没做"仿真和真机同时跑"（数字孪生镜像：真从臂动、仿真跟着动）；结构上只要新增一个"只读真臂、写进仿真"的模式就行。
