# SO101 一键操作平台 · v1

给 [SO-101](https://github.com/TheRobotStudio/SO-ARM100) 主从机械臂（一条主臂用手拉、一条从臂跟着动）做的**网页操作平台**：
采集示教数据、训练模型、让模型自己做、做错了人接手纠正、用纠正数据继续训练，全在浏览器里点按钮完成，并且实时画出三维姿态、延迟和数据。

它是 [LeLab](https://github.com/huggingface/leLab)（Hugging Face 的 LeRobot 网页界面，Apache-2.0）的分支，底层是 [LeRobot](https://github.com/huggingface/lerobot) v0.7.0。

> **现在的状态，先说清楚**
>
> - 所有功能都在**模拟臂**和 **MuJoCo 物理仿真**上跑通过，后端有 560 多项自动测试。
> - **还没在真机械臂上实测过**（串口、标定、力矩、真模型、云端 GPU 都没测）。接真臂请当作第一次试车：人在旁边，手放在急停和电源上。
> - 没有机械臂也能完整体验：装好后用模拟臂或仿真把整条流程点一遍，大约 15 分钟。

**目录**：[快速开始](#快速开始) · [没有机械臂：把全流程点一遍](#没有机械臂把全流程点一遍) · [有机械臂：怎么接](#有机械臂怎么接) · [完整闭环](#完整闭环) · [页面一览](#页面一览) · [常见问题](#常见问题) · [给开发者](#给开发者)

## 快速开始

需要：macOS（Apple 芯片 M1 及以后；Intel 芯片的 Mac 装不了新版 PyTorch，不支持）、Windows 10/11（64 位）或 Linux；装好 git；硬盘留 5 GB；第一次安装要联网下载 1–3 GB（主要是 PyTorch）。
**不需要**事先装 Python、Node 或显卡：安装脚本用 [uv](https://docs.astral.sh/uv/) 自动下载 Python 3.12，所有东西装在仓库里的 `.venv` 文件夹，不碰你电脑上已有的 Python / conda。

**macOS / Linux**（终端里）：

```bash
git clone https://github.com/qiuaistera2003-ai/GUI-for-SO101auto-training-and-resoning.git so101-platform
cd so101-platform
./install.sh      # 第一次 5–15 分钟
./start.sh        # 浏览器自动打开 http://localhost:8000
```

**Windows**（PowerShell 里；也可以在资源管理器里双击 `install.bat`、`start.bat`）：

```powershell
git clone https://github.com/qiuaistera2003-ai/GUI-for-SO101auto-training-and-resoning.git so101-platform
cd so101-platform
.\install.bat     # 第一次 5–15 分钟；仓库路径不要有中文和空格
.\start.bat       # 浏览器自动打开 http://localhost:8000
```

停止：在运行 `start` 的窗口按 Ctrl+C。之后每次用只要再跑 `start`。
更新：`git pull` 之后再跑一次 `install`（会复用已有环境，只装变了的部分）。
卸载：删掉整个仓库文件夹即可；平台的档案和数据在 `~/.cache/huggingface/lerobot/`，不要了也可以删。

## 没有机械臂：把全流程点一遍

打开 `http://localhost:8000`，首页最上面是「完整闭环」流程图，切到 **「模拟臂演练（不接臂）」**，每一步都写了点哪里、做完是什么样。
第一次打开会先弹出 LeLab 原有的英文导览（Welcome to LeLab），点「Maybe later」关掉，照中文流程图走就行。
不用标定、不用训练、不用 GPU。简要版：

**A. 模拟臂（约 10 分钟）**——两条臂都是程序模拟的，主臂会自己摆动，假装有人在拉。

1. **控制台**（首页右上）：档案选 `sim-default` → 连接 → 镜像遥操作。看三维模型和关节曲线跟着动；按 Esc 试急停，再「解除急停」。
2. **推理中心**：运行区选 `sim-default` → 连接 →「用演示模型」→ 在哪跑选「本机」→ 怎么跑选「RTC 实时分块」→ 开始推理。
   停止后换「异步不引导」再跑一次，对比「接缝记录」里的跳变，就能看出 RTC 的作用。
3. **接管续训**：选 `sim-default` 连接 → 模型选「有缺陷的演示模型（腕俯仰偏 12°）」→ 右侧「生成演示示教集」→ 开始接管会话。
   看到腕部偏了按**空格**暂停（主臂自动对齐从臂）→ 按 **Tab** 开始纠正，用「④ 模拟人手」把腕部扳回 −12° → 再按 Tab 结束 → 空格继续。
   做几次后结束会话 → 右侧「2. 合并」→「3. 微调」（步数填 150，CPU 上几十秒）→「4. 部署」→ 再开一轮，这次基本不用接管。

**B. MuJoCo 物理仿真（约 5 分钟）**——从臂换成物理仿真里的 SO-101，桌上有一个红色方块和一个绿色目标区，有四个相机画面。

1. 控制台档案选 `mujoco-cube` → 连接 → 镜像遥操作；点「新回合（方块随机放）」换方块位置，「方块放进目标区」看成功判定怎么亮。
2. 推理中心、接管续训页同样可以选 `mujoco-cube`，演示模型在仿真里跑，推理用的就是仿真相机拍到的画面。
3. **泛化热力图**（首页右上）：仿真里每一回合方块在哪、成没成功，会自动画在一张桌面图上，用来看模型在哪些位置能做对。
   演示模型不看画面也不会抓方块，所以它的测试点全是 ✕；换成真正训练出来的模型才有意义。

安装脚本最后会跑一次仿真自检。没有显示器的 Linux 服务器上可能因为缺 OpenGL 出不了仿真画面，这只影响 `mujoco-cube`，模拟臂照常。

## 有机械臂：怎么接

> 再说一次：**真机部分还没实测过。** 第一次接请按 [PLATFORM_M1.md 第 6 节「真机待测清单」](PLATFORM_M1.md#6-真机待测清单) 一项一项来，先不上力、再小幅度、最后才跑模型。

需要：一套 SO-101（主臂 + 从臂，Feetech 舵机，各一根 USB 线连电脑），按 [LeRobot 的 SO-101 教程](https://huggingface.co/docs/lerobot/so101) 装好、设好舵机 ID。可选：USB 相机（俯视、腕部）。

1. 两条臂插上 USB，`./start.sh`（Windows：`.\start.bat`）。
2. **标定**：首页左上 Robot 卡片 → 起个名字 → 配置。选主臂、从臂的串口（macOS 上像 `/dev/tty.usbmodem…`，Windows 上像 `COM3`），按页面提示把两条臂各标定一次。要用相机就在同一页添加，名字记住（例如 `front`、`wrist`），训练和推理要用同一个名字。
3. **控制台**：档案选 `real-so101` → 铅笔按钮编辑，从下拉里选两条臂的串口和刚才的标定文件 → 保存 → 连接 → 镜像遥操作。先慢慢拉主臂，确认从臂方向都对。
4. 之后照首页流程图「接真臂」那一栏走：采集示教 → 训练 → 推理 → 接管纠正 → 合并微调 → 部署。

**机械臂接 Windows、人在 Mac 上操作**（作者自己的用法）：两台电脑都装 [Tailscale](https://tailscale.com/)，在 Windows 上 `.\start.bat --host <Windows 的 Tailscale IP> --no-open`，Mac 浏览器打开 `http://<那个 IP>:8000`。
能打开这个页面的人就能动机械臂，所以只监听 Tailscale 地址，不要用 `0.0.0.0`。

**大模型放云端**：推理中心「在哪跑」选「云端 AutoDL」，填自己 GPU 服务器的 SSH 信息，页面会依次测 SSH、上传模型、启动推理服务、建隧道。这条链路只在本地模拟的 SSH 服务器上测过，没连过真 AutoDL，见 [PLATFORM_M3.md](PLATFORM_M3.md)。

**大模型也在云端训**：训练页「在哪训练」选「云端（SSH）」，接管续训页「在哪训」选「云端」，数据集自动传上去、在云端跑 lerobot-train，断线不丢，检查点按需取回或直接用于云端推理。同样只在本地模拟的 SSH 服务器上测过，见 [PLATFORM_CLOUD_TRAIN.md](PLATFORM_CLOUD_TRAIN.md)。

## 完整闭环

```mermaid
flowchart LR
  A["1 标定两条臂"] --> B["2 连接遥操作"] --> C["3 采集示教数据"] --> D["4 训练模型"]
  D -.-> S["仿真试跑（可选）"] -.-> E
  D --> E["5 推理<br/>本机 / 云端 · 同步 / RTC"]
  E --> F["6 接管纠正"] --> G["7 合并微调"] --> H["8 部署再跑一轮"]
  H -- "再来一轮，接管越来越少" --> F
```

| 步 | 做什么 | 在哪点 | 做完的标志 |
|---|---|---|---|
| 1 标定两条臂 | 选串口，主臂、从臂各标一次；要看画面就在同一页加相机（名字记住，训练和推理要一致） | 首页 Robot 卡片 → 配置（`/calibration`） | Robot 卡片显示 Ready；控制台编辑档案时能选到这份标定 |
| 2 连接遥操作 | 档案 `real-so101` 选好串口和标定 → 连接 → 镜像遥操作；「只动从臂」试行程，存一个安全位 | 首页右上「控制台」（`/console`） | 状态灯「镜像遥操作」，循环约 30 Hz；三维里主臂没有红色段，方向和真臂一致 |
| 3 采集示教数据 | 新建数据集，用主臂带从臂把任务做几十遍（常见做法 50 条左右）；去录制前先在控制台「断开」 | 首页 Dataset → 输入新名字 → Create new dataset…（`/recording`） | 数据集浏览器里每一条画面和关节曲线对得上 |
| 4 训练模型 | 选数据集和策略（4060 上先用 ACT），本机或云端训练 | 首页「Create a model」→ Training（`/training`） | 任务完成、有检查点，推理中心能扫描到 |
| 5 推理 | 选模型；在哪跑：本机 / 本机服务 / 云端 AutoDL / 局域网；怎么跑：同步 / RTC 实时分块 / 异步不引导 | 首页右上「推理中心」（`/inference-center`） | 从臂按策略做任务；RTC 可行域是绿色、断粮 0、接缝跳变很小 |
| 6 接管纠正 | 做错了按空格暂停（主臂自动对齐到从臂）→ Tab 开始纠正 → 手扶主臂做对 → Tab 结束 → 空格继续 | 首页右上「接管续训」（`/hil`） | 「已存条数」每次 +1，时间线出现红色纠正段 |
| 7 合并微调 | 原示教集 + 所有接管数据合并，在当前模型上微调 | 接管续训页右侧 2. 合并 → 3. 微调 | 合并显示条数和纠正帧数；loss 曲线下降 |
| 8 部署再跑一轮 | 部署新模型，回到第 6 步再跑 | 接管续训页右侧 4. 部署 | 版本关系图多一轮；每分钟接管次数下降、平均干预间隔变长 |

## 页面一览

| 页面 | 地址 | 做什么 |
|---|---|---|
| 首页 | `/` | 完整闭环流程图、机器人 / 数据集 / 训练任务卡片 |
| 控制台 | `/console` | 连接机械臂（模拟 / 仿真 / 真机）、镜像遥操作、主从臂分别操控（只动从臂、只动主臂、点动、回安全位）、双臂实时三维、遥测、急停 |
| 推理中心 | `/inference-center` | 选模型；在哪跑：本机 / 本机服务 / 云端（SSH 隧道）/ 局域网；怎么跑：同步 / RTC 实时分块 / 异步不引导；实时画延迟、队列、RTC 可行域、接缝 |
| 接管续训 | `/hil` | 模型做错时暂停、人用主臂纠正，纠正段自动存成数据；合并 → 微调 → 部署，版本关系图和每轮接管次数 |
| 泛化热力图 | `/genmap` | 示教时和测试时物体放在哪、成没成功，画在一张桌面图上（仿真全自动；真机从数据集第一帧点选或按颜色自动找） |
| 标定 / 录制 / 训练 / 数据集 | `/calibration` `/recording` `/training` | LeLab 原有功能：网页标定、录数据集、训练、浏览和上传数据集 |

**任何页面**左下角都有红色急停按钮，键盘 Esc 也是急停；浏览器关掉或卡住时机械臂会自动停住保持。

每一块的设计、测试情况和真机待测清单：
[M1 平台骨架](PLATFORM_M1.md)（控制台、状态机、急停、看门狗）·
[M2 主从臂分别操控 + 双臂三维](PLATFORM_M2.md) ·
[M3 推理中心（本机 / 云端、RTC）](PLATFORM_M3.md) ·
[M4 接管续训闭环（DAgger）](PLATFORM_M4.md) ·
[MuJoCo 仿真](PLATFORM_SIM.md) ·
[泛化热力图](PLATFORM_GENMAP.md) ·
[云端（SSH）训练 / 微调](PLATFORM_CLOUD_TRAIN.md)。
这些文档里的启动方式（设 `PYTHONPATH`、`python -m lelab.scripts.lelab`）是开发时的写法，现在用上面的 `start` 脚本就行。

## 常见问题

**下载很慢 / 超时（例如在国内）**：给 PyPI 换镜像再装。PyTorch 默认从 download.pytorch.org 下载，要一起走镜像就把 `UV_TORCH_BACKEND` 设成空（macOS / Linux）或 `none`（Windows）。

```bash
# macOS / Linux
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple UV_TORCH_BACKEND= ./install.sh
```
```powershell
# Windows
$env:UV_DEFAULT_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"; $env:UV_TORCH_BACKEND="none"; .\install.bat
```

uv 下载 Python 走的是 GitHub，慢的话可以加 `UV_PYTHON_INSTALL_MIRROR=<镜像地址>`，或者事先自己装好 Python 3.12（uv 会直接用）。
LeRobot 本身要从 GitHub 拉代码，所以需要能访问 github.com。
在 Linux 上，LeRobot 指定从 download.pytorch.org 装 `torchcodec`，这一项镜像替代不了；实在连不上可以再加 `UV_NO_SOURCES=1`，改从 PyPI 装。

**8000 端口被占用**：上次没关干净。运行 `./start.sh --stop`（Windows：`.\start.bat --stop`）再启动。

**Windows 上双击 `install.bat` 闪退或提示找不到 git**：先装 [Git for Windows](https://git-scm.com/download/win)，然后重新打开 PowerShell。仓库要放在纯英文、不带空格的路径下，例如 `D:\so101\platform`。

**有 NVIDIA 显卡吗？** 不需要。Windows / Linux 上有 NVIDIA 显卡时安装脚本会自动装 CUDA 版 PyTorch（更大），没有就装 CPU 版。模拟臂、仿真和小步数微调在 CPU 上都能跑；真要训练模型（ACT、SmolVLA）还是要 GPU 或云端。

**`mujoco-cube` 连不上**：看启动窗口里的报错。多数是没装 mujoco（重跑 `install`）或没有 OpenGL（没有显示器的 Linux 服务器）。单独自检：`.venv/bin/python -m lelab.sim.check`（Windows：`.venv\Scripts\python -m lelab.sim.check`）。

**平台的档案、标定、数据集存在哪**：`~/.cache/huggingface/lerobot/`（Windows 是 `C:\Users\<你>\.cache\huggingface\lerobot\`）。档案在其中的 `lelab_platform/profiles/`，第一次打开控制台时自动生成 `sim-default`、`fakebus-default`、`real-so101`、`mujoco-cube` 四个。

## 给开发者

```bash
source .venv/bin/activate                 # Windows：.venv\Scripts\Activate.ps1
uv pip install -e ".[full,kinematics,test]" # 测试依赖
pytest                                    # 后端测试
cd frontend && npm ci && npm test         # 前端测试（要 Node 22）
lelab --dev                               # 前后端热重载：Vite :8080 + uvicorn :8000
```

- 后端 FastAPI（`lelab/`）：平台的新代码在 `lelab/control/`（会话管理器、控制进程、状态机、安全守卫）、`lelab/inference/`、`lelab/hil/`、`lelab/sim/`、`lelab/genmap/`；LeLab 原有功能在 `lelab/*.py`。代码结构说明见 [CLAUDE.md](CLAUDE.md) 和各 PLATFORM 文档的「架构 / 实现」节。
- 前端 React + Vite（`frontend/`）。为了让没有 Node 的机器也能直接用，打包产物 `frontend/dist` 提交在仓库里；改了前端要 `cd frontend && npm run build` 再一起提交。

---

<details>
<summary>以下是 LeLab 原有的英文说明（安装方式以上面为准）</summary>


<h1 align="center">🦾 LeLab</h1>

<p align="center">
  <b>The official graphical interface for <a href="https://github.com/huggingface/lerobot">LeRobot</a>.</b>
</p>

<div align="center">

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/huggingface/leLab/blob/main/LICENSE)
[![HF Space](https://img.shields.io/badge/🤗-Open%20in%20Spaces-yellow)](https://huggingface.co/spaces/lerobot/LeLab)
[![Discord](https://img.shields.io/badge/Discord-Join_Us-5865F2?style=flat&logo=discord&logoColor=white)](https://discord.gg/q8Dzzpym3f)

</div>

**LeLab** is a web app that puts the full LeRobot workflow — calibrate, teleoperate, record, train, replay — into a single browser UI. Plug in your arm, open the app, and go. No CLI gymnastics, no keyboard prompts.

🤗 A web-native front door to LeRobot, designed so newcomers can get from "unboxing" to "training their first policy" in minutes.

🤗 Install and run everything with a single command.

## Quick Start

Grab the one-liner from the [LeLab Space](https://huggingface.co/spaces/lerobot/LeLab) — it installs and runs LeLab + LeRobot in a single command.

A page will automatically open in your browser and you are ready to go.

## What you can do

<div align="center">
  <table>
    <tr>
      <td>🎯 <b>Calibrate</b></td>
      <td>Guided web flow for both arms — no keyboard prompts.</td>
    </tr>
    <tr>
      <td>🕹️ <b>Teleoperate</b></td>
      <td>Move the leader, the follower mirrors it. Live joint streaming.</td>
    </tr>
    <tr>
      <td>📹 <b>Record</b></td>
      <td>Capture episodes into a LeRobotDataset, with cameras.</td>
    </tr>
    <tr>
      <td>🔎 <b>Browse</b></td>
      <td>Watch the episodes of a dataset on disk — every camera, frame by frame, with a joint-motion trace. No upload required.</td>
    </tr>
    <tr>
      <td>🧠 <b>Train</b></td>
      <td>Kick off a LeRobot training job, watch logs live.</td>
    </tr>
    <tr>
      <td>🤖 <b>Run inference</b></td>
      <td>Execute a trained policy on the follower.</td>
    </tr>
    <tr>
      <td>⏪ <b>Replay</b></td>
      <td>Re-run any recorded episode.</td>
    </tr>
    <tr>
      <td>☁️ <b>Upload</b></td>
      <td>Push your dataset to the <a href="https://huggingface.co/">Hugging Face Hub</a> in one click.</td>
    </tr>
  </table>
</div>

## Camera rotation

If a camera is mounted upside down or sideways, select its **Rotation** in the camera setup on the Calibration page.
Choose 0°, 90°, 180°, or 270° clockwise. For an upside-down wrist camera, choose 180°.

LeLab saves the rotation for each camera. Setup and teleoperation previews, recorded frames, and inference use the selected rotation.
Profiles without a rotation setting use 0°.

The resolution setting describes the camera's capture resolution. A 90° or 270° rotation swaps the output dimensions.
For example, a 640 × 480 capture becomes a 480 × 640 observation. The preview shows the complete rotated frame.

Before inference, select the same rotation used for the training dataset. Check it again if you change the camera binding.
Checkpoint image dimensions do not establish image orientation. For example, 0° and 180° have the same dimensions.
The setting applies to new observations; it does not change existing recordings or checkpoints.

## Resources

- **[LeRobot](https://github.com/huggingface/lerobot):** the underlying library — go here for everything beyond the UI.
- **[LeLab Space](https://huggingface.co/spaces/lerobot/LeLab):** try the UI in your browser.
- **[Discord](https://discord.gg/q8Dzzpym3f):** chat with the LeRobot community.
- **[CLAUDE.md](CLAUDE.md):** architecture rundown for contributors.

## Contribute

PRs welcome. Hot-reload mode for working on the code:

```bash
lelab --dev
```

Vite on `:8080`, uvicorn `--reload` on `:8000`. Installing LeLab builds the frontend bundle, so PRs never include `frontend/dist`.

<div align="center">
<sub>Originally hacked together by <a href="https://www.linkedin.com/posts/nicolas-rabault-_lerobot-hackathon-lerobot-ugcPost-7341065019368828930-jTnl/">Team LeLab at the 2025 LeRobot Worldwide Hackathon 🏆</a>, now maintained by the <a href="https://huggingface.co/lerobot">LeRobot</a> team at <a href="https://huggingface.co">Hugging Face</a> with ❤️</sub>
</div>

</details>
