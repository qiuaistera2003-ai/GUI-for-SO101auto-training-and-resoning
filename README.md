> **这是 [LeLab](https://github.com/huggingface/leLab)（Apache-2.0，Hugging Face）的分支**，在它上面做 SO101 一键操作平台：
> 遥操作采集、推理、接管续训、RTC 选择、主从臂分别操控、实时三维等，目标是"点按钮就能操作 + 可视化"。
> 基于 LeLab `1dcaf42` 与 LeRobot v0.7.0；LeLab 原有说明保留在最下面，许可证见 [LICENSE](LICENSE)。

## 完整闭环（新手先看这里）

打开平台首页（`http://<地址>:8000/`），最上面就是这张流程图：点一步看怎么做和做完的标志，「去这一步」直达对应页面；每个功能页左下角（急停按钮旁边）还有一条小导航，告诉你现在在第几步、下一步去哪。
**第一次用，先在首页切到「模拟臂演练（不接臂）」把 2→8 步走一遍**：不接臂、不要模型和 GPU，大约 10 分钟。

```mermaid
flowchart LR
  A["1 标定两条臂"] --> B["2 连接遥操作"] --> C["3 采集示教数据"] --> D["4 训练模型"]
  D -.-> S["仿真试跑（可选，开发中）"] -.-> E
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

**任何时候**：Esc 或每页左下角红色「急停」；臂动的时候人在旁边，手边能断电。

各部分的说明和真机待测清单：
[M1 平台骨架](PLATFORM_M1.md)（控制台、急停、看门狗、启动方式）·
[M2 主从臂分别操控 + 双臂三维](PLATFORM_M2.md) ·
[M3 推理中心（本机 / 云端、RTC）](PLATFORM_M3.md) ·
[M4 接管续训闭环（DAgger）](PLATFORM_M4.md) ·
[MuJoCo 仿真](PLATFORM_SIM.md) ·
[泛化热力图 / 物体位置分析](PLATFORM_GENMAP.md)。
Windows 上怎么启动（不往现有环境装东西）见 PLATFORM_M1.md 第 1 节。

---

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
