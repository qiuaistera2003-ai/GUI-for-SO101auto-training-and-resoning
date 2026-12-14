# SO101 一键操作平台 · 云端（SSH）训练 / 微调

> 2026-12-14 · 分支 `claude/project-thread-8arqj6`（基于 v1 main；LeRobot v0.7.0）
> 解决的问题：π0.5 这类大模型在 Windows 的 4060（8 GB）上训不动，以前只能手动把数据集传到 AutoDL 用命令行训。

---

## 0. 结论

- 训练页「在哪训练」多了一项 **云端（SSH）**，接管续训页「3. 微调」多了 **在哪训：本机 / 云端（SSH）**。
  选了云端，平台自己做：连上目标机 → 把本机数据集（和微调的起点模型）经 SSH 传上去 → 在那里用 nohup 跑同一条
  `lerobot-train` → 本机持续拉日志，进度条、loss 曲线、日志和本机训练是同一套页面 → 检查点留在云端，按需「取回本机」。
- **断线不丢**：训练在云端用 nohup 跑，SSH 断线、本机平台重启、浏览器关掉都不影响它。平台按字节位置接着读日志，
  断了自动重连（2 秒起，最多 60 秒一次）；平台重启后从 `job.json` 接回同一个云端任务。「停止」会把云端进程一起停掉。
- **大模型不用取回**：每个检查点都记着云端路径（任务卡上有「复制云端路径」）。推理中心「云端检查点路径」填它，就能直接在云端推理。
  接管续训页上，推理位置是云端、微调也在同一台云端机器上的，点「部署」直接换成云端检查点，不经过本机。
- **SSH 设置沿用推理中心**：训练页可以一键选用某个档案「云端」里填的设置，也可以粘贴 AutoDL 的登录命令、单独改（训练和推理用两台机器也行）。
  只支持密钥登录，和推理中心一样。
- **目标机**：Linux（AutoDL）和 macOS 都行，云端脚本只用 bash、tar、tail、kill、ls、df、du。Windows 不能直接当目标机（见第 3 节）。
- 验证：在容器里起了一个真的 sshd 当"云端"，用平台的演示策略把整条链路跑通了（上传、训练、断线重连、平台重启接回、停止、取回、
  续训页云端微调 + 部署），**没有连过真 AutoDL**，见第 6 节待测清单。新增测试 10 项（`tests/test_ssh_cloud.py`），全量 547 passed。

## 1. 用 AutoDL 训练（第一次）

1. **AutoDL 上准备环境**（只做一次）：开一个有卡的实例，进 JupyterLab 终端或 SSH：
   ```bash
   # 和本机一样的 LeRobot v0.7.0（π0.5 要 pi 这一组依赖）
   conda create -y -n lerobot07 python=3.12 && source /root/miniconda3/bin/activate lerobot07
   pip install "lerobot[training,pi] @ git+https://github.com/huggingface/lerobot.git@v0.7.0"
   python -c "import lerobot, torch; print(lerobot.__version__, torch.cuda.is_available())"   # 0.7.0 True
   ```
   国内访问 GitHub / Hugging Face 慢的话，先开 AutoDL 的「学术加速」（`source /etc/network_turbo`），或用镜像。
2. **密钥登录**（只做一次）：在**跑平台后端的那台机器**（接臂的 Windows）上：
   ```powershell
   ssh-keygen -t ed25519            # 一路回车；已有 ~/.ssh/id_ed25519 就跳过
   type $env:USERPROFILE\.ssh\id_ed25519.pub
   ```
   把输出的一行加到 AutoDL 的 `/root/.ssh/authorized_keys` 末尾。然后在 Windows 上 `ssh -p <端口> root@<主机> echo ok` 应当不问密码直接打印 ok。
3. **训练页**：「在哪训练」选「云端（SSH）」→
   - 「或粘贴登录命令」里贴 AutoDL 控制台的登录指令（`ssh -p 端口 root@connect.xxx.seetacloud.com`），点「填入」；
   - 激活命令：`source /root/miniconda3/bin/activate lerobot07`（要访问 Hub 的话可以接着写 `; export HF_ENDPOINT=https://hf-mirror.com`）；
   - 工作目录：`/root/autodl-tmp/lelab`（AutoDL 的数据盘，系统盘只有 30 GB）；
   - 点「测试连接」：应当看到显卡型号、`LeRobot：0.7.0`、`cuda=True`、剩余空间；有问题会用黄字提示；
   - 设备选 `cuda`；π0.5 这种大模型「训练完自动取回」不要勾。
4. 选数据集（本机录的，会自动上传；本机没有的 Hub 数据集让云端自己下载）、策略、步数。
   **微调**填「从已有模型继续训」：可以是本机检查点目录（会上传）、云端路径（比如 `/root/autodl-tmp/pi05_base`），或 Hub 模型名（`lerobot/pi05_base`，云端下载）。
5. 点 Start Training。任务页先显示上传进度（`[lelab] 上传数据集 …：120.5 / 830.2 MB（15%，8.1 MB/s）`），然后是训练日志和 loss 曲线。
   第二次用同一份数据集 / 起点模型会显示「云端已有同样内容，跳过上传」。

截图：`so101-platform-fangan/cloud-train/` 里 4 张（训练页设置、上传、训练完成并取回、续训页「在哪训」）。

## 2. 先用自己的 Mac 当"云端"调通（不花 AutoDL 的钱）

思路：平台后端（接臂的 Windows，或者先在 Mac 本机跑平台）通过 SSH 登录 Mac，在 Mac 上训练。演示策略几百步一分钟内就训完，用来把链路走一遍。

1. Mac：系统设置 → 通用 → 共享 → 打开「远程登录」，记下它显示的 `ssh 用户名@地址`（Tailscale 下用 Tailscale 给的 100.x 地址或机器名）。
2. 把平台后端那台机器的公钥加到 Mac 的 `~/.ssh/authorized_keys`（同上第 1 节第 2 步）。后端就在 Mac 上跑的话：
   `cat ~/.ssh/id_ed25519.pub >> ~/.ssh/authorized_keys`，主机填 `127.0.0.1`。
3. 训练页填：
   - 主机 / 端口 / 用户：Mac 的地址、22、你的 Mac 用户名；
   - 激活命令：`source ~/work/gui-for-so101auto-training-and-resoning/.venv/bin/activate`（一键安装脚本建的环境，路径换成你的）；
   - 工作目录：`~/lelab-cloud`（可以写 `~`）；
   - 设备：`mps`（Apple 芯片）；
   - 「测试连接」会提示"目标机是 Darwin，只有 Linux + NVIDIA 能用 cuda"和"没看到 NVIDIA 显卡"，这是正常的。
4. 想不录数据就试：去「接管续训」页用模拟臂档案生成演示模型和演示数据集（M4 文档第 1 节），在训练页选那个数据集，
   「从已有模型继续训」填演示模型目录（接管续训页上「当前模型」显示的那个路径），步数 300。
   平台会自动带上演示策略插件。
5. 想试断线：训练中把 Wi-Fi 关几秒再开，或在后端机器上杀掉 `ssh … tail` 进程，日志会出现"连不上云端 … 秒后重连"，然后接着走；
   想试平台重启：训练中关掉平台再开，任务页出现"平台重启了，重新接上云端训练"。

**Windows 不能直接当目标机**：Windows 自带的 OpenSSH 服务登录后进的是 cmd / PowerShell，没有 bash、tail、nohup。
要用 Windows 的 4060 当训练机，可以在 WSL2 里装 Linux 版 LeRobot 并在 WSL2 里开 sshd（再做端口转发），比较折腾；
4060 训小模型（ACT、SmolVLA）直接选「Local」在本机训更简单。

## 3. 原理（怎么做到断线不丢）

```
本机平台（后端）                                       云端（AutoDL / Mac）
──────────────────                                     ─────────────────────────────
1. ssh: mkdir -p 工作目录 && pwd                    →  工作目录的绝对路径
2. ssh: cat datasets/<数据集>/.lelab_fingerprint     →  指纹相同就跳过上传
   本机 tar 流 ──ssh stdin──→ tar -xf - -C <目录>.part，成功后改名（半截不会被当成已上传）
3. 起点模型 / 演示插件：同上（models/<名字>-<指纹>、plugin/）
4. ssh: cat > train/<任务>/run.sh                    （激活命令 + lerobot-train …，把 python 的 pid 写进 pypid，结束时把退出码写进 exit_code）
   ssh: nohup bash -l run.sh >> train.log &           →  训练在云端后台跑，和 SSH 会话无关
5. ssh: tail -c +<字节位置> -f train.log             →  本机逐行解析进度 / loss，写进本机 log.jsonl
   断了 → ssh 查 exit_code / pid → 还在跑就重连接着读；结束了就把剩下的读完
6. 「取回本机」：ssh: tar -cf - -C <检查点>/pretrained_model . → 本机解到 run/checkpoints/<步数>/pretrained_model
```

- **指纹**：只看文件相对路径、大小、修改时间（不读内容），几 GB 的数据集也是瞬间算完。数据集录完再改了就会重新传。
- **字节位置**存在本机任务目录的 `remote_log_offset`，最多每秒写一次，所以平台崩溃后接回时，最后不到 1 秒的日志可能重复显示一次，不会丢。
- **停止**：`kill -TERM <pypid>`，run.sh 接着写退出码 143；本机任务记为 failed（-15），和本机训练点停止一样。
- **检查点**：训练日志里 `Checkpoint policy after step N` 一出现就记下（目录名和 LeRobot 一样补零到 6 位），结束时再 `ls` 一次核对。
  还在云端的检查点引用是 `ssh:<任务>@<目录名>`；在「Run on robot」里选它时平台会先自动取回（任务卡上的播放按钮要先点「取回本机」）。
- **设备**：命令在云端跑，本机的显卡探测不算数；没选就用 `cuda`。混合精度（AMP）照旧：cuda 上开了 AMP 就加 `--accelerator.mixed_precision fp16`。
- 云端的文件：`<工作目录>/datasets/`、`models/`、`plugin/`、`train/<任务>/{run.sh, train.log, pid, pypid, exit_code, run/}`。
  在训练页删掉任务只删本机记录，**云端文件不删**（AutoDL 的盘要自己清）。手动复现：`cd train/<任务> && bash run.sh`（先删掉 `run/`）。

## 4. 接管续训页

- 「3. 微调」下面选「云端（SSH）」：用这个档案推理中心「云端」那台机器。合并好的数据集、当前模型会传上去
  （当前模型如果已经是云端路径，就去云端读它的 `config.json` 拿策略类型，不再上传）。
- 训练完是否取回：推理位置是云端就不取回，否则自动取回最后一个检查点（这样「部署」能直接用本机路径）。
- 「4. 部署」：
  - 推理位置是云端、训练也在同一台（主机 + 端口 + 用户相同）→ 推理设置换成云端检查点路径；
  - 推理位置是本机、检查点还在云端 → 提示先到训练页点「取回本机」；
  - 训练机和推理机不是同一台 → 提示先取回，或把推理中心的云端改成训练那台。

## 5. 接口

| 接口 | 用途 |
| --- | --- |
| `POST /jobs/training` | 原有。`target` 多了 `{"runner": "ssh_cloud", "ssh": {...}, "fetch_final": false}` |
| `GET /jobs/runners/ssh` | 推理中心各档案填过的云端 SSH 设置 + 上次训练用的那套 |
| `POST /jobs/runners/ssh/check` | 测目标机：登录、系统、显卡、激活后的 lerobot / torch 版本、工作目录剩余空间 |
| `GET /jobs/{id}/checkpoints` | 原有。云端任务的检查点多了 `source: "ssh"`、`remote_path`、取回进度 `fetch_*` |
| `POST /jobs/{id}/checkpoints/{step}/fetch` | 把一个检查点取回本机（后台进行） |
| `POST /hil/train` | 原有。多了 `where: "local" \| "cloud"`、`fetch_final` |

训练页「从已有模型继续训」对应 `TrainingRequest.policy_path`（`--policy.path`），本机训练也能用。

## 6. 真机 / 真 AutoDL 待测清单

- [ ] Windows 上「测试连接」能连上 AutoDL（Windows 自带 ssh.exe；`C:\Users\<你>\.ssh\id_ed25519`）。
- [ ] 上传一个真实录制的数据集（几百 MB 到几 GB），看速度和进度显示；中途关掉平台，再开后任务应显示 interrupted（上传阶段不能接回，重新点开始即可；已经整个传完的数据集 / 模型不会重复传）。
- [ ] 在 AutoDL 上训一个 ACT（`cuda`，开 AMP），训练中断开 Tailscale / 拔网线 1 分钟，看能否自动重连、loss 曲线连续。
- [ ] 训练中关掉平台后端再开，任务页应接回同一个云端训练。
- [ ] 点「停止」，AutoDL 上 `nvidia-smi` 里进程应当消失。
- [ ] π0.5：「从已有模型继续训」填 `lerobot/pi05_base` 或云端已有的 π0.5 目录，batch 先用小的；看显存是否够（AutoDL 选 24 GB 以上的卡）。
- [ ] 训完不取回，在推理中心「云端检查点路径」粘贴「复制云端路径」得到的路径，启动云端推理服务。
- [ ] 接管续训页：推理位置选云端，「在哪训」选云端，走一轮合并 → 微调 → 部署。
- [ ] AutoDL 实例关机后再开机：任务会显示"云端训练进程不见了"。目前不支持从云端检查点续训（`--resume`），需要的话可以加。
