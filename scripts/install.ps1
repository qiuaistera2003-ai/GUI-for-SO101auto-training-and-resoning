# 一键安装（Windows）：在仓库里建一个独立的 Python 3.12 环境 .venv，装上平台和 LeRobot v0.7.0 + MuJoCo 仿真。
#
#   双击仓库根目录的 install.bat，或在 PowerShell 里：  .\install.bat
#   再跑一次就是更新（拉了新代码后用）。
#
# 不改系统 Python，不碰你已有的 conda / venv：所有东西都在本目录的 .venv 里，删掉 .venv 就卸干净了。
# 网络慢（例如国内）时先设镜像再装，见 README「常见问题」。
$ErrorActionPreference = "Continue"   # uv 往 stderr 打进度，用 Stop 会被 PowerShell 5.1 当成错误
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RepoDir = Split-Path -Parent $PSScriptRoot
$Venv    = Join-Path $RepoDir ".venv"
$Py      = Join-Path $Venv "Scripts\python.exe"
Set-Location $RepoDir

function Step([string]$msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Fail([string]$msg) { Write-Host ""; Write-Host "[安装失败] $msg" -ForegroundColor Red; exit 1 }

if ($RepoDir -match '[^\x21-\x7E\\:]') {
    Fail "仓库路径里有空格或中文：$RepoDir 。请把仓库放到纯英文、不带空格的路径（例如 D:\so101\platform）再装。"
}
# 防止已激活的 conda / venv 干扰（只影响本窗口）
Remove-Item Env:CONDA_PREFIX, Env:VIRTUAL_ENV -ErrorAction SilentlyContinue

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Fail "没找到 git。LeRobot 要从 GitHub 装，先装 Git for Windows：https://git-scm.com/download/win ，装完重新打开窗口再跑。"
}

# 1) uv：一个很快的 Python 包管理器，还能自己下载 Python 3.12，所以不要求你事先装好 Python
$env:Path = "$env:USERPROFILE\.local\bin;" + $env:Path
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Step "安装 uv（装到 $env:USERPROFILE\.local\bin，只这一个程序）"
    powershell -NoProfile -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Fail "uv 没装上。可以手动装：https://docs.astral.sh/uv/getting-started/installation/"
    }
}
Write-Host (uv --version)

# 2) Python 3.12 环境（LeRobot v0.7.0 要求 >= 3.12；固定 3.12，避免新版 Python 还没有现成的安装包）
$reuse = $false
if (Test-Path $Py) {
    & $Py -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" 2>$null
    $reuse = ($LASTEXITCODE -eq 0)
}
if ($reuse) {
    Step "复用已有环境 .venv"
} else {
    Step "创建 Python 3.12 环境 .venv（没有 3.12 的话 uv 会自动下载一份，约 30 MB）"
    if (Test-Path $Venv) { Remove-Item -Recurse -Force $Venv }
    uv venv --python 3.12 $Venv
    if ($LASTEXITCODE -ne 0) { Fail "建环境失败（uv venv）。" }
}

# 3) 平台本身 + LeRobot v0.7.0（从 GitHub 装）+ mujoco。第一次要下载 1–3 GB（主要是 PyTorch），约 5–15 分钟
#    UV_TORCH_BACKEND=auto：有 NVIDIA 显卡就装对应 CUDA 版 PyTorch（约 2.5 GB），没有就装 CPU 版
#    想用 PyPI 镜像里的 PyTorch（不走 download.pytorch.org）：先 $env:UV_TORCH_BACKEND="none" 再装
Step "安装平台、LeRobot v0.7.0、MuJoCo、SmolVLA（第一次较慢，主要在下载 PyTorch）"
if (-not (Test-Path Env:UV_TORCH_BACKEND)) { $env:UV_TORCH_BACKEND = "auto" }
elseif ($env:UV_TORCH_BACKEND -eq "none") { Remove-Item Env:UV_TORCH_BACKEND }
if (-not $env:UV_HTTP_TIMEOUT) { $env:UV_HTTP_TIMEOUT = "300" }
uv pip install --python $Py -e ".[full]"
if ($LASTEXITCODE -ne 0) { Fail "装包失败。网络问题的话设镜像后重跑，见 README「常见问题」。" }

Step "安装逆运动学 placo（可选：控制台「末端点动」要用）"
uv pip install --python $Py -e ".[full,kinematics]"
if ($LASTEXITCODE -ne 0) { Write-Host "[提示] placo 没装上，跳过。只影响「末端点动」，其它功能照常。" -ForegroundColor Yellow }

# 4) Windows 计时精度：Python 启动时把系统计时器调到 1 ms（默认约 15.6 ms），控制循环更稳
$site = & $Py -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
$sc = @'
# Python 启动时由 site 模块自动导入。把本进程的 Windows 计时器精度从约 15.6 ms 调到 1 ms。
import sys

if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass
'@
Set-Content -Path (Join-Path $site "sitecustomize.py") -Value $sc -Encoding UTF8

# 5) 自检：关键包能导入、后端能加载、仿真场景能跑
Step "自检"
$env:PYTHONIOENCODING = "utf-8"
& $Py -c "import sys, lerobot, torch, fastapi, mujoco, lelab.server; print('Python', sys.version.split()[0], '| lerobot', lerobot.__version__, '| torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| mujoco', mujoco.__version__)"
if ($LASTEXITCODE -ne 0) { Fail "自检没过，把上面的报错发给项目作者。" }
$simOut = Join-Path $Venv "sim_check"
$simLog = Join-Path $Venv "sim_check.log"
& $Py -m lelab.sim.check --out $simOut *> $simLog
if ($LASTEXITCODE -eq 0) {
    Write-Host "MuJoCo 仿真自检：全部通过"
} else {
    Write-Host "[提示] MuJoCo 仿真自检没全过（详情：$simLog）。模拟臂和其它功能不受影响。" -ForegroundColor Yellow
    Get-Content $simLog -Tail 3
}

Write-Host ""
Write-Host "装好了。启动：双击 start.bat（或在 PowerShell 里 .\start.bat）" -ForegroundColor Green
Write-Host "浏览器会自动打开 http://localhost:8000 。没有机械臂就照首页流程图「模拟臂演练」走一遍。"
exit 0
