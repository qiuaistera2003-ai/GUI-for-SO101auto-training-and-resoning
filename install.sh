#!/usr/bin/env bash
# 一键安装（macOS / Linux）：在仓库里建一个独立的 Python 3.12 环境 .venv，装上平台和 LeRobot v0.7.0 + MuJoCo 仿真。
#
#   ./install.sh            # 第一次安装；再跑一次就是更新（拉了新代码后用）
#
# 不改系统 Python，不碰你已有的 conda / venv：所有东西都在本目录的 .venv 里，删掉 .venv 就卸干净了。
# 网络慢（例如国内）时可以先设镜像，见 README「常见问题」：
#   UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple ./install.sh
set -euo pipefail

cd "$(dirname "$0")"
REPO_DIR="$(pwd)"
VENV="$REPO_DIR/.venv"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
fail() { printf '\n\033[1;31m[安装失败] %s\033[0m\n' "$*" >&2; exit 1; }

if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "x86_64" ] && [ "$(sysctl -in sysctl.proc_translated 2>/dev/null)" != "1" ]; then
  fail "这是 Intel 芯片的 Mac：LeRobot v0.7.0 要的 PyTorch（≥ 2.7）没有 Intel Mac 版，装不了。请换 Apple 芯片的 Mac、Windows 或 Linux。"
fi
if [ "$(uname -s)" = "Darwin" ] && [ "$(sysctl -in sysctl.proc_translated 2>/dev/null)" = "1" ]; then
  fail "终端在 Rosetta（x86 模拟）下运行，会装成 Intel 版。请用原生终端（不勾选「使用 Rosetta 打开」）再运行。"
fi

case "$REPO_DIR" in
  *" "*) fail "仓库路径里有空格：$REPO_DIR。请把仓库放到不带空格的路径下再装。" ;;
esac

command -v git >/dev/null 2>&1 || fail "没找到 git。LeRobot 要从 GitHub 装：macOS 上运行 xcode-select --install，Linux 上用包管理器装 git。"

# 1) uv：一个很快的 Python 包管理器，还能自己下载 Python 3.12，所以不要求你事先装好 Python
if ! command -v uv >/dev/null 2>&1; then
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  step "安装 uv（装到 ~/.local/bin，只这一个文件）"
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | sh
  else
    fail "需要 curl 或 wget 来下载 uv。macOS 自带 curl；Linux 上先装 curl。"
  fi
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null 2>&1 || fail "uv 没装上。可以手动装：https://docs.astral.sh/uv/getting-started/installation/"
fi
echo "uv $(uv --version | awk '{print $2}')"

# 2) Python 3.12 环境（LeRobot v0.7.0 要求 ≥ 3.12；固定 3.12，避免新版 Python 还没有现成的安装包）
if [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>/dev/null; then
  step "复用已有环境 .venv"
else
  step "创建 Python 3.12 环境 .venv（没有 3.12 的话 uv 会自动下载一份，约 30 MB）"
  rm -rf "$VENV"
  uv venv --python 3.12 "$VENV"
fi

# 3) 平台本身 + LeRobot v0.7.0（从 GitHub 装）+ mujoco。第一次要下载 1–3 GB（主要是 PyTorch），约 5–15 分钟
#    UV_TORCH_BACKEND=auto：Linux 上有 NVIDIA 显卡就装 CUDA 版 PyTorch，没有就装 CPU 版（小得多）；macOS 上不起作用
step "安装平台、LeRobot v0.7.0、MuJoCo、SmolVLA（第一次较慢，主要在下载 PyTorch）"
#    想用 PyPI 镜像里的 PyTorch（不走 download.pytorch.org）就设成空：UV_TORCH_BACKEND= ./install.sh
if [ -z "${UV_TORCH_BACKEND+x}" ]; then
  export UV_TORCH_BACKEND=auto
elif [ -z "$UV_TORCH_BACKEND" ]; then
  unset UV_TORCH_BACKEND
fi
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
uv pip install --python "$VENV/bin/python" -e ".[full]" || fail "装包失败。网络问题的话设镜像后重跑，见 README「常见问题」。"

step "安装逆运动学 placo（可选：控制台「末端点动」要用）"
if ! uv pip install --python "$VENV/bin/python" -e ".[full,kinematics]"; then
  echo "[提示] placo 没装上，跳过。只影响「末端点动」，其它功能照常。"
fi

# 4) 自检：关键包能导入、后端能加载、仿真场景能跑
step "自检"
"$VENV/bin/python" - <<'PY' || fail "自检没过，把上面的报错发给项目作者。"
import sys
import lerobot, torch, fastapi, mujoco
import lelab.server  # 加载整个后端
print(f"Python {sys.version.split()[0]} | lerobot {lerobot.__version__} | torch {torch.__version__} | mujoco {mujoco.__version__}")
PY
SIM_OUT="$VENV/sim_check"
if "$VENV/bin/python" -m lelab.sim.check --out "$SIM_OUT" >"$VENV/sim_check.log" 2>&1; then
  echo "MuJoCo 仿真自检：全部通过"
else
  # 常见于没有显示器的 Linux 服务器（缺 OpenGL）：只影响仿真画面，模拟臂和其它功能照常
  echo "[提示] MuJoCo 仿真自检没全过（详情：$VENV/sim_check.log）。模拟臂和其它功能不受影响。"
  tail -n 3 "$VENV/sim_check.log" || true
fi

printf '\n\033[1;32m装好了。\033[0m 启动：\n\n    ./start.sh\n\n浏览器会自动打开 http://localhost:8000 。没有机械臂就照首页流程图「模拟臂演练」走一遍。\n'
