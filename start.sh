#!/usr/bin/env bash
# 一键启动（macOS / Linux）：启动平台，浏览器自动打开 http://localhost:8000 。Ctrl+C 停止。
#
#   ./start.sh                       # 只在本机访问
#   ./start.sh --no-open             # 不自动开浏览器
#   ./start.sh --host 100.x.y.z      # 让别的电脑（例如经 Tailscale）访问；能打开页面的人就能动机械臂，别用 0.0.0.0
#   ./start.sh --stop                # 上次没关干净、8000 端口被占时用
set -euo pipefail

cd "$(dirname "$0")"
PY="$(pwd)/.venv/bin/python"

if [ ! -x "$PY" ]; then
  echo "还没安装：先运行 ./install.sh" >&2
  exit 1
fi

exec "$PY" -m lelab.scripts.lelab "$@"
