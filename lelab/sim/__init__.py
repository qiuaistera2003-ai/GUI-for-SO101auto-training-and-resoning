"""MuJoCo 物理仿真后端（可选）：把平台里的"模拟臂"换成 MuJoCo 里的 SO-101。

- 机器人模型：MuJoCo Menagerie 的 ``robotstudio_so101``（Apache-2.0，见 assets/README.md），
  零点约定和 LeRobot 新标定一致（标定中点为 0），所以 LeRobot 读数（度）直接换成弧度就是关节角。
- 场景：桌面 + 方块 + 目标区 + 正面 / 俯视 / 腕部相机（scenes.py），可以重置、自动判成功。
- 只多一个依赖 ``mujoco``（``pip install mujoco``，Windows / macOS / Linux 都有现成安装包，不需要 GPU）。
  没装的时候平台其它功能照常，只有连接 mujoco 档案时会提示安装。

快速自检（不需要启动平台）::

    python -m lelab.sim.check            # 加载场景、跑 2 秒物理、每个相机渲染一张图
    python -m lelab.sim.view             # MuJoCo 自带的交互窗口（macOS 上用 mjpython 运行）
"""

from __future__ import annotations

import os
import sys

INSTALL_HINT = "没有安装 mujoco：在要跑平台的环境里执行  pip install mujoco  （约 10 MB，不需要 GPU）"


def _default_gl_backend() -> None:
    """离屏渲染用哪个 OpenGL 后端。必须在第一次 import mujoco 之前设置。

    - macOS：mujoco 自己默认用 CGL（不需要窗口，任何线程都能用），不用管；
    - Linux 没有显示器（服务器、容器）：用 EGL；
    - Windows：GLFW 隐藏窗口（mujoco 默认）。
    """
    if "MUJOCO_GL" in os.environ:
        return
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ["MUJOCO_GL"] = "egl"
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def mujoco_available() -> bool:
    try:
        require_mujoco()
        return True
    except ImportError:
        return False


def require_mujoco():
    _default_gl_backend()
    try:
        import mujoco
    except ImportError as e:
        raise ImportError(INSTALL_HINT) from e
    return mujoco


def mujoco_version() -> str | None:
    try:
        return require_mujoco().__version__
    except ImportError:
        return None
