"""用 MuJoCo 自带的交互窗口看仿真场景（不需要启动平台）。

    python -m lelab.sim.view                  # Windows / Linux
    mjpython -m lelab.sim.view                # macOS 必须用 mjpython（装 mujoco 时自带）

窗口里可以：鼠标转视角；双击选中物体后 Ctrl + 右键拖动推它；右侧 Control 面板拖滑块直接动关节
（滑块单位是弧度）；Backspace 重置。机械臂按位置伺服保持在起始姿态。
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MuJoCo 交互窗口")
    ap.add_argument("--scene", default="cube_pick")
    a = ap.parse_args(argv)

    from . import require_mujoco
    from .world import MujocoWorld

    require_mujoco()
    import mujoco.viewer

    world = MujocoWorld(a.scene, realtime=False)
    mujoco.viewer.launch(world.model, world.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
