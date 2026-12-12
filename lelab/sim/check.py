"""仿真自检：不启动平台，确认 mujoco 装好、场景能加载、物理能跑、相机能出图。

    python -m lelab.sim.check                 # 默认场景 cube_pick，图存到 ./lelab_sim_check/
    python -m lelab.sim.check --scene empty --out D:/tmp/simcheck

成功时最后一行是 "全部通过"；任何一步失败都会说清楚是哪一步、为什么。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MuJoCo 仿真自检")
    ap.add_argument("--scene", default="cube_pick")
    ap.add_argument("--out", default="lelab_sim_check")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    a = ap.parse_args(argv)

    from . import INSTALL_HINT, mujoco_version

    ver = mujoco_version()
    if ver is None:
        print(f"[1/4] ✗ {INSTALL_HINT}")
        return 1
    print(
        f"[1/4] ✓ mujoco {ver}（Python {sys.version.split()[0]}，MUJOCO_GL={os.environ.get('MUJOCO_GL', '默认')}）"
    )

    from .world import MujocoWorld

    t = time.perf_counter()
    try:
        world = MujocoWorld(a.scene, seed=0, realtime=False)
    except Exception as e:
        print(f"[2/4] ✗ 场景 {a.scene} 加载失败：{type(e).__name__}: {e}")
        return 1
    m = world.model
    print(
        f"[2/4] ✓ 场景「{world.scene.title}」加载 {1000 * (time.perf_counter() - t):.0f} ms："
        f"{m.nbody} 个刚体、{m.nu} 个电机、相机 {', '.join(world.cameras)}"
    )

    t = time.perf_counter()
    world.set_arm_goal({"shoulder_pan.pos": 20.0, "gripper.pos": 40.0})
    world.step_seconds(2.0)
    dt = time.perf_counter() - t
    q = world.read_arm()
    ok = abs(q["shoulder_pan.pos"] - 20.0) < 2.0
    print(
        f"[3/4] {'✓' if ok else '✗'} 物理 2 秒用了 {1000 * dt:.0f} ms（{2.0 / dt:.0f} 倍实时）；"
        f"底座转到 {q['shoulder_pan.pos']:.1f}°（目标 20°）"
    )
    if not ok:
        return 1

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import cv2
    except ImportError:  # pragma: no cover
        cv2 = None
    for cam in [*world.cameras]:
        t = time.perf_counter()
        try:
            img = world.render(cam, a.width, a.height)
        except Exception as e:
            print(f"[4/4] ✗ 相机 {cam} 渲染失败：{e}")
            print(
                "      物理仿真可以用，只是没有画面。远程桌面 / 没装显卡驱动时常见；Linux 服务器可设 MUJOCO_GL=egl"
            )
            world.close()
            return 1
        ms = 1000 * (time.perf_counter() - t)
        p = out / f"{a.scene}_{cam}.png"
        if cv2 is not None:
            cv2.imwrite(str(p), img[:, :, ::-1])
        print(f"[4/4] ✓ 相机 {cam:9s} {img.shape[1]}x{img.shape[0]}，{ms:.0f} ms → {p}")
    print(f"场景状态：{world.status()}")
    world.close()
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
