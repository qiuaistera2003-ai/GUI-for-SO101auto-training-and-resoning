"""仿真场景：SO-101 + 桌面 + 方块 + 目标区 + 相机。

场景 XML 在这里用代码拼出来（相机朝向用 look_at 算，比手写四元数不容易错），
机器人本体是 assets/so101.xml（MuJoCo Menagerie 原文件，没改）。

坐标（和 M2 末端点动一致，都是 base_link 坐标）：
  原点 = 从臂底座中心，桌面 z = 0；+x = 臂伸出的方向（前）；+y = 站在臂后面看的左边；+z = 上。

网格文件：从 lelab/sim/assets/meshes（5 个夹爪 / 相机支架网格）和前端里已有的
frontend/public/so-101-urdf/meshes（其余 13 个，和 Menagerie 的逐字节相同）里找，不重复存一份。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

ASSETS_DIR = Path(__file__).parent / "assets"
ROBOT_XML = ASSETS_DIR / "so101.xml"

# 相机名 → 场景里的相机。"wrist" 是 Menagerie 自带的 wrist_cam
CAMERA_ALIASES = {"wrist": "wrist_cam"}


@dataclass
class CameraDef:
    name: str
    pos: tuple[float, float, float]
    target: tuple[float, float, float]
    fovy: float = 55.0
    label: str = ""


@dataclass
class SceneDef:
    name: str
    title: str
    description: str
    task: str  # 给策略的任务描述（推理中心的 task 默认值）
    cube: bool = True
    cameras: list[CameraDef] = field(default_factory=list)


# 方块出生区（左侧）和目标区（右侧）。从 HOME 姿态（末端约在 x=0.29, z=0.09）够得着
CUBE_HALF = 0.015  # 3 cm 方块
CUBE_SPAWN_X = (0.17, 0.27)
CUBE_SPAWN_Y = (0.03, 0.12)
TARGET_CENTER = (0.21, -0.13)
TARGET_RADIUS = 0.045

_DEFAULT_CAMERAS = [
    # 正对着臂（站在桌子对面往回看），和常见的 SO-101 "front" 相机位置差不多
    CameraDef("front", pos=(0.62, 0.0, 0.32), target=(0.18, 0.0, 0.03), fovy=55.0, label="正面"),
    # 正上方往下看
    CameraDef("top", pos=(0.22, 0.0, 0.75), target=(0.22, 0.0, 0.0), fovy=50.0, label="俯视"),
    # 给人看的斜侧 45° 视角（控制台默认）
    CameraDef("overview", pos=(0.55, 0.45, 0.38), target=(0.15, -0.02, 0.05), fovy=50.0, label="总览"),
]

SCENES: dict[str, SceneDef] = {
    "cube_pick": SceneDef(
        name="cube_pick",
        title="抓方块放进目标区",
        description="桌上一个 3 cm 红色方块（左侧随机位置），把它放进右侧的绿色圆圈里就算成功",
        task="把红色方块放进绿色圆圈",
        cube=True,
        cameras=list(_DEFAULT_CAMERAS),
    ),
    "empty": SceneDef(
        name="empty",
        title="空桌面",
        description="只有桌面和臂：试遥操作、点动、急停、看门狗",
        task="",
        cube=False,
        cameras=list(_DEFAULT_CAMERAS),
    ),
}


def list_scenes() -> list[dict]:
    return [
        {
            "name": s.name,
            "title": s.title,
            "description": s.description,
            "task": s.task,
            "cameras": [c.name for c in s.cameras] + ["wrist"],
        }
        for s in SCENES.values()
    ]


def get_scene(name: str) -> SceneDef:
    if name not in SCENES:
        raise ValueError(f"没有名为 {name!r} 的仿真场景（可选：{', '.join(SCENES)}）")
    return SCENES[name]


def look_at_xyaxes(pos, target, up=(0.0, 0.0, 1.0)) -> tuple[float, ...]:
    """MuJoCo 相机沿自身 -z 看，x 轴朝画面右、y 轴朝画面上。返回 xyaxes 的 6 个数。"""

    def sub(a, b):
        return [a[i] - b[i] for i in range(3)]

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    def norm(a):
        n = math.sqrt(sum(v * v for v in a)) or 1.0
        return [v / n for v in a]

    fwd = norm(sub(target, pos))
    if abs(sum(fwd[i] * up[i] for i in range(3))) > 0.999:  # 正上方往下看：换一个 up
        up = (1.0, 0.0, 0.0)
    x = norm(cross(fwd, up))
    y = norm(cross(x, fwd))
    return tuple(round(v, 6) for v in (*x, *y))


def _fmt(v) -> str:
    return " ".join(f"{x:g}" for x in v)


def scene_xml(scene: SceneDef) -> str:
    cams = []
    for c in scene.cameras:
        cams.append(
            f'<camera name="{c.name}" mode="fixed" pos="{_fmt(c.pos)}" '
            f'xyaxes="{_fmt(look_at_xyaxes(c.pos, c.target))}" fovy="{c.fovy:g}"/>'
        )
    cube = ""
    if scene.cube:
        h = CUBE_HALF
        cube = f"""
    <body name="cube" pos="0.22 0.07 {h}">
      <freejoint name="cube_free"/>
      <geom name="cube" type="box" size="{h} {h} {h}" mass="0.02" rgba="0.85 0.15 0.12 1"
        condim="3" friction="1 0.03 0.003" solref="0.01 1" contype="2" conaffinity="1"/>
    </body>
    <geom name="target_zone" type="cylinder" size="{TARGET_RADIUS} 0.0006"
      pos="{TARGET_CENTER[0]} {TARGET_CENTER[1]} 0.0006" rgba="0.2 0.75 0.35 0.55" contype="0" conaffinity="0"/>
    <site name="target_center" pos="{TARGET_CENTER[0]} {TARGET_CENTER[1]} 0.001" size="0.004" rgba="0.1 0.5 0.2 1"/>"""
    return f"""<mujoco model="lelab_so101_{scene.name}">
  <include file="so101.xml"/>
  <statistic center="0.2 0 0.1" extent="0.6"/>
  <visual>
    <headlight diffuse="0.4 0.4 0.4" ambient="0.25 0.25 0.25" specular="0 0 0"/>
    <global azimuth="150" elevation="-25" offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.75 0.8 0.86" rgb2="0.35 0.38 0.42" width="512" height="3072"/>
    <texture type="2d" name="tabletop" builtin="checker" mark="edge" rgb1="0.66 0.6 0.52" rgb2="0.62 0.56 0.48"
      markrgb="0.6 0.55 0.48" width="300" height="300"/>
    <material name="tabletop" texture="tabletop" texuniform="true" texrepeat="8 8" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.3 0.4 1.2" dir="-0.2 -0.3 -1" directional="false" castshadow="true" diffuse="0.45 0.45 0.45"/>
    <light name="fill" pos="0 0 2" dir="0 0 -1" directional="true" castshadow="false" diffuse="0.2 0.2 0.2"/>
    <geom name="table" type="plane" size="0.6 0.6 0.02" pos="0.15 0 0" material="tabletop"/>
    {"".join(cams)}{cube}
  </worldbody>
</mujoco>
"""


def _mesh_dirs() -> list[Path]:
    """网格文件可能在的地方：自带的 5 个 + 前端里的 13 个（源码仓库 / 打包后的 wheel）。"""
    dirs = [ASSETS_DIR / "meshes"]
    repo = Path(__file__).resolve().parents[2]
    dirs += [
        repo / "frontend" / "public" / "so-101-urdf" / "meshes",
        repo / "frontend" / "dist" / "so-101-urdf" / "meshes",
    ]
    try:
        import importlib.util

        spec = importlib.util.find_spec("frontend")
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                dirs.append(Path(loc) / "dist" / "so-101-urdf" / "meshes")
    except Exception:  # pragma: no cover
        pass
    return dirs


def robot_mesh_files() -> list[str]:
    text = ROBOT_XML.read_text(encoding="utf-8")
    return sorted(set(re.findall(r'<mesh[^>]*file="([^"]+)"', text)))


def load_assets() -> dict[str, bytes]:
    """MuJoCo 的虚拟文件表：so101.xml + 全部网格（MuJoCo 按文件名查，不管 meshdir）。"""
    assets: dict[str, bytes] = {"so101.xml": ROBOT_XML.read_bytes()}
    missing = []
    dirs = _mesh_dirs()
    for fname in robot_mesh_files():
        for d in dirs:
            p = d / fname
            if p.is_file():
                data = p.read_bytes()
                assets[fname] = data
                break
        else:
            missing.append(fname)
    if missing:
        raise FileNotFoundError(
            "找不到 SO-101 网格文件："
            + ", ".join(missing)
            + "。它们应该在 lelab/sim/assets/meshes 或 frontend/public/so-101-urdf/meshes 里"
        )
    return assets
