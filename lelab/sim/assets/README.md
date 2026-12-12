# SO-101 的 MuJoCo 模型（来源）

| 文件 | 来源 | 改动 |
|---|---|---|
| `so101.xml` | [MuJoCo Menagerie `robotstudio_so101/so101.xml`](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)，提交 `526cc497`（2026-12-03） | 无 |
| `meshes/*.stl`（5 个） | 同上 `assets/`：夹爪碰撞体、相机支架 | 无 |
| `LICENSE-mujoco_menagerie` | 同上目录的 LICENSE（Apache-2.0） | 无 |

其余 13 个网格（底座、大臂、小臂、舵机……）和仓库前端里已有的 `frontend/public/so-101-urdf/meshes/` 逐字节相同，
加载时直接从那里读（`lelab/sim/scenes.py` 的 `load_assets()`），不重复存一份。

Menagerie 的模型源自 TheRobotStudio 官方 [`SO-ARM100/Simulation/SO101/so101_new_calib.xml`](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101)，
零点约定是"新标定"（每个关节的 0 在行程中点），和 LeRobot 0.7 的标定一致；Menagerie 多加了夹爪的碰撞体（能抓东西）和腕部相机。

桌子、方块、目标区、正面 / 俯视 / 总览相机是 `lelab/sim/scenes.py` 里用代码拼的，不在这个目录。
