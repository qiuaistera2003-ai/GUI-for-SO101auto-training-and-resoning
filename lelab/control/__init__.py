"""SO101 一键操作平台 · M1 平台骨架。

这个包把"按钮"安全地接到机械臂上，结构是：

    浏览器 ──REST/WS──► api.py ──► manager.py（会话管理器，服务器进程里）
                                      │  JSON 行 + 本地 TCP
                                      ▼
                                  process.py（控制进程，独占硬件）
                                      │
                       state.py（状态机） safety.py（下发前守卫）
                       modes.py（控制模式注册表） hardware.py（真机 / 模拟臂）

后续模块怎么接：
- M2 主从臂操控：在 modes.py 里注册新模式（只动从臂、只动主臂、反向镜像、回安全位……）。
- M3 推理中心：注册 "policy" 类模式，在 step() 里出动作，往 ctx.telemetry_extra 填延迟、队列深度。
- M4 接管续训：把 DAgger 的暂停 / 纠正映射到 state.py 的 PAUSED 与 "correction" 模式。
"""

# M2：主从臂分别操控的模式（只动从臂 / 只动主臂 / 反向镜像 / 冻结 / 回安全位），导入即注册
# M4 接管续训：登记 "hil" 模式（DAgger：自主 ⇄ 暂停对齐 ⇄ 人工纠正，纠正段录成带 intervention 列的数据集）
from ..hil import mode as _m4_hil_mode  # noqa: E402,F401

# M3 推理中心：登记 "policy" 模式和它的等价命令（只做注册，torch / lerobot 在进入推理时才加载）
from ..inference import mode as _m3_policy_mode  # noqa: E402,F401
from . import m2_modes as _m2_modes  # noqa: E402, F401
