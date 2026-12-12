"""演示策略 lelab_demo：不用下载任何权重，就能把 LeRobot 的同步 / RTC / 远程推理整条链路跑起来。

它是一个"手写的流匹配策略"：动作块的分布是解析写出来的两峰混合（同一段搬运路线，
中途"从上面绕"或"从下面绕"两种走法），去噪用的是这个混合分布的精确速度场，
所以 LeRobot 的 RTC 引导（RTCProcessor）能原样作用在它上面：
- 关掉 RTC 时，相邻两块可能选了不同的绕法，接缝处会跳（RTC 学案第 3 课）；
- 打开 RTC 时，新块被旧块的前缀"拉住"，会沿用同一种绕法（第 4 课）。
推理延迟用 sleep 模拟（可调），用来体会 d、s、H 的关系（第 5 课）。

注册名 "lelab_demo"。import 本包即完成注册（PreTrainedConfig.register_subclass）。
"""

from .configuration_lelab_demo import LelabDemoConfig  # noqa: F401
