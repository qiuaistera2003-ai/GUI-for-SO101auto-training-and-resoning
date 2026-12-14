"""本机推理服务：python -m lelab.inference.serve --config_path=server.yaml [其他 lerobot-policy-server 参数]

就是 LeRobot 的 lerobot-policy-server，只多做两件事：
- 先 import 演示策略插件（lelab_demo），这样演示检查点也能被服务器加载；
- 环境变量 LELAB_POLICY_DTYPE=bfloat16 / float32 时按这个精度加载模型（见 server_precision.py，
  LeRobot 的 server.yaml 没有精度这一项）。
不设精度时，真实模型（ACT / SmolVLA / π0.5）和直接跑 lerobot-policy-server 完全一样。
"""

from __future__ import annotations


def main() -> None:
    import lelab.inference.demo  # noqa: F401 - 注册 lelab_demo
    from lelab.inference.server_precision import install
    from lerobot.scripts.lerobot_policy_server import main as server_main

    install()

    server_main()


if __name__ == "__main__":
    main()
