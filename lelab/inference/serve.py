"""本机推理服务：python -m lelab.inference.serve --config_path=server.yaml [其他 lerobot-policy-server 参数]

就是 LeRobot 的 lerobot-policy-server，只多做一件事：先 import 演示策略插件（lelab_demo），
这样演示检查点也能被服务器加载。真实模型（ACT / SmolVLA / π0.5）和直接跑 lerobot-policy-server 完全一样。
"""

from __future__ import annotations


def main() -> None:
    import lelab.inference.demo  # noqa: F401 - 注册 lelab_demo
    from lerobot.scripts.lerobot_policy_server import main as server_main

    server_main()


if __name__ == "__main__":
    main()
