"""lelab_demo 的处理器工厂（LeRobot 约定：processor_xxx.py 里的 make_xxx_pre_post_processors）。"""

from __future__ import annotations

from lerobot.processor import make_default_pre_post_processors

from .configuration_lelab_demo import LelabDemoConfig


def make_lelab_demo_pre_post_processors(config: LelabDemoConfig, dataset_stats=None, **kwargs):
    return make_default_pre_post_processors(config, dataset_stats, normalizer_device=config.device)
