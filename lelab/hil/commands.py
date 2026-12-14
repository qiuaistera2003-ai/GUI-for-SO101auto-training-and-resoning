"""M4 的"等价命令"：接管续训每个按钮背后对应的 LeRobot 命令。

- 接管会话 ↔ lerobot-rollout --strategy.type=dagger（键盘：空格 暂停/继续，Tab 开始/结束纠正）
- 合并 ↔ lerobot-edit-dataset remove_feature（去掉 intervention 列）+ merge
- 微调 ↔ lerobot-train --policy.path=<当前模型> --dataset.repo_id=<合并后的数据集>
命令都经过 LeRobot 自己的解析器检查（tests/test_hil_m4.py），flag 改名时测试会失败。
"""

from __future__ import annotations

import os
import shlex

from ..control.profiles import Profile
from ..inference.commands import rollout_argv
from ..inference.settings import load_settings as load_inference_settings
from .store import HilSettings, load_settings


def _id(calibration: str, placeholder: str) -> str:
    return os.path.splitext(calibration)[0] if calibration else placeholder


def dagger_argv_for(
    profile: Profile, inf, hil: HilSettings, *, dataset_repo_id: str = "", dataset_root: str = ""
) -> list[str]:
    f, ld = profile.follower, profile.leader
    argv = rollout_argv(inf, fps=profile.fps, follower_port=f.port, follower_id=_id(f.calibration, ""))
    argv = [a for a in argv if not a.startswith("--strategy.type=") and not a.startswith("--task=")]
    repo = dataset_repo_id or "<你的HF用户名>/rollout_hil_<日期>"
    argv[1:1] = ["--strategy.type=dagger"]
    argv += [
        "--teleop.type=so101_leader",
        f"--teleop.port={(ld.port if ld else '') or '<主臂端口>'}",
        f"--teleop.id={_id(ld.calibration if ld else '', '<主臂标定名>')}",
        f"--strategy.num_episodes={hil.num_episodes}",
        f"--strategy.record_autonomous={'true' if hil.record_mode == 'all' else 'false'}",
        "--strategy.input_device=keyboard",
        f"--dataset.repo_id={repo}",
        f"--dataset.single_task={inf.task or '<任务描述>'}",
        f"--dataset.fps={profile.fps}",
        "--dataset.push_to_hub=false",
    ]
    if dataset_root:
        argv.append(f"--dataset.root={dataset_root}")
    if hil.record_mode == "all":
        # LeRobot 要求全程录制时开流式编码（按视频文件大小自动分条）；平台是按时长分条
        argv.append("--dataset.streaming_encoding=true")
    return argv


def dagger_argv(profile: Profile) -> dict:
    inf = load_inference_settings(profile.name, profile.backend, profile.extensions)
    hil = load_settings(profile.name)
    notes = [
        "键盘：空格 = 暂停 / 继续自主，Tab = 开始 / 结束纠正（只能在暂停时），Esc = 结束。平台里是同名按钮，页面上空格 / Tab 也能按。",
        "LeRobot 的数据集名必须以 rollout_ 开头；平台录的数据集放在 local/ 下，名字不受这个限制。",
        "平台多了：主臂对齐到从臂实测位置、没对齐不许开始纠正、下发前的安全守卫和浏览器心跳看门狗。",
    ]
    if profile.backend in ("sim", "mujoco"):
        notes.insert(0, "这是模拟臂 / 仿真档案：命令里的端口是占位符，只作对照。")
    return {"argv": dagger_argv_for(profile, inf, hil), "notes": notes}


def remove_feature_argv(repo_id: str, root: str, new_repo_id: str, new_root: str) -> list[str]:
    return [
        "lerobot-edit-dataset",
        f"--repo_id={repo_id}",
        f"--root={root}",
        f"--new_repo_id={new_repo_id}",
        f"--new_root={new_root}",
        "--operation.type=remove_feature",
        "--operation.feature_names=[intervention]",
    ]


def merge_argv(repo_ids: list[str], roots: list[str], new_repo_id: str, new_root: str) -> list[str]:
    return [
        "lerobot-edit-dataset",
        f"--new_repo_id={new_repo_id}",
        f"--new_root={new_root}",
        "--operation.type=merge",
        f"--operation.repo_ids=[{', '.join(repo_ids)}]",
        f"--operation.roots=[{', '.join(roots)}]",
    ]


def shell(argv: list[str]) -> str:
    return " ".join(shlex.quote(a) for a in argv)
