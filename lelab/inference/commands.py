"""推理的"等价命令"：平台的每个推理按钮背后对应哪条 LeRobot 命令，以及服务器端的 server.yaml。

用处：对照学习；平台出问题时可以脱离平台，在命令行用同样的参数复现。
"""

from __future__ import annotations

import json
import shlex

from .settings import JOINTS, STATE_NAMES, InferenceSettings


def _cameras_arg(s: InferenceSettings) -> str | None:
    cams = [c for c in s.cameras if c.source == "opencv"]
    if not cams:
        return None
    parts = []
    for c in cams:
        idx = c.index_or_path
        idx_s = idx if not str(idx).isdigit() else str(int(idx))
        extra = f", fourcc: {c.fourcc}" if c.fourcc else ""
        parts.append(
            f"{c.name}: {{type: opencv, index_or_path: {idx_s}, width: {c.width}, height: {c.height}, fps: {c.fps}{extra}}}"
        )
    return "{" + ", ".join(parts) + "}"


def rollout_argv(
    s: InferenceSettings, *, fps: int, follower_port: str = "", follower_id: str = ""
) -> list[str]:
    argv = [
        "lerobot-rollout",
        "--strategy.type=base",
        "--robot.type=so101_follower",
        f"--robot.port={follower_port or '<从臂端口>'}",
        f"--robot.id={follower_id or '<从臂标定名>'}",
    ]
    cams = _cameras_arg(s)
    if cams:
        argv.append(f"--robot.cameras={cams}")
    argv += [f"--fps={fps}", f"--task={s.task}"]
    if s.rename_map:
        argv.append(f"--rename_map={json.dumps(s.rename_map)}")
    if s.is_remote:
        r = s.remote
        argv += [
            "--inference.type=remote",
            f"--inference.endpoint={s.effective_endpoint()}",
            f"--inference.deployment={r.deployment}",
            f"--inference.semantics={r.semantics}",
            f"--inference.mode={r.mode}",
            f"--inference.refill_seconds={r.refill_seconds:g}",
            f"--inference.encoding={r.encoding}",
        ]
        if r.mode == "chunk":
            argv.append(f"--inference.chunk_merge={r.chunk_merge}")
            if r.blend_steps > 0:
                comps = ", ".join(f"{j}.pos" for j in JOINTS[:5])
                argv += [
                    f"--inference.blend_steps={r.blend_steps}",
                    f"--inference.blend_weight={r.blend_weight:g}",
                    f"--inference.blend_components=[{comps}]",
                ]
        argv += [
            f"--inference.startup_timeout_s={r.startup_timeout_s:g}",
            f"--inference.action_starvation_grace_s={s.action_starvation_grace_s:g}",
        ]
    else:
        argv += [f"--policy.path={s.checkpoint or '<检查点目录>'}", f"--device={s.resolved_device()}"]
        argv += precision_args(s)
        if s.engine == "sync":
            argv.append("--inference.type=sync")
        else:
            argv += [
                "--inference.type=rtc",
                f"--inference.rtc.enabled={'true' if s.rtc.enabled else 'false'}",
                f"--inference.queue_threshold={s.rtc.queue_threshold}",
            ]
            if s.rtc.enabled:
                argv += [
                    f"--inference.rtc.execution_horizon={s.rtc.execution_horizon}",
                    f"--inference.rtc.max_guidance_weight={s.rtc.max_guidance_weight:g}",
                    f"--inference.rtc.prefix_attention_schedule={s.rtc.prefix_attention_schedule}",
                ]
    argv.append("--return_to_initial_position=false")
    return argv


def precision_args(s: InferenceSettings) -> list[str]:
    """本机推理时精度对应的 lerobot-rollout 参数（远程推理的精度在服务器那边，见 describe）。"""
    plan = s.precision_plan()
    out: list[str] = []
    if plan.dtype:
        out.append(f"--policy.dtype={plan.dtype}")
    if plan.use_amp is not None:
        out.append(f"--policy.use_amp={'true' if plan.use_amp else 'false'}")
    return out


def server_features(s: InferenceSettings) -> list[dict]:
    """服务器要声明的观测特征：关节状态 + 相机（按 rename_map 换成检查点那边的名字）。"""
    feats: list[dict] = [
        {
            "name": "observation.state",
            "shape": [6],
            "dtype": "float32",
            "names": list(STATE_NAMES),
            "semantics": s.remote.semantics,
        }
    ]
    for c in s.cameras:
        local = f"observation.images.{c.name}"
        name = s.rename_map.get(local, local)
        feats.append(
            {
                "name": name,
                "shape": [c.height, c.width, 3],
                "dtype": "uint8",
                "kind": "rgb",
                "semantics": f"rgb-{name.rsplit('.', 1)[-1]}-v1",
            }
        )
    return feats


def server_config(
    s: InferenceSettings, *, fps: int, checkpoint: str | None = None, listen_port: int | None = None
) -> dict:
    """lerobot-policy-server 的配置（和官方 examples/remote_inference/server.yaml 同结构）。"""
    modes = ["chunk"]
    rtc = {"enabled": False}
    if s.remote.mode == "rtc_guided":
        modes = ["rtc_guided"]
        rtc = {
            "enabled": True,
            "mode": "guided",
            "execution_horizon": s.rtc.execution_horizon,
            "max_guidance_weight": s.rtc.max_guidance_weight,
            "prefix_attention_schedule": s.rtc.prefix_attention_schedule,
        }
    execution: dict = {
        "supported_modes": modes,
        "action_fps": float(fps),
        "rtc": rtc,
        "action_deadline_s": s.server.action_deadline_s,
        "idle_timeout_s": s.server.idle_timeout_s,
        "warmup_calls": s.server.warmup_calls,
    }
    if s.server.n_action_steps and modes == ["chunk"]:
        execution["n_action_steps"] = s.server.n_action_steps
    port = listen_port or s.server.port
    return {
        "deployment": s.remote.deployment,
        "model": {
            "repo_or_path": checkpoint or s.server.checkpoint or s.checkpoint,
            "device": s.server.device,
        },
        "execution": execution,
        "language": {"enabled": False},
        # 只监听本机回环：本机服务直接连；云端经 SSH 隧道进来，不把端口暴露到公网
        "zenoh": {"mode": "peer", "listen_endpoints": [f"tcp/127.0.0.1:{port}"]},
        "semantics": s.remote.semantics,
        "robot_type": "so101_follower",
        "features": server_features(s),
        "action_feature": {
            "name": "action",
            "shape": [6],
            "dtype": "float32",
            "names": list(STATE_NAMES),
            "semantics": s.remote.semantics,
        },
        "log_level": "INFO",
    }


def to_yaml(d: dict) -> str:
    """不依赖 PyYAML 的简单 YAML（JSON 是合法的 YAML 1.2，嵌套用 flow 风格更不容易写错）。"""
    lines: list[str] = ["# 由 SO101 平台推理中心生成；字段含义见 LeRobot docs/source/remote_inference.mdx"]
    for k, v in d.items():
        lines.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def shell(argv: list[str]) -> str:
    return " ".join(shlex.quote(a) for a in argv)


def describe(s: InferenceSettings, *, fps: int, follower_port: str = "", follower_id: str = "") -> dict:
    client = rollout_argv(s, fps=fps, follower_port=follower_port, follower_id=follower_id)
    out: dict = {"client_argv": client, "client_shell": shell(client), "notes": []}
    notes = out["notes"]
    plan = s.precision_plan()
    out["precision"] = plan.to_dict()
    if s.is_remote:
        cfg = server_config(s, fps=fps)
        out["server_yaml"] = to_yaml(cfg)
        out["server_shell"] = "lerobot-policy-server --config_path=server.yaml"
        if s.checkpoint and "lelab-demo" in (cfg["model"]["repo_or_path"] or ""):
            notes.append(
                "演示模型 lelab_demo 不是 LeRobot 自带的策略：服务器端要先 import lelab.inference.demo，"
                "所以用 python -m lelab.inference.serve --config_path=server.yaml 代替 lerobot-policy-server。"
            )
        if s.location != "lan" and plan.dtype:
            out["server_shell"] = (
                f"LELAB_POLICY_DTYPE={plan.dtype} python -m lelab.inference.serve --config_path=server.yaml"
            )
            notes.append(
                "LeRobot 0.7 的 server.yaml 没有精度这一项，lerobot-policy-server 总是按检查点保存的精度加载。"
                f"平台在服务器读完检查点配置后把 policy.dtype 改成 {plan.dtype}（lelab/inference/server_precision.py），"
                "所以要用 python -m lelab.inference.serve 并带上环境变量 LELAB_POLICY_DTYPE"
                "（Windows 命令行先 set LELAB_POLICY_DTYPE=" + plan.dtype + "）。"
            )
        if s.location == "cloud":
            ssh = s.ssh
            key = f" -i {shlex.quote(ssh.key_path)}" if ssh.key_path else ""
            out["tunnel_shell"] = (
                f"ssh -N{key} -p {ssh.port} -L 127.0.0.1:{ssh.local_port}:127.0.0.1:{s.server.port} "
                f"{ssh.user}@{ssh.host or '<云端主机>'}"
            )
    notes.append(
        "平台在下发前多一层安全守卫（关节限位 + 每帧限速）和看门狗（浏览器心跳），命令行里没有。"
        "命令行里急停只能 Ctrl+C。"
    )
    if plan.warning:
        notes.append(f"精度：{plan.warning}")
    notes.append("平台推理固定 interpolation_multiplier=1（控制循环频率 = 档案 fps）。")
    return out
