"""精度开关（auto / fp32 / half）：规则表、训练和推理的参数、LeRobot 能不能解析、推理服务器的加载补丁。

需要 torch + LeRobot（只建配置、不加载大模型权重）。
"""

# No `from __future__ import annotations`: parser.wrap reads the config class off the annotation.
import sys

import pytest
import torch

import lerobot.scripts.lerobot_train  # noqa: F401  registers the policy configs, as the CLI does
from lelab.precision import WEIGHT_DTYPE_POLICIES, inference_plan, supports_weight_dtype, training_plan
from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig


@parser.wrap()
def _parse_training(cfg: TrainPipelineConfig) -> TrainPipelineConfig:
    return cfg


def _declares_dtype(cls) -> bool:
    f = cls.__dataclass_fields__.get("dtype")
    return f is not None and f.default is not None


def test_weight_dtype_table_matches_installed_lerobot():
    """表里的策略 = 配置类自己声明了 dtype 的策略。LeRobot 升级后这里会提醒更新表。"""
    from lelab.inference.server_precision import _declares_dtype as server_rule

    known = PreTrainedConfig.get_known_choices()
    declared = {name for name, cls in known.items() if _declares_dtype(cls)}
    assert declared == set(WEIGHT_DTYPE_POLICIES)
    for name in ("act", "diffusion", "smolvla"):
        assert not supports_weight_dtype(name)
        assert not server_rule(known[name]())
    for name in ("pi0", "pi05", "groot"):
        assert supports_weight_dtype(name)


# ------------------------------------------------------------------ 规则
def test_training_plan():
    assert training_plan("pi05", "auto", device="cuda", is_cloud=False).method == "checkpoint"
    p = training_plan("pi05", "half", device="cuda", is_cloud=False)
    assert (p.dtype, p.use_amp, p.mixed_precision, p.warning) == ("bfloat16", False, None, None)
    assert training_plan("pi05", "fp32", device="cuda", is_cloud=False).dtype == "float32"
    assert training_plan("pi05", "half", device="cpu", is_cloud=False).warning  # CPU 上 bf16 不会更快
    p = training_plan("act", "half", device="cuda", is_cloud=False)
    assert (p.method, p.dtype, p.use_amp, p.mixed_precision) == ("amp", None, True, "fp16")
    assert training_plan("act", "half", device=None, is_cloud=True).mixed_precision == "fp16"
    p = training_plan("act", "half", device="mps", is_cloud=False)
    assert p.method == "none" and p.use_amp is False and p.mixed_precision is None and "NVIDIA" in p.warning
    with pytest.raises(ValueError):
        training_plan("act", "int8", device="cuda", is_cloud=False)


def test_inference_plan():
    assert inference_plan("pi05", "auto", location="local").method == "checkpoint"
    p = inference_plan("pi05", "half", location="local", engine="rtc", device="cuda")
    assert (p.method, p.dtype, p.warning) == ("weights", "bfloat16", None)
    assert inference_plan("pi05", "half", location="cloud", device="cuda").dtype == "bfloat16"
    # ACT：只有同步 + CUDA 才有 AMP
    p = inference_plan("act", "half", location="local", engine="sync", device="cuda")
    assert (p.method, p.use_amp) == ("amp", True)
    p = inference_plan("act", "half", location="local", engine="rtc", device="cuda")
    assert p.method == "none" and p.use_amp is False and "同步" in p.warning
    p = inference_plan("act", "half", location="local", engine="sync", device="cpu")
    assert p.method == "none" and "cpu" in p.warning
    # 推理服务器不做 AMP
    p = inference_plan("act", "half", location="local_server", device="cuda")
    assert p.method == "none" and "lerobot-policy-server" in p.warning
    # 云端检查点本机读不到类型：交给服务器加载时决定
    p = inference_plan(None, "half", location="cloud", device="cuda")
    assert (p.method, p.dtype) == ("server", "bfloat16")
    # 局域网服务器不是平台启动的
    p = inference_plan("pi05", "half", location="lan")
    assert p.method == "none" and p.dtype is None and p.warning


# ------------------------------------------------------------------ 训练命令
def _train_cmd(**kw):
    from lelab.train import TrainingRequest, build_training_command

    return build_training_command(TrainingRequest(dataset_repo_id="me/ds", **kw), "/tmp/out")


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def test_training_command_flags():
    cmd = _train_cmd(policy_type="pi05", policy_device="cuda", policy_precision="half")
    assert _flag(cmd, "--policy.dtype") == "bfloat16"
    assert _flag(cmd, "--policy.use_amp") == "false"
    assert "--accelerator.mixed_precision" not in cmd

    cmd = _train_cmd(policy_type="act", policy_device="cuda", policy_precision="half")
    assert "--policy.dtype" not in cmd
    assert _flag(cmd, "--policy.use_amp") == "true"
    assert _flag(cmd, "--accelerator.mixed_precision") == "fp16"

    cmd = _train_cmd(policy_type="act", policy_device="cpu", policy_precision="half")
    assert _flag(cmd, "--policy.use_amp") == "false" and "--accelerator.mixed_precision" not in cmd

    # 给了 policy_precision 就不再看 policy_use_amp
    cmd = _train_cmd(policy_type="act", policy_device="cuda", policy_precision="fp32", policy_use_amp=True)
    assert _flag(cmd, "--policy.use_amp") == "false" and "--accelerator.mixed_precision" not in cmd

    # auto：什么都不加
    cmd = _train_cmd(policy_type="pi05", policy_device="cuda", policy_precision="auto")
    assert "--policy.dtype" not in cmd and _flag(cmd, "--policy.use_amp") == "false"

    # 老请求（没有 policy_precision）行为不变
    cmd = _train_cmd(policy_type="act", policy_device="cuda", policy_use_amp=True)
    assert _flag(cmd, "--policy.use_amp") == "true" and _flag(cmd, "--accelerator.mixed_precision") == "fp16"
    assert "--policy.dtype" not in cmd


@pytest.mark.parametrize(("precision", "want"), [("half", torch.bfloat16), ("fp32", torch.float32)])
def test_pi05_training_argv_parses(monkeypatch, precision, want):
    cmd = _train_cmd(policy_type="pi05", policy_device="cpu", policy_precision=precision)
    monkeypatch.setattr(sys, "argv", ["lerobot-train", *cmd[3:]])
    cfg = _parse_training()
    assert cfg.policy.type == "pi05" and cfg.policy.dtype == want


def test_hil_finetune_carries_precision(tmp_path):
    from lelab.hil.pipeline import build_finetune_request

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"type": "pi05"}', encoding="utf-8")
    req = build_finetune_request(
        checkpoint=str(ckpt),
        dataset_repo_id="me/ds",
        dataset_root=str(tmp_path / "ds"),
        steps=10,
        batch_size=2,
        num_workers=0,
        device="cuda",
        lr=None,
        precision="half",
    )
    assert req.policy_precision == "half" and req.policy_type == "pi05"


# ------------------------------------------------------------------ 推理
def _save_cfg(path, cfg):
    path.mkdir(parents=True)
    cfg._save_pretrained(path)
    return path


@pytest.fixture
def pi05_ckpt(tmp_path):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    cfg = PI05Config(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
    )
    return _save_cfg(tmp_path / "pi05", cfg)


@pytest.fixture
def act_ckpt(tmp_path):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig

    cfg = ACTConfig(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
    )
    return _save_cfg(tmp_path / "act", cfg)


def _inf_settings(ckpt, **kw):
    from lelab.inference.settings import CameraSpec, InferenceSettings

    kw.setdefault("device", "cpu")
    s = InferenceSettings(checkpoint=str(ckpt), cameras=[CameraSpec(name="front")], **kw)
    s.server.device = "cpu"
    return s


def test_rollout_argv_with_precision_parses(monkeypatch, pi05_ckpt):
    import lerobot.scripts.lerobot_rollout as lerobot_rollout
    from lelab.inference import commands

    s = _inf_settings(pi05_ckpt, precision="half")
    argv = commands.rollout_argv(s, fps=30, follower_port="COM5", follower_id="f")
    assert "--policy.dtype=bfloat16" in argv

    parsed = []

    class _StopError(Exception):
        pass

    def stop(cfg, _ev):
        parsed.append(cfg)
        raise _StopError

    monkeypatch.setattr(lerobot_rollout, "build_rollout_context", stop)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(_StopError):
        lerobot_rollout.main()
    assert parsed[0].policy.type == "pi05" and parsed[0].policy.dtype == torch.bfloat16


def test_describe_reports_precision(pi05_ckpt, act_ckpt):
    from lelab.inference import commands

    d = commands.describe(_inf_settings(act_ckpt, precision="half"), fps=30)
    assert d["precision"]["method"] == "none" and any("精度" in n for n in d["notes"])
    assert "--policy.use_amp=false" in d["client_argv"]

    d = commands.describe(_inf_settings(act_ckpt, precision="half", engine="sync", device="cuda"), fps=30)
    assert "--policy.use_amp=true" in d["client_argv"]

    d = commands.describe(_inf_settings(pi05_ckpt, precision="half", location="local_server"), fps=30)
    assert d["server_shell"].startswith("LELAB_POLICY_DTYPE=bfloat16 python -m lelab.inference.serve")

    d = commands.describe(_inf_settings(pi05_ckpt, location="local_server"), fps=30)
    assert d["server_shell"] == "lerobot-policy-server --config_path=server.yaml"


def test_local_build_config_sets_dtype(pi05_ckpt, act_ckpt):
    from lelab.inference.session import InferenceSession

    sess = InferenceSession(
        _inf_settings(pi05_ckpt, precision="half"), fps=30, backend="sim", emit=lambda *_: None
    )
    assert sess._build_config().policy.dtype == torch.bfloat16
    sess = InferenceSession(
        _inf_settings(pi05_ckpt, precision="auto"), fps=30, backend="sim", emit=lambda *_: None
    )
    assert sess._build_config().policy.dtype == torch.float32  # 检查点保存的
    sess = InferenceSession(
        _inf_settings(act_ckpt, precision="half", engine="sync"), fps=30, backend="sim", emit=lambda *_: None
    )
    # CPU 上没有 AMP
    assert sess._build_config().policy.use_amp is False


def test_server_precision_patch(monkeypatch, pi05_ckpt, act_ckpt):
    import lerobot.remote_inference.deployment as deployment
    from lelab.inference import server_precision

    monkeypatch.setattr(deployment, "PreTrainedConfig", deployment.PreTrainedConfig)
    monkeypatch.delenv(server_precision.ENV, raising=False)
    assert server_precision.install() is None  # 不设 = 跟检查点，不打补丁
    assert deployment.PreTrainedConfig is PreTrainedConfig

    monkeypatch.setenv(server_precision.ENV, "bfloat16")
    assert server_precision.install() == "bfloat16"
    assert deployment.PreTrainedConfig.from_pretrained(pi05_ckpt).dtype == torch.bfloat16
    assert deployment.PreTrainedConfig.from_pretrained(act_ckpt).dtype is None  # ACT 没有这个开关
    # 再装一次不会套两层
    server_precision.install("float32")
    assert deployment.PreTrainedConfig.from_pretrained(pi05_ckpt).dtype == torch.float32
    with pytest.raises(ValueError):
        server_precision.install("int9")


def test_inspect_reports_saved_precision(pi05_ckpt, act_ckpt):
    from lelab.inference import checkpoints

    info = checkpoints.inspect(pi05_ckpt)
    assert info["saved_dtype"] == "float32" and info["precision_mode"] == "weights"
    assert checkpoints.inspect(act_ckpt)["precision_mode"] == "amp"


def test_local_server_applies_precision(tmp_path, monkeypatch):
    """本机推理服务：要改参数精度时带着 LELAB_POLICY_DTYPE 启动，服务器进程里的补丁生效并写日志。"""
    pytest.importorskip("msgpack", reason="需要 lerobot[remote]")
    pytest.importorskip("zenoh", reason="需要 eclipse-zenoh")
    import socket
    import time

    from lelab.inference import servers
    from lelab.inference.demo.checkpoint import make_demo_checkpoint
    from lelab.inference.settings import InferenceSettings
    from lelab.precision import PrecisionPlan

    monkeypatch.setenv("LELAB_PLATFORM_INFERENCE_DIR", str(tmp_path / "inference"))
    ckpt = tmp_path / "lelab-demo"
    make_demo_checkpoint(ckpt, cameras={"front": (240, 320)}, latency_ms=20.0, latency_jitter_ms=0.0)
    s = _inf_settings(ckpt, precision="half", location="local_server")
    # 演示策略没有参数精度开关，也不能在服务器上做 AMP：不带环境变量，界面写明不生效
    plan = s.precision_plan()
    assert plan.method == "none" and plan.dtype is None and plan.warning

    # 换成"服务器加载时决定"（云端检查点本机读不到类型时就是这样）：带环境变量启动，补丁在子进程里生效
    monkeypatch.setattr(
        InferenceSettings,
        "precision_plan",
        lambda self, policy_type=None: PrecisionPlan("half", "server", dtype="bfloat16"),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        s.server.port = sock.getsockname()[1]
    try:
        servers.start_local_server(s, fps=30)
        t0 = time.time()
        while servers.local_server.status()["state"] == "starting" and time.time() - t0 < 60:
            time.sleep(0.2)
        st = servers.local_server.status()
        assert st["state"] == "ready", st["logs"][-5:]
        assert st["dtype"] == "bfloat16"
        assert any("LELAB 精度：lelab_demo 没有参数精度开关" in ln for ln in st["logs"]), st["logs"][-8:]
    finally:
        servers.local_server.stop()


def test_ssh_cloud_training_carries_precision():
    """云端（SSH）微调和本机共用 build_training_command：精度参数一样带上，设备默认 cuda。"""
    from lelab.jobs import JobTarget
    from lelab.train import TrainingRequest, build_training_command

    target = JobTarget(runner="ssh_cloud")
    req = TrainingRequest(dataset_repo_id="me/ds", policy_type="pi05", policy_precision="half")
    cmd = build_training_command(req, "/root/run", "python", job_target=target)
    assert _flag(cmd, "--policy.dtype") == "bfloat16"
    req = TrainingRequest(dataset_repo_id="me/ds", policy_type="act", policy_precision="half")
    cmd = build_training_command(req, "/root/run", "python", job_target=target)
    assert _flag(cmd, "--policy.device") == "cuda"
    assert _flag(cmd, "--accelerator.mixed_precision") == "fp16"
