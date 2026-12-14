"""云端（SSH）训练：runners/ssh_cloud.py、JobRegistry 的 ssh_cloud 分支、接管续训页的云端微调和部署。

默认用"假 ssh"：把 ssh 命令换成本机 bash，云端脚本原样在本机跑（工作目录在临时目录里），
所以不需要 sshd 也能把上传 → 启动 → 跟日志 → 断线重连 → 平台重启接回 → 停止 → 取回整条链路走一遍。
设了 LELAB_TEST_SSH=user@host:port（密钥登录）就改用真 ssh 连那台机器（它上面要能用本机同一个 python）。

训练用平台的演示策略（7 个参数，CPU 上几十步一秒），需要 torch + LeRobot。
"""

import json
import os
import shlex
import sys
import time
from pathlib import Path

import pytest

from lelab.hil import pipeline, store
from lelab.inference import servers
from lelab.inference.settings import InferenceSettings, SSHSettings, load_settings, save_settings
from lelab.jobs import JobRecord, JobRegistry, JobTarget
from lelab.runners import ssh_cloud
from lelab.train import TrainingRequest, build_training_command

FLAW = [0.0, 0.0, 0.0, 12.0, 0.0, 0.0]
REAL_SSH = os.environ.get("LELAB_TEST_SSH", "")


@pytest.fixture(autouse=True)
def _homes(tmp_path, monkeypatch):
    monkeypatch.setenv("LELAB_PLATFORM_INFERENCE_DIR", str(tmp_path / "inference"))
    monkeypatch.setenv("LELAB_PLATFORM_HIL_DIR", str(tmp_path / "hil"))
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "lerobot"))
    if not REAL_SSH:
        # 假 ssh：`bash -c <远端命令>`，和 ssh user@host <远端命令> 一样交给一个 shell 去解析
        monkeypatch.setattr(servers, "ssh_base", lambda ssh, tty=False: ["bash", "-c"])
    yield


@pytest.fixture
def target_ssh(tmp_path) -> SSHSettings:
    activate = f"export PATH={shlex.quote(str(Path(sys.executable).parent))}:$PATH"
    if REAL_SSH:
        user, _, rest = REAL_SSH.partition("@")
        host, _, port = rest.partition(":")
        return SSHSettings(
            host=host, port=int(port or 22), user=user, activate=activate, workdir=str(tmp_path / "remote")
        )
    return SSHSettings(host="fake-cloud", user="root", activate=activate, workdir=str(tmp_path / "remote"))


@pytest.fixture
def demo(tmp_path):
    from lelab.inference.demo.checkpoint import make_demo_checkpoint

    ckpt = tmp_path / "ckpt" / "lelab-demo-flawed"
    make_demo_checkpoint(
        ckpt, cameras={"front": (240, 320)}, latency_ms=20.0, latency_jitter_ms=0.0, flaw_deg=FLAW
    )
    pipeline.make_demo_dataset("local/demo_base", {"front": (240, 320)}, episodes=2)
    return ckpt


def _req(ckpt: Path, steps: int, save_freq: int) -> TrainingRequest:
    req = pipeline.build_finetune_request(
        checkpoint=str(ckpt),
        dataset_repo_id="local/demo_base",
        dataset_root=None,
        steps=steps,
        batch_size=8,
        num_workers=0,
        device="cpu",
        lr=None,
    )
    req.save_freq = save_freq
    req.log_freq = 10
    return req


def _wait(reg: JobRegistry, job_id: str, cond, timeout: float = 240.0) -> JobRecord:
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = reg.get(job_id)
        if cond(r):
            return r
        time.sleep(0.2)
    raise AssertionError(
        f"等超时：{reg.get(job_id)}\n" + "\n".join(x.message for x in reg.read_persisted_logs(job_id)[-30:])
    )


def _messages(reg: JobRegistry, job_id: str) -> list[str]:
    return [x.message for x in reg.read_persisted_logs(job_id)]


# ------------------------------------------------------------------ 纯函数
def test_build_command_for_ssh_target_runs_on_the_remote():
    req = TrainingRequest(dataset_repo_id="local/x", dataset_root="/r/datasets/local/x", policy_use_amp=True)
    cmd = build_training_command(req, "/r/train/j/run", "python", job_target=JobTarget(runner="ssh_cloud"))
    assert cmd[:3] == ["python", "-m", "lerobot.scripts.lerobot_train"]
    # 本机的设备探测不算数：云端默认 cuda，AMP 走 accelerate 的 fp16
    assert cmd[cmd.index("--policy.device") + 1] == "cuda"
    assert cmd[cmd.index("--accelerator.mixed_precision") + 1] == "fp16"
    assert cmd[cmd.index("--output_dir") + 1] == "/r/train/j/run"
    assert "--job.target" not in cmd
    req.policy_device = "mps"
    cmd = build_training_command(req, "/o", "python", job_target=JobTarget(runner="ssh_cloud"))
    assert cmd[cmd.index("--policy.device") + 1] == "mps"


def test_ssh_target_needs_a_host(tmp_path):
    reg = JobRegistry(tmp_path / "jobs")
    try:
        with pytest.raises(ValueError, match="主机"):
            reg.start(
                TrainingRequest(dataset_repo_id="local/x"), JobTarget(runner="ssh_cloud", ssh=SSHSettings())
            )
    finally:
        reg.shutdown()


def test_helpers():
    assert ssh_cloud.checkpoint_dir_name(20, 40) == "000020"
    assert ssh_cloud.checkpoint_dir_name(5, 12_345_678) == "00000005"
    a = SSHSettings(host="Connect.X.com", port=123, user="root")
    assert ssh_cloud.same_machine(a, SSHSettings(host="connect.x.com", port=123, user="root", workdir="/y"))
    assert not ssh_cloud.same_machine(a, SSHSettings(host="connect.x.com", port=124, user="root"))
    assert not ssh_cloud.same_machine(a, None)
    assert ssh_cloud._home_q("~/lelab") == '"$HOME"/lelab'
    assert ssh_cloud._home_q("/root/a b") == "'/root/a b'"


def test_fingerprint_ignores_contents_but_sees_size_and_names(tmp_path):
    d = tmp_path / "d"
    (d / "sub").mkdir(parents=True)
    (d / "sub" / "a.bin").write_bytes(b"x" * 10)
    fp1, total, n = ssh_cloud.dir_fingerprint(d)
    assert (total, n) == (10, 1)
    (d / ".lelab_fingerprint").write_text("whatever")
    assert ssh_cloud.dir_fingerprint(d)[0] == fp1
    (d / "sub" / "b.bin").write_bytes(b"y")
    assert ssh_cloud.dir_fingerprint(d)[0] != fp1


# ------------------------------------------------------------------ 整条链路
def test_cloud_training_uploads_trains_and_fetches(tmp_path, demo, target_ssh):
    reg = JobRegistry(tmp_path / "jobs")
    try:
        rec = reg.start(_req(demo, 40, 20), JobTarget(runner="ssh_cloud", ssh=target_ssh, fetch_final=True))
        assert rec.runner == "ssh_cloud" and rec.ssh.host == target_ssh.host
        r = _wait(reg, rec.id, lambda r: r.state != "running")
        msgs = _messages(reg, rec.id)
        assert r.state == "done", (r.error_message, msgs[-20:])
        assert r.remote_launched and r.remote_dir.endswith(f"/train/{rec.id}")
        assert r.remote_checkpoints == ["000020", "000040"]
        assert r.metrics.current_step == 40 and r.metrics.current_loss is not None
        assert any("上传数据集 local/demo_base" in m for m in msgs)
        assert any("上传起点模型" in m for m in msgs)

        # 最后一个已自动取回（本机目录，推理直接用），第 20 步还在云端
        ckpts = reg.list_checkpoints(rec.id)
        assert [(c.step, c.source) for c in ckpts] == [(20, "ssh"), (40, "local")]
        assert all(c.remote_path.endswith("/pretrained_model") for c in ckpts)
        assert (Path(ckpts[1].ref) / "model.safetensors").is_file()
        assert ckpts[0].ref == f"ssh:{rec.id}@000020"

        # 云端检查点的策略配置（读云端 config.json）
        summary = reg.get_policy_config_summary(rec.id, 20)
        assert summary["policy_type"] == "lelab_demo"

        # 手动取回第 20 步；推理时 ssh: 引用也走这里
        from lelab import rollout

        reg_mod = sys.modules["lelab.jobs"]
        old = reg_mod.job_registry
        reg_mod.job_registry = reg
        try:
            path = rollout._resolve_policy_path(f"ssh:{rec.id}@000020")
        finally:
            reg_mod.job_registry = old
        assert (Path(path) / "config.json").is_file()
        assert [(c.step, c.source) for c in reg.list_checkpoints(rec.id)] == [(20, "local"), (40, "local")]

        # 第二次用同一份数据集和起点模型：云端已有，跳过上传
        rec2 = reg.start(_req(demo, 10, 10), JobTarget(runner="ssh_cloud", ssh=target_ssh))
        r2 = _wait(reg, rec2.id, lambda r: r.state != "running")
        assert r2.state == "done"
        msgs2 = _messages(reg, rec2.id)
        assert sum("跳过上传" in m for m in msgs2) >= 2, msgs2[:12]
        assert [(c.step, c.source) for c in reg.list_checkpoints(rec2.id)] == [(10, "ssh")]
    finally:
        reg.shutdown()


def test_cloud_training_survives_disconnect_and_restart_then_stops(tmp_path, demo, target_ssh):
    root = tmp_path / "jobs"
    reg = JobRegistry(root)
    rec = reg.start(_req(demo, 200_000, 100_000), JobTarget(runner="ssh_cloud", ssh=target_ssh))
    runner = reg._runners[rec.id]
    _wait(reg, rec.id, lambda r: r.metrics.current_step >= 30)
    # 断线：杀掉本机拉日志的 ssh，训练应当继续，日志接着来
    with runner._child_lock:
        child = runner._child
    ssh_cloud.kill_tree(child, hard=True)
    step_at_drop = reg.get(rec.id).metrics.current_step
    _wait(reg, rec.id, lambda r: r.metrics.current_step >= step_at_drop + 50)
    assert reg.get(rec.id).state == "running"

    # 平台重启：旧的注册表停掉（不碰云端），新开一个从 job.json 接回
    time.sleep(1.2)  # 让 job.json 落盘
    reg.shutdown()
    runner._stop_event.set()
    with runner._child_lock:
        if runner._child is not None:
            ssh_cloud.kill_tree(runner._child, hard=True)
    reg2 = JobRegistry(root)
    try:
        assert type(reg2._runners[rec.id]).__name__ == "SshCloudJobRunner"
        # 接回后先重放断点之后的日志，再继续跟新的：等它超过云端此刻的进度 50 步
        log = (Path(reg2.get(rec.id).remote_dir) / "train.log").read_text(errors="replace")
        before = int(log.rsplit("step:", 1)[-1].split()[0]) if not REAL_SSH else 0
        _wait(reg2, rec.id, lambda r: r.metrics.current_step > before + 50)
        r = reg2.stop(rec.id)
        r = _wait(reg2, rec.id, lambda r: r.state != "running", timeout=60)
        assert r.state == "failed" and r.exit_code == -15
        remote = Path(r.remote_dir)
        if not REAL_SSH:
            assert (remote / "exit_code").read_text().strip() == "143"
        msgs = _messages(reg2, rec.id)
        assert any("平台重启了" in m for m in msgs)
        assert any("已停止云端训练" in m for m in msgs)
    finally:
        reg2.shutdown()


def test_start_failure_is_reported(tmp_path, demo, target_ssh):
    reg = JobRegistry(tmp_path / "jobs")
    try:
        bad = target_ssh.model_copy(update={"activate": "export PATH=/nonexistent"})
        rec = reg.start(_req(demo, 10, 10), JobTarget(runner="ssh_cloud", ssh=bad))
        r = _wait(reg, rec.id, lambda r: r.state != "running")
        assert r.state == "failed" and r.exit_code not in (0, None)
        assert "退出码" in (r.error_message or "")
    finally:
        reg.shutdown()


# ------------------------------------------------------------------ 接管续训页：云端微调 + 部署
def test_hil_cloud_finetune_and_deploy(tmp_path, demo, target_ssh, monkeypatch):
    import lelab.jobs as jobs_mod

    reg = JobRegistry(tmp_path / "jobs")
    monkeypatch.setattr(jobs_mod, "job_registry", reg)
    try:
        s = load_settings("sim-default", "sim")
        s.location = "cloud"
        s.ssh = target_ssh
        save_settings("sim-default", s)
        loop = store.load_loop("sim-default")
        store.current_round(loop, str(demo))
        loop["rounds"][0]["merged"] = {
            "repo_id": "local/demo_base",
            "root": str(tmp_path / "lerobot/local/demo_base"),
        }
        store.save_loop("sim-default", loop)

        out = pipeline.start_finetune(
            "sim-default", 1, steps=20, batch_size=8, num_workers=0, device="cpu", lr=None, where="cloud"
        )
        rec = reg.get(out["job_id"])
        assert rec.runner == "ssh_cloud" and rec.fetch_final is False  # 推理在云端：不取回
        _wait(reg, rec.id, lambda r: r.state != "running")
        assert reg.get(rec.id).state == "done", _messages(reg, rec.id)[-20:]
        rnd = store.load_loop("sim-default")["rounds"][0]
        assert rnd["train"]["where"] == "cloud"

        # 推理位置是本机：检查点还在云端 → 让用户先取回
        s.location = "local"
        save_settings("sim-default", s)
        with pytest.raises(ValueError, match="取回本机"):
            pipeline.deploy("sim-default", 1)

        # 推理位置是云端、同一台机器 → 直接用云端路径
        s.location = "cloud"
        save_settings("sim-default", s)
        d = pipeline.deploy("sim-default", 1)
        assert d["on_cloud"] and d["checkpoint"].endswith("/run/checkpoints/000020/pretrained_model")
        s2 = load_settings("sim-default", "sim")
        assert s2.server.checkpoint == d["checkpoint"]

        # 第二轮：当前模型是云端路径，再在云端微调。策略类型从云端的 config.json 读
        # （这里的"云端"和本机是同一个文件系统，所以路径本机也能看到，会按本机目录再传一次，不影响结果）
        assert ssh_cloud.remote_policy_type(target_ssh, d["checkpoint"]) == "lelab_demo"
        assert ssh_cloud.remote_policy_type(target_ssh, "/nonexistent/x") is None
        loop = store.load_loop("sim-default")
        loop["rounds"][1]["merged"] = {
            "repo_id": "local/demo_base",
            "root": str(tmp_path / "lerobot/local/demo_base"),
        }
        store.save_loop("sim-default", loop)
        out2 = pipeline.start_finetune(
            "sim-default", 2, steps=10, batch_size=8, num_workers=0, device="cpu", lr=None, where="cloud"
        )
        _wait(reg, out2["job_id"], lambda r: r.state != "running")
        assert reg.get(out2["job_id"]).state == "done", _messages(reg, out2["job_id"])[-20:]

        # 训练机和推理机不是同一台：拒绝直接部署云端路径
        s.ssh = target_ssh.model_copy(update={"host": "another-box"})
        save_settings("sim-default", s)
        with pytest.raises(ValueError, match="不是同一台"):
            pipeline.deploy("sim-default", 1)
    finally:
        reg.shutdown()


def test_ssh_presets_and_last(tmp_path, target_ssh):
    s = InferenceSettings()
    s.ssh = target_ssh
    save_settings("p1", s)
    save_settings("p2", InferenceSettings())
    presets = ssh_cloud.ssh_presets()
    assert [p["profile"] for p in presets] == ["p1"]
    assert ssh_cloud.load_last_ssh() is None
    ssh_cloud.save_last_ssh(target_ssh)
    assert ssh_cloud.load_last_ssh() == target_ssh
    assert json.loads(
        (Path(os.environ["LELAB_PLATFORM_INFERENCE_DIR"]).parent / "cloud_train_ssh.json").read_text()
    )


def test_api_endpoints(tmp_path, target_ssh):
    from fastapi.testclient import TestClient

    from lelab.server import app

    c = TestClient(app)
    r = c.get("/jobs/runners/ssh")
    assert r.status_code == 200 and r.json()["presets"] == []
    assert c.post("/jobs/runners/ssh/check", json={"host": ""}).status_code == 400
    r = c.post("/jobs/runners/ssh/check", json=target_ssh.model_dump())
    assert r.status_code == 200, r.text
    info = r.json()["info"]
    assert info["workdir"] == target_ssh.workdir and info["lerobot"]
    assert r.json()["code"] == 0
