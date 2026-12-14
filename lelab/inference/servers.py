"""推理服务器管理（在网页后端进程里）：本机推理服务进程、到云端的 SSH 隧道、云端服务器的启停、延迟测量。

全部都是"按钮 → 子进程"：
- 本机推理服务：python -m lelab.inference.serve --config_path=<生成的 server.yaml>
  （就是 lerobot-policy-server，只是先 import 了演示策略插件）；
- SSH 隧道：ssh -N -L 127.0.0.1:<本机端口>:127.0.0.1:<云端端口> user@host（Windows 10/11 自带 ssh.exe）；
- 云端服务器：经 ssh 上传 server.yaml、后台启动、看日志、停止；
- 延迟测量：用 LeRobot 的 RemoteClient 做发现握手（DESCRIBE），重复几次量往返时间，顺便拿到服务器声明的能力。
只支持 SSH 密钥登录（BatchMode=yes，不会卡在输入密码上）。
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import re
import shlex
import socket
import statistics
import subprocess
import sys
import tarfile
import threading
import time
from collections import deque
from pathlib import Path

from .commands import server_config, to_yaml
from .server_precision import ENV as PRECISION_ENV
from .settings import InferenceSettings, SSHSettings, inference_dir

logger = logging.getLogger(__name__)

READY_RE = re.compile(r"Policy server ready|awaiting one client", re.I)
WARMED_RE = re.compile(r"Deployment warmed", re.I)


def _creationflags() -> int:
    return getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0


def _child_env() -> dict:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    return env


class ManagedProcess:
    """一个后台子进程 + 最近 400 行输出 + 状态。"""

    def __init__(self, name: str):
        self.name = name
        self.proc: subprocess.Popen | None = None
        self.logs: deque[str] = deque(maxlen=400)
        self.state = "stopped"  # stopped / starting / ready / exited / failed
        self.detail = ""
        self.started_at: float | None = None
        self.ready_at: float | None = None
        self.exit_code: int | None = None
        self.cmd: list[str] = []
        # 推理服务按什么精度启动的（LELAB_POLICY_DTYPE，None = 跟检查点）；改了精度要重启才生效
        self.dtype: str | None = None
        self._lock = threading.Lock()

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, cmd: list[str], *, ready_re: re.Pattern | None = None, env: dict | None = None) -> None:
        with self._lock:
            if self.running():
                raise RuntimeError(f"{self.name} 已经在运行")
            self.logs.clear()
            self.cmd = cmd
            self.exit_code = None
            self.ready_at = None
            self.started_at = time.time()
            self.state = "starting"
            self.detail = "启动中"
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env or _child_env(),
                creationflags=_creationflags(),
            )
        threading.Thread(target=self._pump, args=(self.proc, ready_re), daemon=True).start()

    def _pump(self, proc: subprocess.Popen, ready_re: re.Pattern | None) -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip()
            if not line:
                continue
            self.logs.append(line)
            if ready_re is not None and self.state == "starting" and ready_re.search(line):
                self.state = "ready"
                self.ready_at = time.time()
                self.detail = "就绪"
        code = proc.wait()
        if self.proc is proc:
            self.exit_code = code
            if self.state != "stopped":
                self.state = "exited" if code == 0 else "failed"
                tail = [ln for ln in self.logs if "error" in ln.lower() or "exception" in ln.lower()]
                self.detail = (tail[-1] if tail else (self.logs[-1] if self.logs else ""))[
                    :300
                ] or f"退出码 {code}"

    def mark_ready(self, detail: str = "就绪") -> None:
        if self.running():
            self.state = "ready"
            self.ready_at = time.time()
            self.detail = detail

    def stop(self, timeout: float = 8.0) -> None:
        with self._lock:
            proc = self.proc
            self.state = "stopped"
            self.detail = "已停止"
        if proc is None or proc.poll() is not None:
            return
        with contextlib.suppress(Exception):
            proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(Exception):
                proc.kill()

    def status(self, tail: int = 60) -> dict:
        if self.state in ("starting", "ready") and not self.running() and self.proc is not None:
            # _pump 线程还没来得及更新
            self.state = "failed" if (self.proc.poll() or 0) != 0 else "exited"
        return {
            "name": self.name,
            "state": self.state,
            "detail": self.detail,
            "pid": self.proc.pid if self.running() else None,
            "started_at": self.started_at,
            "ready_at": self.ready_at,
            "exit_code": self.exit_code,
            "cmd": " ".join(shlex.quote(c) for c in self.cmd) if self.cmd else "",
            "dtype": self.dtype,
            "logs": list(self.logs)[-tail:],
        }


# ====================================================================== 本机推理服务
local_server = ManagedProcess("本机推理服务")


def start_local_server(s: InferenceSettings, *, fps: int) -> dict:
    ckpt = s.server.checkpoint or s.checkpoint
    if not ckpt:
        raise ValueError("还没有选模型（检查点）")
    if not Path(ckpt).exists() and not re.match(r"^[\w.-]+/[\w.-]+$", ckpt):
        raise ValueError(f"找不到检查点：{ckpt}")
    if _port_open("127.0.0.1", s.server.port) and not local_server.running():
        raise ValueError(f"本机端口 {s.server.port} 已被占用（可能有别的推理服务器在跑）")
    cfg = server_config(s, fps=fps, checkpoint=ckpt)
    path = inference_dir() / "local_server.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_yaml(cfg), encoding="utf-8")
    cmd = [sys.executable, "-m", "lelab.inference.serve", f"--config_path={path}"]
    env = _child_env()
    env.pop(PRECISION_ENV, None)
    dtype = s.precision_plan().dtype
    if dtype:
        env[PRECISION_ENV] = dtype
    local_server.start(cmd, ready_re=READY_RE, env=env)
    local_server.dtype = dtype
    return local_server.status()


def _port_open(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


# ====================================================================== SSH
def ssh_base(ssh: SSHSettings, *, tty: bool = False) -> list[str]:
    if not ssh.host:
        raise ValueError("还没有填云端主机（可以直接粘贴 AutoDL 的登录命令）")
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-p",
        str(ssh.port),
    ]
    if ssh.key_path:
        cmd += ["-i", os.path.expanduser(ssh.key_path)]
    if tty:
        cmd.append("-t")
    cmd.append(f"{ssh.user}@{ssh.host}")
    return cmd


def ssh_run(ssh: SSHSettings, remote_cmd: str, *, stdin: bytes | None = None, timeout: float = 30.0) -> dict:
    cmd = ssh_base(ssh) + [remote_cmd]
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout)
    except FileNotFoundError as e:
        raise RuntimeError("找不到 ssh 命令：Windows 上在「设置 → 可选功能」里装 OpenSSH 客户端") from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"ssh 超过 {timeout:.0f} 秒没有返回") from e
    out = p.stdout.decode("utf-8", "replace")
    err = p.stderr.decode("utf-8", "replace")
    return {
        "code": p.returncode,
        "stdout": out,
        "stderr": err,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        "hint": _ssh_hint(p.returncode, err),
    }


def _ssh_hint(code: int, err: str) -> str | None:
    if code == 0:
        return None
    low = err.lower()
    if "permission denied" in low:
        return "密钥登录被拒绝：把本机公钥加到云端 ~/.ssh/authorized_keys（见待测清单 C 部分），平台不支持密码登录"
    if "could not resolve" in low or "name or service not known" in low:
        return "主机名解析失败：检查主机地址"
    if "connection refused" in low or "timed out" in low:
        return "连不上：检查端口、云端实例是否开机"
    if "host key verification failed" in low:
        return "主机指纹变了（实例重建过）：删掉 ~/.ssh/known_hosts 里对应的那一行再试"
    return None


def ssh_check(ssh: SSHSettings) -> dict:
    """测一次 SSH 登录，顺便看云端有没有 GPU、lerobot 版本。"""
    script = (
        "echo HOST=$(hostname); "
        "(nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null || echo 'GPU=无'); "
        f"{_activate(ssh)}"
        "python -c 'import lerobot,sys;print(\"LEROBOT=\"+lerobot.__version__)' 2>/dev/null || echo 'LEROBOT=未安装'"
    )
    return ssh_run(ssh, f"bash -lc {shlex.quote(script)}", timeout=40)


def _activate(ssh: SSHSettings) -> str:
    return f"{ssh.activate}; " if ssh.activate.strip() else ""


tunnel = ManagedProcess("SSH 隧道")


def start_tunnel(s: InferenceSettings) -> dict:
    ssh = s.ssh
    if tunnel.running():
        tunnel.stop()
    if _port_open("127.0.0.1", ssh.local_port):
        raise ValueError(f"本机端口 {ssh.local_port} 已被占用，换一个「本机端口」")
    cmd = ssh_base(ssh)
    # 插到 user@host 之前
    cmd[-1:-1] = [
        "-N",
        "-o",
        "ExitOnForwardFailure=yes",
        "-L",
        f"127.0.0.1:{ssh.local_port}:127.0.0.1:{s.server.port}",
    ]
    tunnel.start(cmd)

    def wait_open():
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and tunnel.running():
            if _port_open("127.0.0.1", ssh.local_port):
                tunnel.mark_ready(f"127.0.0.1:{ssh.local_port} → 云端 127.0.0.1:{s.server.port}")
                return
            time.sleep(0.2)

    threading.Thread(target=wait_open, daemon=True).start()
    return tunnel.status()


# ---------------------------------------------------------------- 云端服务器
def _remote_paths(ssh: SSHSettings) -> dict[str, str]:
    w = ssh.workdir.rstrip("/") or "/root/autodl-tmp/lelab"
    return {
        "workdir": w,
        "yaml": f"{w}/server.yaml",
        "log": f"{w}/server.log",
        "pid": f"{w}/server.pid",
        "plugin": f"{w}/plugin",
    }


def remote_start(s: InferenceSettings, *, fps: int) -> dict:
    ssh = s.ssh
    if not s.server.checkpoint:
        raise ValueError("还没有填「云端检查点路径」（模型在云端机器上的目录）")
    p = _remote_paths(ssh)
    cfg = server_config(s, fps=fps, checkpoint=s.server.checkpoint)
    up = ssh_run(
        ssh,
        f"mkdir -p {shlex.quote(p['workdir'])} && cat > {shlex.quote(p['yaml'])}",
        stdin=to_yaml(cfg).encode("utf-8"),
    )
    if up["code"] != 0:
        return {"ok": False, "step": "上传 server.yaml", **up}
    # 精度：lerobot-policy-server 没有这一项，把 server_precision.py 传上去，加载前改 policy.dtype
    dtype = s.precision_plan().dtype
    precision = ""
    if dtype:
        src = (Path(__file__).resolve().parent / "server_precision.py").read_bytes()
        up = ssh_run(
            ssh,
            f"mkdir -p {shlex.quote(p['plugin'])} && cat > {shlex.quote(p['plugin'] + '/lelab_server_precision.py')}",
            stdin=src,
        )
        if up["code"] != 0:
            return {"ok": False, "step": "上传精度插件", **up}
        precision = f'import lelab_server_precision as lp; lp.install("{dtype}"); '
    # 有演示插件就带上它（PYTHONPATH），没有就是普通的 lerobot-policy-server
    serve = (
        "python -c 'import sys; "
        "import importlib.util as u; "
        'u.find_spec("lelab") and __import__("lelab.inference.demo"); '
        f"{precision}"
        "from lerobot.scripts.lerobot_policy_server import main; main()'"
    )
    script = (
        f"cd {shlex.quote(p['workdir'])}; "
        f"if [ -f {shlex.quote(p['pid'])} ] && kill -0 $(cat {shlex.quote(p['pid'])}) 2>/dev/null; then "
        "echo ALREADY_RUNNING; exit 0; fi; "
        f"{_activate(ssh)}"
        f"export PYTHONPATH={shlex.quote(p['plugin'])}:$PYTHONPATH; "
        f"nohup {serve} --config_path={shlex.quote(p['yaml'])} > {shlex.quote(p['log'])} 2>&1 & "
        f"echo $! > {shlex.quote(p['pid'])}; echo STARTED $(cat {shlex.quote(p['pid'])})"
    )
    r = ssh_run(ssh, f"bash -lc {shlex.quote(script)}", timeout=30)
    out = {"ok": r["code"] == 0, "step": "启动", **r, "dtype": dtype}
    if "ALREADY_RUNNING" in r["stdout"]:
        out["hint"] = "云端服务已经在跑，还是按上次启动时的精度和模型：要换精度先「停止」再「启动」"
    return out


def remote_status(s: InferenceSettings, tail: int = 40) -> dict:
    ssh = s.ssh
    p = _remote_paths(ssh)
    script = (
        f"if [ -f {shlex.quote(p['pid'])} ] && kill -0 $(cat {shlex.quote(p['pid'])}) 2>/dev/null; "
        "then echo STATE=running; else echo STATE=stopped; fi; "
        f"echo ---LOG---; tail -n {int(tail)} {shlex.quote(p['log'])} 2>/dev/null"
    )
    r = ssh_run(ssh, f"bash -lc {shlex.quote(script)}", timeout=20)
    out = r["stdout"]
    head, _, log = out.partition("---LOG---")
    running = "STATE=running" in head
    lines = [ln for ln in log.splitlines() if ln.strip()]
    ready = running and any(READY_RE.search(ln) for ln in lines)
    state = "ready" if ready else ("starting" if running else "stopped")
    stopped_on_purpose = any("shutdown requested" in ln for ln in lines[-12:])
    if not running and not stopped_on_purpose and any(_looks_failed(ln) for ln in lines[-12:]):
        state = "failed"
    return {"state": state, "logs": lines, "ssh": {k: r[k] for k in ("code", "stderr", "elapsed_ms", "hint")}}


def _looks_failed(line: str) -> bool:
    return line.startswith(("Traceback", "ERROR", "CRITICAL")) or "Error:" in line


def remote_stop(s: InferenceSettings) -> dict:
    p = _remote_paths(s.ssh)
    script = (
        f"if [ -f {shlex.quote(p['pid'])} ]; then kill $(cat {shlex.quote(p['pid'])}) 2>/dev/null; "
        f"rm -f {shlex.quote(p['pid'])}; echo STOPPED; else echo NOT_RUNNING; fi"
    )
    return ssh_run(s.ssh, f"bash -lc {shlex.quote(script)}", timeout=20)


def remote_upload_demo(s: InferenceSettings, local_ckpt: str) -> dict:
    """把演示策略插件和演示检查点传到云端，用来在接 π0.5 之前先把云端链路跑通。"""
    ssh = s.ssh
    p = _remote_paths(ssh)
    pkg = Path(__file__).resolve().parent / "demo"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("lelab/__init__.py", "lelab/inference/__init__.py"):
            info = tarfile.TarInfo(f"plugin/{name}")
            info.size = 0
            tar.addfile(info, io.BytesIO(b""))
        for f in sorted(pkg.glob("*.py")):
            tar.add(f, arcname=f"plugin/lelab/inference/demo/{f.name}")
        tar.add(local_ckpt, arcname="lelab-demo")
    r = ssh_run(
        ssh,
        f"mkdir -p {shlex.quote(p['workdir'])} && tar -xzf - -C {shlex.quote(p['workdir'])}",
        stdin=buf.getvalue(),
        timeout=120,
    )
    r["remote_checkpoint"] = f"{p['workdir']}/lelab-demo"
    r["bytes"] = len(buf.getvalue())
    return r


# ====================================================================== 延迟测量
def probe(s: InferenceSettings, *, n: int = 5) -> dict:
    """连推理服务器做几次发现握手，量往返时间，拿到服务器声明的能力。不占用服务器（不准入会话）。"""
    endpoint = s.effective_endpoint()
    m = re.match(r"^(tcp|tls)/([^:]+):(\d+)$", endpoint)
    if m and not _port_open(m.group(2), int(m.group(3)), timeout=2.0):
        where = {"cloud": "SSH 隧道没开或断了", "local_server": "本机推理服务没启动"}.get(
            s.location, "地址不通"
        )
        return {"ok": False, "endpoint": endpoint, "error": f"{endpoint} 连不上（{where}）"}
    from lerobot.inference import RemoteInferenceConfig
    from lerobot.remote_inference import RemoteClient
    from lerobot.remote_inference.codec import encode_message
    from lerobot.remote_inference.protocol import Envelope, MessageType, deployment_prefix

    cfg = RemoteInferenceConfig(
        endpoint=endpoint,
        deployment=s.remote.deployment,
        semantics=s.remote.semantics,
        handshake_timeout_s=min(10.0, s.remote.handshake_timeout_s),
    )
    t0 = time.monotonic()
    try:
        client = RemoteClient.connect(cfg)
    except Exception as e:
        return {"ok": False, "endpoint": endpoint, "error": f"{type(e).__name__}: {e}"[:500]}
    connect_ms = (time.monotonic() - t0) * 1000.0
    rtts = []
    try:
        import uuid

        for _ in range(n):
            req = Envelope(MessageType.DESCRIBE, request_id=uuid.uuid4().hex)
            t1 = time.monotonic()
            client.transport.query(
                deployment_prefix(cfg.deployment) + "/describe", encode_message(req), cfg.handshake_timeout_s
            )
            rtts.append((time.monotonic() - t1) * 1000.0)
        caps = client.capabilities
        desc = client.descriptor
        return {
            "ok": True,
            "endpoint": endpoint,
            "connect_ms": round(connect_ms, 1),
            "rtt_ms": {
                "median": round(statistics.median(rtts), 1),
                "max": round(max(rtts), 1),
                "min": round(min(rtts), 1),
                "samples": [round(x, 1) for x in rtts],
            },
            "deployment": desc.get("deployment"),
            "instance": desc.get("instance_id"),
            "capabilities": {
                "modes": [m.value for m in caps.modes],
                "prediction_steps": caps.prediction_steps,
                "execution_steps": caps.execution_steps,
                "action_fps": round(1.0 / caps.action_interval, 2),
                "features": [{"name": f.name, "shape": list(f.shape), "kind": f.kind} for f in caps.features],
                "rtc_horizon": caps.rtc_horizon,
                "language": caps.language,
            },
        }
    except Exception as e:
        return {"ok": False, "endpoint": endpoint, "error": f"{type(e).__name__}: {e}"[:500]}
    finally:
        with contextlib.suppress(Exception):
            client.close()


def shutdown_all() -> None:
    for p in (local_server, tunnel):
        with contextlib.suppress(Exception):
            p.stop(timeout=3)
