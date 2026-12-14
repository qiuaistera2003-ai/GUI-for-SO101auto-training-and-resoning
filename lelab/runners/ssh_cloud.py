"""云端（SSH）训练：在一台能 SSH 登录的机器上跑 lerobot-train，例如 AutoDL 租的卡，也可以是自己的 Mac / Linux 主机。

流程（都在后台线程里，页面看到的是同一套进度条、loss 曲线和日志）：
1. 连上云端，确认工作目录（推理中心「云端」里的那个 workdir），记下它的绝对路径；
2. 把本机数据集打包经 SSH 传上去（tar 流，不压缩：parquet 和 mp4 本来就压缩过）。
   云端已有同样内容（文件名 + 大小 + 修改时间算出的指纹一致）就跳过；本机没有的数据集让云端自己从 Hub 下载；
3. 从已有模型微调（--policy.path）时：本机检查点目录同样上传；不是本机目录的（云端路径、Hub 模型名）原样传给云端；
4. 在云端写一个 run.sh（先执行用户填的激活命令，再跑 lerobot-train），用 nohup 放到后台。
   SSH 断线、本机平台重启、浏览器关掉都不影响云端训练；
5. 本机用 `ssh … tail -f train.log` 拉日志，记下读到的字节位置（job 目录下的 remote_log_offset），
   断了就退避重连，从断点接着读；平台重启后按 job.json 里的信息接回来；
6. 检查点留在云端（<运行目录>/run/checkpoints/<步数>/pretrained_model），按需取回本机；
   勾了「训练完自动取回」就在训练结束后取回最后一个。

云端脚本只用 POSIX 工具（bash、tar、tail、kill、ls、df、du），所以 Linux（AutoDL）和 macOS（开了「远程登录」）都能当目标机。
Windows 不行：它的 OpenSSH 服务默认进的是 cmd / PowerShell，没有 bash。
只支持密钥登录（和推理中心一样：BatchMode=yes，不会卡在输入密码上）。
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shlex
import subprocess
import tarfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from ..inference.settings import SSHSettings, inference_dir
from ..jobs import JobTarget, SubprocessJobRunner, TrainingMetrics
from ..train import TrainingRequest, build_training_command

logger = logging.getLogger(__name__)

# 日志前缀：平台自己在训练日志里插的说明行（上传进度、重连提示等）
TAG = "[lelab]"
_CKPT_LOG_RE = re.compile(r"Checkpoint policy after step (\d+)")
_FINGERPRINT_FILE = ".lelab_fingerprint"
_DEMO_PLUGIN = "lelab.inference.demo"
_BACKOFF_MAX_S = 60.0


class _StoppedError(Exception):
    """用户点了停止。"""


# ====================================================================== SSH 小工具
def _ssh_base(ssh: SSHSettings) -> list[str]:
    from ..inference.servers import ssh_base

    return ssh_base(ssh)


def _ssh_run(ssh: SSHSettings, script: str, *, stdin: bytes | None = None, timeout: float = 30.0) -> dict:
    from ..inference.servers import ssh_run

    return ssh_run(ssh, f"bash -lc {shlex.quote(script)}", stdin=stdin, timeout=timeout)


def _popen(cmd: list[str], **kw) -> subprocess.Popen:
    """ssh 子进程放进自己的进程组（POSIX），停的时候连它的子进程一起停（见 kill_tree）。"""
    if os.name != "nt":
        kw.setdefault("start_new_session", True)
    return subprocess.Popen(cmd, **kw)


def kill_tree(proc: subprocess.Popen, *, hard: bool = False) -> None:
    """停掉本机这一侧的 ssh（不影响云端训练）。"""
    if proc.poll() is not None:
        return
    if os.name != "nt":
        import signal

        with contextlib.suppress(Exception):
            os.killpg(proc.pid, signal.SIGKILL if hard else signal.SIGTERM)
            return
    with contextlib.suppress(Exception):
        proc.kill() if hard else proc.terminate()


def _q(path: str) -> str:
    return shlex.quote(path)


def _home_q(path: str) -> str:
    """工作目录允许写 ~/xxx：~ 不能放进引号里，否则 shell 不展开。"""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def _fail(r: dict, what: str) -> RuntimeError:
    detail = (r.get("stderr") or r.get("stdout") or "").strip().splitlines()
    tail = detail[-1] if detail else f"退出码 {r.get('code')}"
    hint = r.get("hint")
    return RuntimeError(f"{what}失败：{tail}" + (f"（{hint}）" if hint else ""))


def same_machine(a: SSHSettings | None, b: SSHSettings | None) -> bool:
    if a is None or b is None:
        return False
    return (a.host.strip().lower(), int(a.port), a.user.strip()) == (
        b.host.strip().lower(),
        int(b.port),
        b.user.strip(),
    )


def check_target(ssh: SSHSettings) -> dict:
    """测一次连接：GPU、lerobot 版本（激活命令之后的 python）、工作目录剩余空间、系统。"""
    workdir = ssh.workdir.rstrip("/") or "/root/autodl-tmp/lelab"
    activate = f"{ssh.activate}; " if ssh.activate.strip() else ""
    script = (
        "echo HOST=$(hostname); echo OS=$(uname -s); "
        "(nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null || echo 'GPU=无'); "
        f"mkdir -p {_home_q(workdir)} && cd {_home_q(workdir)} && echo WORKDIR=$(pwd) && "
        "echo DISK_FREE_KB=$(df -Pk . | tail -1 | awk '{print $4}'); "
        f"{activate}"
        'python -c \'import lerobot,sys;print("LEROBOT="+lerobot.__version__);'
        'import torch;print("TORCH="+torch.__version__+" cuda="+str(torch.cuda.is_available()))\' 2>/dev/null '
        "|| echo 'LEROBOT=未安装（或激活命令不对）'"
    )
    from ..inference.servers import ssh_run

    r = ssh_run(ssh, f"bash -lc {shlex.quote(script)}", timeout=60)
    info: dict = {}
    for line in r["stdout"].splitlines():
        k, sep, v = line.partition("=")
        if sep and k.isupper():
            info[k.lower()] = v.strip()
    gpus = [ln.strip() for ln in r["stdout"].splitlines() if "," in ln and "=" not in ln]
    if gpus:
        info["gpu"] = gpus
    warnings = []
    if r["code"] == 0:
        if info.get("os") and info["os"] != "Linux":
            warnings.append(f"目标机是 {info['os']}：能训练，但只有 Linux + NVIDIA 显卡能用 cuda")
        if not gpus:
            warnings.append("没看到 NVIDIA 显卡：设备要改成 cpu（或 Mac 上的 mps）")
        if "未安装" in info.get("lerobot", "未安装"):
            warnings.append("激活命令之后找不到 lerobot：先在目标机上装 LeRobot v0.7.0，再把激活命令填对")
        with contextlib.suppress(ValueError, KeyError):
            free_gb = int(info["disk_free_kb"]) / 1024 / 1024
            info["disk_free_gb"] = round(free_gb, 1)
            if free_gb < 20:
                warnings.append(f"工作目录只剩 {free_gb:.1f} GB：数据集、检查点可能放不下")
    return {**r, "info": info, "warnings": warnings}


# ====================================================================== 上传 / 下载
def dir_fingerprint(local: Path) -> tuple[str, int, int]:
    """(指纹, 总字节数, 文件数)。指纹只看相对路径、大小、修改时间，不读文件内容，几 GB 的数据集也是瞬间算完。"""
    h = hashlib.sha1()
    total = 0
    n = 0
    for root, dirs, files in os.walk(local):
        dirs.sort()
        for name in sorted(files):
            p = Path(root) / name
            if p.is_symlink() or name == _FINGERPRINT_FILE:
                continue
            st = p.stat()
            rel = p.relative_to(local).as_posix()
            h.update(f"{rel}\0{st.st_size}\0{int(st.st_mtime)}\n".encode())
            total += st.st_size
            n += 1
    return h.hexdigest()[:16], total, n


class _Counting:
    """包一层文件对象，数一数读写了多少字节（进度条用）。"""

    def __init__(self, f, on_bytes: Callable[[int], None]):
        self._f = f
        self._on = on_bytes
        self.n = 0

    def write(self, b) -> int:
        self._f.write(b)
        self.n += len(b)
        self._on(self.n)
        return len(b)

    def read(self, size: int = -1) -> bytes:
        b = self._f.read(size)
        self.n += len(b)
        self._on(self.n)
        return b

    def flush(self) -> None:
        self._f.flush()


def upload_dir(
    ssh: SSHSettings,
    local: Path,
    remote: str,
    *,
    on_bytes: Callable[[int], None] = lambda n: None,
    register: Callable[[subprocess.Popen | None], None] = lambda p: None,
    fingerprint: str | None = None,
) -> None:
    """把本机目录整个传成云端的 remote 目录（先传到 remote.part，成功后再换名，半截不会留成"已上传"）。"""
    fp = fingerprint or dir_fingerprint(local)[0]
    tmp = remote.rstrip("/") + ".part"
    script = (
        f"rm -rf {_q(tmp)} && mkdir -p {_q(tmp)} && tar -xf - -C {_q(tmp)} && "
        f"printf %s {_q(fp)} > {_q(tmp + '/' + _FINGERPRINT_FILE)} && "
        f"rm -rf {_q(remote)} && mv {_q(tmp)} {_q(remote)} && echo UPLOAD_OK"
    )
    cmd = [*_ssh_base(ssh), f"bash -lc {shlex.quote(script)}"]
    import tempfile

    with tempfile.TemporaryFile() as err:
        proc = _popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        register(proc)
        broke = False
        try:
            assert proc.stdin is not None
            sink = _Counting(proc.stdin, on_bytes)
            with tarfile.open(fileobj=sink, mode="w|", format=tarfile.PAX_FORMAT) as tar:
                for root, dirs, files in os.walk(local):
                    dirs.sort()
                    for name in sorted(files):
                        p = Path(root) / name
                        if p.is_symlink() or name == _FINGERPRINT_FILE:
                            continue
                        tar.add(str(p), arcname=p.relative_to(local).as_posix(), recursive=False)
            proc.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            broke = True
        finally:
            register(None)
        out = proc.stdout.read().decode("utf-8", "replace") if proc.stdout else ""
        code = proc.wait()
        err.seek(0)
        stderr = err.read().decode("utf-8", "replace")
    if broke or code != 0 or "UPLOAD_OK" not in out:
        from ..inference.servers import _ssh_hint

        raise RuntimeError(
            "上传中断："
            + ((stderr.strip().splitlines() or [f"退出码 {code}"])[-1])
            + (f"（{_ssh_hint(code, stderr)}）" if _ssh_hint(code, stderr) else "")
        )


def remote_fingerprint(ssh: SSHSettings, remote: str) -> str | None:
    r = _ssh_run(ssh, f"cat {_q(remote + '/' + _FINGERPRINT_FILE)} 2>/dev/null || true", timeout=30)
    if r["code"] != 0:
        raise _fail(r, "读云端目录")
    return r["stdout"].strip() or None


def remote_size(ssh: SSHSettings, remote: str) -> int | None:
    r = _ssh_run(ssh, f"du -sk {_q(remote)} 2>/dev/null | cut -f1", timeout=60)
    with contextlib.suppress(ValueError):
        return int(r["stdout"].strip()) * 1024
    return None


def fetch_dir(
    ssh: SSHSettings,
    remote: str,
    local: Path,
    *,
    on_bytes: Callable[[int], None] = lambda n: None,
    register: Callable[[subprocess.Popen | None], None] = lambda p: None,
) -> Path:
    """把云端目录取回本机 local（先解到 local.part，成功后换名）。"""
    import shutil
    import tempfile

    tmp = local.with_name(local.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    script = f"cd {_q(remote)} && tar -cf - ."
    cmd = [*_ssh_base(ssh), f"bash -lc {shlex.quote(script)}"]
    with tempfile.TemporaryFile() as err:
        proc = _popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
        register(proc)
        try:
            assert proc.stdout is not None
            src = _Counting(proc.stdout, on_bytes)
            try:
                with tarfile.open(fileobj=src, mode="r|") as tar:
                    if hasattr(tarfile, "data_filter"):
                        tar.extractall(tmp, filter="data")
                    else:  # pragma: no cover — Python < 3.10.12 / 3.11.4
                        tar.extractall(tmp)
            except tarfile.ReadError:
                pass  # 云端那边出错时流是空的，下面按退出码报错
        finally:
            register(None)
        code = proc.wait()
        err.seek(0)
        stderr = err.read().decode("utf-8", "replace")
    if code != 0 or not (tmp / "config.json").is_file():
        shutil.rmtree(tmp, ignore_errors=True)
        msg = (stderr.strip().splitlines() or [f"退出码 {code}"])[-1]
        raise RuntimeError(f"取回失败：{msg}" if code != 0 else f"取回的目录里没有 config.json（{remote}）")
    shutil.rmtree(local, ignore_errors=True)
    local.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, local)
    return local


def read_remote_json(ssh: SSHSettings, path: str) -> dict:
    r = _ssh_run(ssh, f"cat {_q(path)}", timeout=30)
    if r["code"] != 0:
        raise _fail(r, f"读云端 {path} ")
    return json.loads(r["stdout"])


def remote_policy_type(ssh: SSHSettings, checkpoint: str) -> str | None:
    """云端检查点（或 Hub 模型名）的策略类型：读它的 config.json。Hub 模型名读不到就返回 None。"""
    with contextlib.suppress(Exception):
        return read_remote_json(ssh, checkpoint.rstrip("/") + "/config.json").get("type")
    return None


# ====================================================================== 最近一次用的设置
def _last_path() -> Path:
    return inference_dir().parent / "cloud_train_ssh.json"


def save_last_ssh(ssh: SSHSettings) -> None:
    with contextlib.suppress(Exception):
        p = _last_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(ssh.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")


def load_last_ssh() -> SSHSettings | None:
    with contextlib.suppress(Exception):
        return SSHSettings.model_validate_json(_last_path().read_text(encoding="utf-8"))
    return None


def ssh_presets() -> list[dict]:
    """推理中心里各档案填过的云端 SSH 设置（主机非空的）。"""
    out = []
    d = inference_dir()
    if not d.is_dir():
        return out
    from ..inference.settings import InferenceSettings

    for p in sorted(d.glob("*.json")):
        with contextlib.suppress(Exception):
            s = InferenceSettings.model_validate_json(p.read_text(encoding="utf-8"))
            if s.ssh.host:
                out.append({"profile": p.stem, "ssh": s.ssh.model_dump(mode="json"), "location": s.location})
    return out


# ====================================================================== 运行器
def checkpoint_dir_name(step: int, total_steps: int) -> str:
    """和 LeRobot 的 get_step_identifier 一样：至少 6 位补零。"""
    return f"{step:0{max(6, len(str(total_steps)))}d}"


class SshCloudJobRunner(SubprocessJobRunner):
    """一次云端（SSH）训练。和本机训练一样走 SubprocessJobRunner 的解析 / 落盘 / 日志队列，
    只是"输入行"来自：准备阶段的说明行 + 云端 train.log 的 tail。"""

    def __init__(
        self,
        metrics: TrainingMetrics,
        log_file_path: Path,
        ssh: SSHSettings,
        *,
        local_output_dir: str,
        total_steps: int,
        fetch_final: bool = False,
        remote_dir: str | None = None,
        launched: bool = False,
        remote_checkpoints: list[str] | None = None,
    ) -> None:
        super().__init__(metrics, log_file_path)
        self._ssh = ssh
        self._local_output_dir = Path(local_output_dir)
        self._total_steps = total_steps
        self._fetch_final = fetch_final
        self._remote_dir = remote_dir
        self._launched = launched
        self._ckpts: list[str] = list(remote_checkpoints or [])
        self._rc: int | None = None
        self._error: str | None = None
        self._thread: threading.Thread | None = None
        self._stop_requested = False
        self._wake = threading.Event()
        self._child: subprocess.Popen | None = None
        self._child_lock = threading.Lock()
        self._offset_path = log_file_path.parent / "remote_log_offset"
        self._fetched: list[str] = []

    # ---------------------------------------------------------- 给 JobRegistry 的
    def remote_dir(self) -> str | None:
        return self._remote_dir

    def launched(self) -> bool:
        return self._launched

    def remote_checkpoints(self) -> list[str]:
        return list(self._ckpts)

    def error_message(self) -> str | None:
        return self._error

    def start(self, job_id: str, config: TrainingRequest, output_dir: str) -> None:
        self._open_log_file()
        self._thread = threading.Thread(
            target=self._main, args=(self._run_fresh(job_id, config),), name=f"ssh-job-{job_id}", daemon=True
        )
        self._thread.start()

    def reattach(self) -> None:
        """平台重启后接回：云端进程一直在跑，从记下的字节位置接着读日志。"""
        if not self._remote_dir:
            raise RuntimeError("没有云端运行目录，接不回来")
        self._open_log_file()
        gen = self._prefixed([f"{TAG} 平台重启了，重新接上云端训练（{self._ssh.user}@{self._ssh.host}）"])
        self._thread = threading.Thread(
            target=self._main, args=(self._chain(gen, self._follow()),), name="ssh-job-reattach", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_requested = True
        self._wake.set()
        if self._launched and self._remote_dir:
            # run.sh 把 python 的进程号写在 pypid 里：只杀它，run.sh 会接着把退出码写进 exit_code
            script = (
                f"cd {_q(self._remote_dir)} && "
                "if [ -f pypid ] && kill -0 $(cat pypid) 2>/dev/null; then kill -TERM $(cat pypid); echo KILLED; "
                "else echo NOT_RUNNING; fi"
            )
            try:
                r = _ssh_run(self._ssh, script, timeout=20)
                if r["code"] != 0:
                    self._error = (
                        f"停止时没连上云端，云端训练可能还在跑：{(r['stderr'] or '').strip()[-200:]}"
                    )
            except Exception as exc:
                self._error = f"停止时没连上云端，云端训练可能还在跑：{exc}"
        with self._child_lock:
            child = self._child
        if child is not None:
            kill_tree(child)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def returncode(self) -> int | None:
        if self.is_running():
            return None
        return self._rc if self._rc is not None else 1

    def pid(self) -> int | None:
        return None

    # ---------------------------------------------------------- 内部
    def _main(self, lines: Iterator[str]) -> None:
        try:
            self._consume_lines(lines)
        finally:
            if self._rc is None:
                self._rc = 1

    def _on_line(self, line: str) -> None:
        m = _CKPT_LOG_RE.search(line)
        if m:
            name = checkpoint_dir_name(int(m.group(1)), self._total_steps)
            if name not in self._ckpts:
                self._ckpts.append(name)

    @staticmethod
    def _prefixed(lines: list[str]) -> Iterator[str]:
        yield from lines

    @staticmethod
    def _chain(*gens: Iterator[str]) -> Iterator[str]:
        for g in gens:
            yield from g

    def _register(self, proc: subprocess.Popen | None) -> None:
        with self._child_lock:
            self._child = proc
        if proc is not None and self._stop_requested:
            kill_tree(proc)

    def _check_stop(self) -> None:
        if self._stop_requested:
            raise _StoppedError()

    def _sleep(self, seconds: float) -> None:
        self._wake.wait(seconds)
        self._wake.clear()

    def _with_progress(self, label: str, total: int | None, fn: Callable[[Callable[[int], None]], None]):
        """在子线程里跑上传 / 下载，这边每隔几秒吐一行进度。"""
        done = [0]
        box: dict = {}

        def work():
            try:
                fn(lambda n: done.__setitem__(0, n))
            except BaseException as exc:  # noqa: BLE001 — 转交给生成器
                box["exc"] = exc

        t = threading.Thread(target=work, daemon=True)
        t0 = time.monotonic()
        t.start()
        last = 0.0
        while t.is_alive():
            t.join(0.5)
            now = time.monotonic()
            if t.is_alive() and now - last >= 3.0:
                last = now
                mb = done[0] / 1e6
                speed = mb / max(now - t0, 1e-3)
                if total:
                    yield f"{TAG} {label}：{mb:.1f} / {total / 1e6:.1f} MB（{100 * done[0] / total:.0f}%，{speed:.1f} MB/s）"
                else:
                    yield f"{TAG} {label}：{mb:.1f} MB（{speed:.1f} MB/s）"
        if "exc" in box:
            self._check_stop()
            raise box["exc"]
        yield f"{TAG} {label}：完成，{done[0] / 1e6:.1f} MB，用时 {time.monotonic() - t0:.0f} 秒"

    def _upload(self, local: Path, remote: str, label: str) -> Iterator[str]:
        fp, total, n = dir_fingerprint(local)
        if remote_fingerprint(self._ssh, remote) == fp:
            yield f"{TAG} {label}：云端已有同样内容（{n} 个文件，{total / 1e6:.1f} MB），跳过上传"
            return
        yield f"{TAG} {label}：{local} → 云端 {remote}（{n} 个文件，{total / 1e6:.1f} MB）"
        yield from self._with_progress(
            label,
            total,
            lambda cb: upload_dir(
                self._ssh, local, remote, on_bytes=cb, register=self._register, fingerprint=fp
            ),
        )

    def _run_fresh(self, job_id: str, config: TrainingRequest) -> Iterator[str]:
        try:
            yield from self._prepare_and_launch(job_id, config)
        except _StoppedError:
            self._rc = -15
            yield f"{TAG} 已停止（训练还没在云端启动）"
            return
        except Exception as exc:
            logger.exception("SSH cloud job %s failed to start", job_id)
            self._rc = 1
            self._error = str(exc)
            yield f"{TAG} 出错：{exc}"
            return
        yield from self._follow()

    def _prepare_and_launch(self, job_id: str, config: TrainingRequest) -> Iterator[str]:
        ssh = self._ssh
        yield f"{TAG} 连接云端 {ssh.user}@{ssh.host}:{ssh.port} …"
        workdir = ssh.workdir.rstrip("/") or "/root/autodl-tmp/lelab"
        r = _ssh_run(
            ssh, f"mkdir -p {_home_q(workdir)} && cd {_home_q(workdir)} && pwd && uname -s", timeout=40
        )
        if r["code"] != 0:
            raise _fail(r, "连接云端")
        out = [ln.strip() for ln in r["stdout"].splitlines() if ln.strip()]
        workdir = out[0]
        yield f"{TAG} 已连上（{out[1] if len(out) > 1 else '?'}），工作目录 {workdir}"
        self._check_stop()
        self._remote_dir = f"{workdir}/train/{job_id}"
        cfg = config.model_copy(deep=True)

        # 数据集
        from ..episode_media import _cache_path, ensure_episode_index

        local_ds = (
            Path(cfg.dataset_root).expanduser() if cfg.dataset_root else _cache_path(cfg.dataset_repo_id)
        )
        if (local_ds / "meta" / "info.json").is_file():
            if not cfg.dataset_root:
                ensure_episode_index(cfg.dataset_repo_id)
            remote_ds = f"{workdir}/datasets/{cfg.dataset_repo_id}"
            yield from self._upload(local_ds, remote_ds, f"上传数据集 {cfg.dataset_repo_id}")
            cfg.dataset_root = remote_ds
        elif cfg.dataset_root:
            raise RuntimeError(f"本机找不到数据集目录 {cfg.dataset_root}")
        else:
            yield f"{TAG} 本机没有数据集 {cfg.dataset_repo_id}，让云端从 Hugging Face 下载"
        self._check_stop()

        # 起点模型（微调）
        if cfg.policy_path:
            local_model = Path(cfg.policy_path).expanduser()
            if (local_model / "config.json").is_file():
                fp = dir_fingerprint(local_model)[0]
                name = re.sub(r"[^A-Za-z0-9._-]+", "_", local_model.parent.name + "_" + local_model.name)
                remote_model = f"{workdir}/models/{name}-{fp[:8]}"
                yield from self._upload(local_model, remote_model, "上传起点模型")
                cfg.policy_path = remote_model
            else:
                yield f"{TAG} 起点模型 {cfg.policy_path} 不是本机目录，按云端路径或 Hugging Face 模型名直接用"
        self._check_stop()

        # 平台的演示策略插件（模拟臂闭环用）
        env_lines = []
        if cfg.policy_discover_packages_path == _DEMO_PLUGIN:
            yield from self._upload(_demo_plugin_dir(), f"{workdir}/plugin", "上传演示策略插件")
            env_lines.append(f"export PYTHONPATH={_q(workdir + '/plugin')}:$PYTHONPATH")
        self._check_stop()

        run_dir = self._remote_dir
        cmd = build_training_command(
            cfg, f"{run_dir}/run", "python", job_target=JobTarget(runner="ssh_cloud")
        )
        script = "\n".join(
            [
                "#!/usr/bin/env bash",
                "# 平台生成：云端训练脚本。手动重跑：bash run.sh > train.log 2>&1",
                f"cd {_q(run_dir)}",
                *([ssh.activate] if ssh.activate.strip() else []),
                "export PYTHONUNBUFFERED=1",
                *env_lines,
                'echo "[lelab] python: $(command -v python)"',
                shlex.join(cmd) + " &",
                "echo $! > pypid",
                "wait $!",
                "code=$?",
                "echo $code > exit_code",
                "exit $code",
                "",
            ]
        )
        r = _ssh_run(
            ssh,
            f"mkdir -p {_q(run_dir)} && cat > {_q(run_dir + '/run.sh')}",
            stdin=script.encode("utf-8"),
        )
        if r["code"] != 0:
            raise _fail(r, "上传 run.sh ")
        self._check_stop()
        launch = (
            f"cd {_q(run_dir)} && rm -f exit_code pypid && : > train.log && "
            "(nohup bash -l run.sh >> train.log 2>&1 < /dev/null & echo $! > pid) && sleep 1 && echo PID=$(cat pid)"
        )
        r = _ssh_run(ssh, launch, timeout=30)
        if r["code"] != 0 or "PID=" not in r["stdout"]:
            raise _fail(r, "启动云端训练")
        self._launched = True
        self._save_offset(0)
        yield f"{TAG} 云端训练已启动（{run_dir}，{r['stdout'].strip()}）。断线或关掉本机平台都不影响它"
        yield f"{TAG} 命令：{shlex.join(cmd)}"

    # ---------------------------------------------------------- 跟日志
    def _load_offset(self) -> int:
        with contextlib.suppress(Exception):
            return int(self._offset_path.read_text().strip())
        return 0

    def _save_offset(self, n: int) -> None:
        with contextlib.suppress(Exception):
            self._offset_path.write_text(str(n))

    def _tail_once(self, offset: int, follow: bool) -> Iterator[tuple[str, int]]:
        """一次 ssh tail，吐 (行, 读到这一行末尾时的字节位置)。follow=True 时跟到训练进程结束为止。"""
        rd = _q(self._remote_dir or "")
        if follow:
            # tail -f 在后台，前台每 2 秒看一眼 run.sh 还在不在；它退出后再等 1 秒让 tail 吐完最后几行
            script = (
                f"cd {rd} || exit 3; "
                f"tail -c +{offset + 1} -f train.log & T=$!; "
                "while [ -f pid ] && kill -0 $(cat pid) 2>/dev/null; do sleep 2; done; "
                "sleep 1; kill $T 2>/dev/null; wait $T 2>/dev/null; exit 0"
            )
        else:
            script = f"cd {rd} || exit 3; tail -c +{offset + 1} train.log"
        cmd = [*_ssh_base(self._ssh), f"bash -lc {shlex.quote(script)}"]
        proc = _popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._register(proc)
        buf = b""
        pos = offset
        try:
            assert proc.stdout is not None
            while True:
                chunk = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
                if not chunk:
                    break
                buf += chunk
                # tqdm 用 \r 刷新同一行，按 \r 和 \n 都切
                while True:
                    m = re.search(rb"[\r\n]", buf)
                    if m is None:
                        break
                    piece, buf = buf[: m.start()], buf[m.end() :]
                    pos += len(piece) + 1
                    yield piece.decode("utf-8", "replace"), pos
        finally:
            self._register(None)
            kill_tree(proc)
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)

    def _status(self) -> dict | None:
        rd = _q(self._remote_dir or "")
        script = (
            f"cd {rd} || exit 3; "
            "if [ -f exit_code ]; then echo EXIT=$(cat exit_code); "
            "elif [ -f pid ] && kill -0 $(cat pid) 2>/dev/null; then echo ALIVE; else echo GONE; fi; "
            "echo SIZE=$(wc -c < train.log 2>/dev/null || echo 0); "
            "echo CKPTS=$(ls run/checkpoints 2>/dev/null | tr '\\n' ' ')"
        )
        try:
            r = _ssh_run(self._ssh, script, timeout=30)
        except Exception as exc:
            return {"error": str(exc)}
        if r["code"] != 0:
            return {
                "error": (r["stderr"] or r["stdout"] or f"退出码 {r['code']}").strip()[-300:],
                "code": r["code"],
            }
        st: dict = {"state": "gone"}
        for line in r["stdout"].splitlines():
            line = line.strip()
            if line.startswith("EXIT="):
                st["state"] = "exited"
                with contextlib.suppress(ValueError):
                    st["exit"] = int(line[5:].strip())
            elif line == "ALIVE":
                st["state"] = "alive"
            elif line.startswith("SIZE="):
                with contextlib.suppress(ValueError):
                    st["size"] = int(line[5:].strip())
            elif line.startswith("CKPTS="):
                st["ckpts"] = sorted(x for x in line[6:].split() if x.isdigit())
        return st

    def _follow(self) -> Iterator[str]:
        offset = self._load_offset()
        backoff = 2.0
        last_save = 0.0
        while True:
            got = False
            try:
                for line, pos in self._tail_once(offset, follow=True):
                    got = True
                    offset = pos
                    if time.monotonic() - last_save > 1.0:
                        self._save_offset(offset)
                        last_save = time.monotonic()
                    yield line
            except Exception as exc:  # pragma: no cover — 网络层异常
                logger.warning("tail failed: %s", exc)
            self._save_offset(offset)
            if got:
                backoff = 2.0
            st = self._status()
            if st is None or "error" in st:
                if st and st.get("code") == 3:
                    self._rc = 1
                    self._error = f"云端找不到运行目录 {self._remote_dir}（实例换了 / 目录被删了？）"
                    yield f"{TAG} {self._error}"
                    return
                if self._stop_requested:
                    self._rc = -15
                    yield f"{TAG} 已停止。{self._error or ''}"
                    return
                yield f"{TAG} 连不上云端（{(st or {}).get('error', '')[-160:]}），{backoff:.0f} 秒后重连。云端训练不受影响"
                self._sleep(backoff)
                backoff = min(_BACKOFF_MAX_S, backoff * 2)
                continue
            if st.get("ckpts"):
                for c in st["ckpts"]:
                    if c not in self._ckpts:
                        self._ckpts.append(c)
                self._ckpts.sort()
            if st["state"] == "alive":
                if self._stop_requested:
                    # 已发了 kill，等它退出
                    self._sleep(2.0)
                # 训练还在，只是 ssh 断了：重连接着读
                continue
            # 训练进程已结束：把剩下的日志读完
            if st.get("size", 0) > offset:
                with contextlib.suppress(Exception):
                    for line, pos in self._tail_once(offset, follow=False):
                        offset = pos
                        yield line
                self._save_offset(offset)
            if st["state"] == "exited":
                code = st.get("exit", 1)
                if self._stop_requested:
                    self._rc = -15
                    yield f"{TAG} 已停止云端训练（退出码 {code}）"
                    return
                if code == 0 and self._fetch_final and self._ckpts:
                    try:
                        yield from self._fetch_last()
                    except Exception as exc:
                        yield f"{TAG} 自动取回失败：{exc}。可以在任务卡上手动点「取回本机」"
                self._rc = code
                if code != 0:
                    self._error = f"云端训练退出码 {code}，看上面的日志"
                yield f"{TAG} 云端训练结束，退出码 {code}"
                return
            # gone：run.sh 自己也没了（实例关机 / 重启 / 被手动杀）
            self._rc = -15 if self._stop_requested else 1
            if not self._stop_requested:
                self._error = "云端训练进程不见了（实例关机、重启，或被手动杀掉）"
            yield f"{TAG} {'已停止' if self._stop_requested else self._error}"
            return

    def _fetch_last(self) -> Iterator[str]:
        name = sorted(self._ckpts)[-1]
        remote = f"{self._remote_dir}/run/checkpoints/{name}/pretrained_model"
        local = self._local_output_dir / "checkpoints" / name / "pretrained_model"
        total = remote_size(self._ssh, remote)
        yield f"{TAG} 自动取回最后一个检查点 {name} → {local}"
        yield from self._with_progress(
            f"取回检查点 {name}",
            total,
            lambda cb: fetch_dir(self._ssh, remote, local, on_bytes=cb, register=self._register),
        )
        self._fetched.append(name)


def _demo_plugin_dir() -> Path:
    """演示策略插件打成 plugin/lelab/inference/demo 的样子（云端不用装 lelab）。"""
    import shutil

    src = Path(__file__).resolve().parents[1] / "inference" / "demo"
    out = inference_dir().parent / "cloud_plugin"
    pkg = out / "lelab" / "inference" / "demo"
    shutil.rmtree(out, ignore_errors=True)
    pkg.mkdir(parents=True, exist_ok=True)
    for name in ("lelab/__init__.py", "lelab/inference/__init__.py"):
        (out / name).write_text("", encoding="utf-8")
        os.utime(out / name, (0, 0))  # 固定时间：指纹不变，云端已有就不重传
    for f in sorted(src.glob("*.py")):
        shutil.copy2(f, pkg / f.name)
    return out
