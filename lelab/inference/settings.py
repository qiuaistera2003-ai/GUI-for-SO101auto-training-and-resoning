"""推理中心的设置：模型、在哪跑、怎么跑、RTC 参数、相机。

每个档案一份，存在 ~/.cache/huggingface/lerobot/lelab_platform/inference/<档案名>.json。
（没有放进 Profile.extensions：会话连着的时候档案不能改，而推理设置要能随时调。
  如果档案的 extensions["inference"] 里有内容，第一次打开时用它当初始值。）

"在哪跑"（location）对应 LeRobot 的两种推理位置：
- local         本机进程内：LeRobot 的 sync / rtc 引擎，模型加载进控制进程（Windows 上就是用 4060）；
- local_server  本机的 lerobot-policy-server 子进程，经 Zenoh 连 127.0.0.1（崩了不拖垮控制进程，也用来验证远程链路）；
- cloud         云端（AutoDL）：SSH 隧道把云端 127.0.0.1:7447 映射到本机，再按远程推理连；
- lan           局域网 / Tailscale 里另一台机器上的 lerobot-policy-server，直接连它的地址。
后三种在 LeRobot 里都是 --inference.type=remote，只是 endpoint 不同。
"""

from __future__ import annotations

import json
import os
import re
import shlex
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
STATE_NAMES = [f"{j}.pos" for j in JOINTS]
DEFAULT_SEMANTICS = "so101-degrees-gripper-percent-v1"

Location = Literal["local", "local_server", "cloud", "lan"]


def inference_dir() -> Path:
    return Path(
        os.environ.get(
            "LELAB_PLATFORM_INFERENCE_DIR",
            os.path.expanduser("~/.cache/huggingface/lerobot/lelab_platform/inference"),
        )
    )


def checkpoints_dir() -> Path:
    """平台自己放检查点（演示模型、从云端拉回来的）的地方。"""
    return inference_dir() / "checkpoints"


class RTCSettings(BaseModel):
    """本机异步（--inference.type=rtc）和远程 RTC 共用。"""

    # False：本机后台线程异步出块，但不做 RTC 引导（"异步分块"，对照用）
    enabled: bool = True
    # RTC 引导覆盖多少步前缀（--inference.rtc.execution_horizon）
    execution_horizon: int = Field(10, ge=1, le=200)
    max_guidance_weight: float = Field(10.0, gt=0)
    prefix_attention_schedule: Literal["LINEAR", "EXP", "ONES", "ZEROS"] = "LINEAR"
    # 本机异步：队列还剩多少步时发起下一次推理（--inference.queue_threshold）。
    # 学案里的 s ≈ H − queue_threshold
    queue_threshold: int = Field(30, ge=0, le=500)


class RemoteSettings(BaseModel):
    """远程推理客户端（--inference.type=remote）。"""

    # 直接填的地址（lan 用）；local_server / cloud 由平台按端口自动生成
    endpoint: str = "tcp/127.0.0.1:7447"
    deployment: str = "so101"
    semantics: str = DEFAULT_SEMANTICS
    # chunk：普通分块；rtc_guided：服务器端做 RTC 引导
    mode: Literal["chunk", "rtc_guided"] = "chunk"
    chunk_merge: Literal["aligned", "append"] = "aligned"
    refill_seconds: float = Field(0.5, gt=0)
    blend_steps: int = Field(0, ge=0)
    blend_weight: float = Field(0.5, gt=0, le=1)
    # jpeg 省带宽（云端建议开）；raw 无损
    encoding: Literal["raw", "jpeg"] = "jpeg"
    jpeg_quality: int = Field(90, ge=1, le=100)
    handshake_timeout_s: float = Field(10.0, gt=0)
    action_timeout_s: float = Field(5.0, gt=0)
    startup_timeout_s: float = Field(20.0, gt=0)

    @field_validator("deployment")
    @classmethod
    def _seg(cls, v: str) -> str:
        if not re.match(r"^[A-Za-z0-9_.-]+$", v):
            raise ValueError("deployment 只能用字母、数字、下划线、点、连字符")
        return v


class ServerSettings(BaseModel):
    """推理服务器那一侧（本机服务进程或云端）。平台据此生成 server.yaml。"""

    # 服务器上的检查点路径（本机服务进程默认用"模型"里选的那个；云端要填云端上的路径）
    checkpoint: str = ""
    device: Literal["cuda", "cpu", "mps"] = "cuda"
    port: int = Field(7447, ge=1, le=65535)
    warmup_calls: int = Field(2, ge=1)
    action_deadline_s: float = Field(5.0, gt=0)
    idle_timeout_s: float = Field(10.0, gt=0)
    # 只用于 chunk 模式：服务器端切短每块执行步数（None = 用检查点的 n_action_steps）
    n_action_steps: int | None = None


class SSHSettings(BaseModel):
    """云端（AutoDL）：SSH 隧道 + 远程启动服务器。只支持密钥登录（平台不处理密码）。"""

    host: str = ""
    port: int = Field(22, ge=1, le=65535)
    user: str = "root"
    key_path: str = ""  # 空 = 用 ssh 默认密钥（~/.ssh/id_ed25519 等）
    local_port: int = Field(17447, ge=1, le=65535)
    # 云端启动服务器前执行的命令（激活环境），例如 "source /root/miniconda3/bin/activate lerobot07"
    activate: str = ""
    workdir: str = "/root/autodl-tmp/lelab"

    @classmethod
    def parse_command(cls, cmd: str) -> dict:
        """解析 AutoDL 控制台给的登录命令：ssh -p 12345 root@connect.xxx.seetacloud.com"""
        toks = shlex.split(cmd.strip())
        out: dict = {}
        if toks and toks[0].lower().endswith(("ssh", "ssh.exe")):
            toks = toks[1:]
        i = 0
        while i < len(toks):
            t = toks[i]
            if t == "-p" and i + 1 < len(toks):
                out["port"] = int(toks[i + 1])
                i += 2
                continue
            if t == "-i" and i + 1 < len(toks):
                out["key_path"] = toks[i + 1]
                i += 2
                continue
            if t.startswith("-"):
                i += 2 if t in ("-o", "-l", "-L", "-R") else 1
                continue
            if "@" in t:
                out["user"], out["host"] = t.split("@", 1)
            else:
                out["host"] = t
            i += 1
        if "host" not in out:
            raise ValueError("没在命令里找到 用户@主机")
        return out


class CameraSpec(BaseModel):
    """推理用的相机（名字要和检查点的 observation.images.<名字> 对上，或用 rename_map 映射）。"""

    name: str
    # sim：模拟画面（模拟臂 / 假总线档案）；opencv：真相机
    source: Literal["sim", "opencv"] = "sim"
    index_or_path: str = "0"
    width: int = Field(320, ge=16, le=4096)
    height: int = Field(240, ge=16, le=4096)
    fps: int = Field(30, ge=1, le=120)
    fourcc: str | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not re.match(r"^[A-Za-z0-9_]+$", v):
            raise ValueError("相机名只能用字母、数字、下划线")
        return v


class InferenceSettings(BaseModel):
    # 本机检查点目录，或 Hugging Face 仓库名（会下载）。远程推理时只用来显示和生成服务器配置
    checkpoint: str = ""
    location: Location = "local"
    # 本机进程内的执行方式：sync = 停下来想；rtc = 后台线程边走边想（rtc.enabled=False 时不做引导）
    engine: Literal["sync", "rtc"] = "rtc"
    device: Literal["auto", "cuda", "cpu", "mps"] = "auto"
    # 模型精度：auto = 跟检查点保存的；fp32 = 32 位；half = 16 位（大模型 bfloat16 参数，小模型 AMP）。
    # 具体怎么落地、什么时候不生效见 lelab/precision.py
    precision: Literal["auto", "fp32", "half"] = "auto"
    task: str = ""
    rtc: RTCSettings = Field(default_factory=RTCSettings)
    remote: RemoteSettings = Field(default_factory=RemoteSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    ssh: SSHSettings = Field(default_factory=SSHSettings)
    cameras: list[CameraSpec] = Field(default_factory=list)
    # 机器人相机名 → 检查点相机名，例如 {"observation.images.scene": "observation.images.front"}
    rename_map: dict[str, str] = Field(default_factory=dict)
    max_observation_age_s: float = Field(5.0, gt=0)
    action_starvation_grace_s: float = Field(1.0, ge=0)
    # 推理被浏览器暂停后继续时，是否先清空旧动作块（建议开：旧块是按暂停前的画面算的）
    reset_on_resume: bool = True

    @property
    def is_remote(self) -> bool:
        return self.location != "local"

    def effective_endpoint(self) -> str:
        if self.location == "local_server":
            return f"tcp/127.0.0.1:{self.server.port}"
        if self.location == "cloud":
            return f"tcp/127.0.0.1:{self.ssh.local_port}"
        return self.remote.endpoint

    def precision_plan(self, policy_type: str | None = None):
        """这套设置下精度实际怎么用（lelab.precision.PrecisionPlan）。

        policy_type 不给时从本机检查点的 config.json 读；云端检查点在云端，本机读不到就是 None。
        """
        from ..precision import inference_plan

        if policy_type is None:
            path = {
                "local": self.checkpoint,
                "local_server": self.server.checkpoint or self.checkpoint,
                "cloud": self.server.checkpoint,
            }.get(self.location)
            policy_type = checkpoint_policy_type(path)
        device = self.resolved_device() if self.location == "local" else self.server.device
        return inference_plan(
            policy_type, self.precision, location=self.location, engine=self.engine, device=device
        )

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"


def checkpoint_policy_type(path: str | None) -> str | None:
    """本机检查点目录（或它的上一级 / pretrained_model）里 config.json 的 type；读不到返回 None。"""
    if not path:
        return None
    p = Path(path).expanduser()
    for cand in (p / "config.json", p / "pretrained_model" / "config.json"):
        try:
            t = json.loads(cand.read_text(encoding="utf-8")).get("type")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(t, str):
            return t
    return None


def default_settings(profile_name: str, backend: str, extensions: dict | None = None) -> InferenceSettings:
    base = (extensions or {}).get("inference")
    if isinstance(base, dict):
        try:
            return InferenceSettings.model_validate(base)
        except Exception:
            pass
    s = InferenceSettings()
    if backend in ("sim", "fakebus", "mujoco"):
        # 模拟臂：默认用演示模型 + 一路模拟相机（和演示检查点的 front 240x320 对上）
        # mujoco：同样的默认值，画面换成仿真场景里的 front 相机（cameras.MujocoCamera）
        s.checkpoint = str(checkpoints_dir() / "lelab-demo")
        s.cameras = [CameraSpec(name="front", source="sim", width=320, height=240)]
        s.task = "把方块搬到右边"
        s.server.device = "cpu"
    else:
        s.cameras = [
            CameraSpec(name="front", source="opencv", index_or_path="0", width=640, height=480),
            CameraSpec(name="wrist", source="opencv", index_or_path="1", width=640, height=480),
        ]
    return s


_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _path(profile_name: str) -> Path:
    if not _NAME_RE.match(profile_name):
        raise ValueError(f"非法档案名 {profile_name!r}")
    return inference_dir() / f"{profile_name}.json"


def load_settings(
    profile_name: str, backend: str = "sim", extensions: dict | None = None
) -> InferenceSettings:
    p = _path(profile_name)
    if p.exists():
        try:
            return InferenceSettings.model_validate_json(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return default_settings(profile_name, backend, extensions)


def save_settings(profile_name: str, settings: InferenceSettings) -> InferenceSettings:
    p = _path(profile_name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(settings.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp, p)
    return settings


# ------------------------------------------------------------------ RTC 预设
PRESETS: dict[str, dict] = {
    # 学案第 4 课：前缀拉得长、拉得紧 → 接缝顺，但对新画面反应慢一点
    "smooth": {
        "label": "平滑优先",
        "rtc": {"enabled": True, "execution_horizon": 20, "max_guidance_weight": 10.0, "queue_threshold": 30},
        "remote": {"mode": "rtc_guided", "refill_seconds": 1.0},
    },
    # 更早要新块、前缀短 → 更跟得上画面变化，接缝可能没那么顺
    "reactive": {
        "label": "反应优先",
        "rtc": {"enabled": True, "execution_horizon": 8, "max_guidance_weight": 5.0, "queue_threshold": 40},
        "remote": {"mode": "rtc_guided", "refill_seconds": 1.2},
    },
    # 对照组：异步出块但不做 RTC 引导（本机）/ 普通分块对齐（远程）
    "off": {
        "label": "关闭 RTC（对照）",
        "rtc": {"enabled": False, "queue_threshold": 30},
        "remote": {"mode": "chunk", "chunk_merge": "aligned", "refill_seconds": 0.5},
    },
}


def apply_preset(settings: InferenceSettings, preset: str) -> InferenceSettings:
    p = PRESETS.get(preset)
    if p is None:
        raise ValueError(f"没有预设 {preset!r}")
    data = settings.model_dump()
    data["rtc"].update(p["rtc"])
    data["remote"].update(p["remote"])
    return InferenceSettings.model_validate(data)
