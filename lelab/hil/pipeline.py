"""M4 续训流水线（在网页后端进程里跑，不碰机械臂）：合并 → 微调 → 部署新模型 → 再跑一轮。

- 合并：每个接管数据集先去掉 intervention 列（LeRobot dataset_tools.remove_feature，等价 lerobot-edit-dataset
  --operation.type=remove_feature），再和原示教集合并（merge_datasets，等价 --operation.type=merge）。
  在后台线程里做，页面轮询进度。
- 微调：交给 LeLab 原有的训练任务系统（jobs.py：本机子进程、实时日志和 loss 曲线、自动存检查点），
  只是多了 --policy.path=<当前模型>，从当前模型继续训，而不是从头训。
  微调可以选「在云端」：用这个档案推理中心「云端」里的 SSH 设置，把合并好的数据集和当前模型传上去，
  在云端跑同一条 lerobot-train（runners/ssh_cloud.py）。
- 部署：把推理设置里的模型换成微调出来的检查点，开新一轮。推理位置是云端、而且微调也在同一台云端机器上跑的，
  直接用云端的检查点路径，不用取回。
每一步都记进闭环文件（store.loop），页面据此画"数据和模型的版本关系图"。
"""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from . import store

logger = logging.getLogger(__name__)


# ================================================================== 数据集信息
def dataset_dir(repo_id: str) -> Path:
    from ..episode_media import resolve_dataset_dir

    return resolve_dataset_dir(repo_id)


def dataset_info(repo_id: str) -> dict[str, Any]:
    """读 meta/info.json：条数、帧数、fps、特征、是否带 intervention 列。"""
    from ..episode_media import read_info

    d = dataset_dir(repo_id)
    info = read_info(d)
    feats = info.get("features") or {}
    return {
        "repo_id": repo_id,
        "root": str(d),
        "episodes": int(info.get("total_episodes") or 0),
        "frames": int(info.get("total_frames") or 0),
        "fps": info.get("fps"),
        "robot_type": info.get("robot_type"),
        "cameras": sorted(
            k.removeprefix("observation.images.") for k in feats if k.startswith("observation.images.")
        ),
        "has_intervention": "intervention" in feats,
        "features": {k: {"dtype": v.get("dtype"), "shape": v.get("shape")} for k, v in feats.items()},
    }


def intervention_frames(repo_id: str) -> int | None:
    """数据集里 intervention=True 的帧数（读 parquet，不加载视频）。"""
    try:
        import pandas as pd

        d = dataset_dir(repo_id)
        n = 0
        for p in sorted((d / "data").rglob("*.parquet")):
            df = pd.read_parquet(p, columns=["intervention"])
            col = df["intervention"]
            n += int(sum(bool(v[0]) if hasattr(v, "__len__") else bool(v) for v in col))
        return n
    except Exception:
        return None


_SKIP_FEATS = {"intervention", "timestamp", "frame_index", "episode_index", "index", "task_index"}


def check_compatible(repo_ids: list[str]) -> list[str]:
    """合并前检查：fps、robot_type、特征（去掉 intervention 后）必须一致。返回问题列表（空 = 可以合并）。"""
    problems: list[str] = []
    infos = []
    for r in repo_ids:
        try:
            infos.append(dataset_info(r))
        except Exception as e:
            problems.append(f"{r}：读不到（{e}）")
    if problems or len(infos) < 2:
        return problems
    ref = infos[0]
    ref_feats = {k: v for k, v in ref["features"].items() if k not in _SKIP_FEATS}
    for inf in infos[1:]:
        if inf["fps"] != ref["fps"]:
            problems.append(f"{inf['repo_id']} 的 fps 是 {inf['fps']}，{ref['repo_id']} 是 {ref['fps']}")
        if (inf["robot_type"] or "") != (ref["robot_type"] or ""):
            problems.append(
                f"{inf['repo_id']} 的机器人类型是 {inf['robot_type']}，{ref['repo_id']} 是 {ref['robot_type']}"
            )
        feats = {k: v for k, v in inf["features"].items() if k not in _SKIP_FEATS}
        if set(feats) != set(ref_feats):
            only_a = sorted(set(ref_feats) - set(feats))
            only_b = sorted(set(feats) - set(ref_feats))
            problems.append(
                f"{inf['repo_id']} 和 {ref['repo_id']} 的特征不一样"
                + (f"（缺 {', '.join(only_a)}）" if only_a else "")
                + (f"（多 {', '.join(only_b)}）" if only_b else "")
                + "。相机名和分辨率要和原示教集一致"
            )
        else:
            for k, v in feats.items():
                if list(v.get("shape") or []) != list(ref_feats[k].get("shape") or []):
                    problems.append(
                        f"{k} 的形状不一样：{inf['repo_id']} {v.get('shape')}，{ref['repo_id']} {ref_feats[k].get('shape')}"
                    )
    return problems


# ================================================================== 合并任务
class MergeJob:
    def __init__(self, profile: str, round_index: int, sources: list[str], output_name: str):
        self.profile = profile
        self.round_index = round_index
        self.sources = sources
        self.output_name = output_name
        self.repo_id = f"local/{output_name}"
        self.state = "running"  # running → done | failed
        self.steps: list[dict] = []
        self.error: str | None = None
        self.result: dict | None = None
        self.started_at = time.time()
        self.ended_at: float | None = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="hil-merge")

    def start(self) -> None:
        self._thread.start()

    def _step(self, msg: str) -> None:
        self.steps.append({"t": round(time.time() - self.started_at, 1), "msg": msg})
        logger.info("[hil-merge] %s", msg)

    def _run(self) -> None:
        from lerobot.datasets.dataset_tools import merge_datasets, remove_feature
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        from ..episode_media import ensure_episode_index, lerobot_cache_root

        staging = store.hil_dir() / "staging" / f"{self.output_name}-{int(time.time())}"
        out_dir = lerobot_cache_root() / self.repo_id
        try:
            if out_dir.exists():
                raise ValueError(f"已经有同名数据集 {self.repo_id}")
            datasets = []
            n_hil = 0
            interv = 0
            for r in self.sources:
                ensure_episode_index(r)
                info = dataset_info(r)
                ds = LeRobotDataset(repo_id=r, root=info["root"])
                if info["has_intervention"]:
                    n_hil += 1
                    k = intervention_frames(r)
                    interv += k or 0
                    self._step(f"去掉 intervention 列：{r}（{info['episodes']} 条，其中人工纠正帧 {k}）")
                    clean_id = f"local/{store.slug(r.split('/')[-1])}_clean"
                    ds = remove_feature(ds, ["intervention"], output_dir=staging / clean_id, repo_id=clean_id)
                else:
                    self._step(f"原示教集：{r}（{info['episodes']} 条，{info['frames']} 帧）")
                datasets.append(ds)
            self._step(f"合并 {len(datasets)} 个数据集 → {self.repo_id}")
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = staging / "merged"
            merged = merge_datasets(datasets, output_repo_id=self.repo_id, output_dir=tmp_out)
            n_ep, n_fr = merged.num_episodes, merged.num_frames
            del merged
            shutil.move(str(tmp_out), str(out_dir))
            self._step(f"完成：{n_ep} 条，{n_fr} 帧")
            self.result = {
                "repo_id": self.repo_id,
                "root": str(out_dir),
                "sources": list(self.sources),
                "episodes": n_ep,
                "frames": n_fr,
                "hil_datasets": n_hil,
                "intervention_frames": interv,
                "created_at": time.time(),
            }
            loop = store.load_loop(self.profile)
            for rnd in loop["rounds"]:
                if rnd["index"] == self.round_index:
                    rnd["merged"] = self.result
            store.save_loop(self.profile, loop)
            self.state = "done"
        except Exception as e:
            logger.error("合并失败：%s\n%s", e, traceback.format_exc())
            self.error = f"{type(e).__name__}: {e}"
            self._step(f"失败：{self.error}")
            self.state = "failed"
        finally:
            self.ended_at = time.time()
            shutil.rmtree(staging, ignore_errors=True)

    def status(self) -> dict:
        return {
            "profile": self.profile,
            "round": self.round_index,
            "repo_id": self.repo_id,
            "state": self.state,
            "steps": self.steps,
            "error": self.error,
            "result": self.result,
            "elapsed_s": round((self.ended_at or time.time()) - self.started_at, 1),
        }


_merge_job: MergeJob | None = None
_merge_lock = threading.Lock()


def start_merge(profile: str, round_index: int, sources: list[str], output_name: str) -> MergeJob:
    global _merge_job
    with _merge_lock:
        if _merge_job is not None and _merge_job.state == "running":
            raise RuntimeError("上一次合并还没结束")
        problems = check_compatible(sources)
        if problems:
            raise ValueError("；".join(problems))
        job = MergeJob(profile, round_index, sources, output_name)
        _merge_job = job
        job.start()
        return job


def merge_status() -> dict | None:
    return _merge_job.status() if _merge_job is not None else None


# ================================================================== 微调
def checkpoint_type(path: str) -> str | None:
    try:
        cfg = json.loads((Path(path).expanduser() / "config.json").read_text(encoding="utf-8"))
        return cfg.get("type")
    except Exception:
        return None


def build_finetune_request(
    *,
    checkpoint: str,
    dataset_repo_id: str,
    dataset_root: str,
    steps: int,
    batch_size: int,
    num_workers: int,
    device: str | None,
    lr: float | None,
    precision: str = "auto",
    policy_type: str | None = None,
):
    from ..train import TrainingRequest

    ptype = policy_type or checkpoint_type(checkpoint) or "model"
    is_demo = ptype == "lelab_demo"
    return TrainingRequest(
        dataset_repo_id=dataset_repo_id,
        dataset_root=dataset_root,
        policy_type=ptype,
        policy_path=checkpoint,
        policy_discover_packages_path="lelab.inference.demo" if is_demo else None,
        steps=steps,
        batch_size=batch_size,
        num_workers=num_workers,
        log_freq=max(1, min(250, steps // 20 or 1)),
        save_freq=steps,
        policy_device=device,
        policy_precision=precision,
        optimizer_type=None,  # 用策略自带的训练预设（lerobot-train 的 use_policy_training_preset）
        optimizer_lr=lr,
        job_name=f"hil_{ptype}",
    )


def start_finetune(
    profile: str,
    round_index: int,
    *,
    steps: int,
    batch_size: int,
    num_workers: int,
    device: str | None,
    lr: float | None,
    precision: str = "auto",
    where: str = "local",
    fetch_final: bool | None = None,
) -> dict:
    """where="local"：本机训练任务；where="cloud"：在这个档案推理中心「云端」那台机器上训练（SSH）。
    fetch_final=None 时：推理位置是云端就不取回（云端推理直接用），否则训练完自动取回最后一个检查点。"""
    from ..jobs import JobTarget, job_registry

    loop = store.load_loop(profile)
    rnd = next((r for r in loop["rounds"] if r["index"] == round_index), None)
    if rnd is None:
        raise ValueError(f"没有第 {round_index} 轮")
    merged = rnd.get("merged")
    if not merged:
        raise ValueError("这一轮还没合并数据集：先点「合并」")
    target = None
    ptype = checkpoint_type(rnd["checkpoint"])
    if where == "cloud":
        from ..control import profiles as _profiles
        from ..inference.settings import load_settings

        prof = _profiles.load_profile(profile)
        inf = load_settings(prof.name, prof.backend, prof.extensions)
        if not inf.ssh.host.strip():
            raise ValueError("还没填云端：先在推理中心「云端」里填 SSH 主机、激活命令和工作目录")
        if ptype is None:
            # 当前模型不是本机目录：多半是云端推理用的云端路径，去云端读它的类型
            from ..runners.ssh_cloud import remote_policy_type

            ptype = remote_policy_type(inf.ssh, rnd["checkpoint"])
            if ptype is None:
                raise ValueError(f"本机和云端都读不到当前模型的 config.json：{rnd['checkpoint']}")
        target = JobTarget(
            runner="ssh_cloud",
            ssh=inf.ssh,
            fetch_final=(inf.location != "cloud") if fetch_final is None else fetch_final,
        )
    elif not ptype:
        raise ValueError(
            f"当前模型不是本机检查点目录（{rnd['checkpoint']}），不能在本机微调；可以选「在云端微调」"
        )
    req = build_finetune_request(
        checkpoint=rnd["checkpoint"],
        dataset_repo_id=merged["repo_id"],
        dataset_root=merged["root"],
        steps=steps,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        lr=lr,
        precision=precision,
        policy_type=ptype,
    )
    record = job_registry.start(req, target)
    rnd["train"] = {
        "where": where,
        "host": target.ssh.host if target else None,
        "job_id": record.id,
        "steps": steps,
        "batch_size": batch_size,
        "precision": precision,
        "started_at": time.time(),
        "dataset": merged["repo_id"],
        "from_checkpoint": rnd["checkpoint"],
    }
    store.save_loop(profile, loop)
    return {"job_id": record.id, "round": round_index}


def train_status(job_id: str) -> dict:
    from ..jobs import job_registry

    rec = job_registry.get(job_id)
    ckpts = []
    with contextlib.suppress(Exception):
        ckpts = [c.model_dump() for c in job_registry.list_checkpoints(job_id)]
    return {
        "job_id": job_id,
        "runner": getattr(rec, "runner", None),
        "host": rec.ssh.host if getattr(rec, "ssh", None) else None,
        "state": str(getattr(rec, "state", "")),
        "metrics": rec.metrics.model_dump() if getattr(rec, "metrics", None) else None,
        "checkpoints": ckpts,
        "output_dir": getattr(rec, "output_dir", None),
    }


# ================================================================== 部署
def deploy(profile_name: str, round_index: int, checkpoint: str | None = None) -> dict:
    """把推理设置的模型换成这一轮微调出来的检查点，开下一轮。"""
    from ..control import profiles as _profiles
    from ..inference.settings import load_settings, save_settings

    prof = _profiles.load_profile(profile_name)
    loop = store.load_loop(profile_name)
    rnd = next((r for r in loop["rounds"] if r["index"] == round_index), None)
    if rnd is None:
        raise ValueError(f"没有第 {round_index} 轮")
    s = load_settings(prof.name, prof.backend, prof.extensions)
    on_cloud = False  # 部署的是云端路径（推理位置是云端，模型就在那台机器上）
    if checkpoint is None:
        tr = rnd.get("train") or {}
        if not tr.get("job_id"):
            raise ValueError("这一轮还没有微调任务")
        st = train_status(tr["job_id"])
        if not st["checkpoints"]:
            raise ValueError("微调还没存出检查点（训练还在跑或失败了）")
        last = st["checkpoints"][-1]
        if last.get("remote_path") and s.location == "cloud":
            from ..jobs import job_registry
            from ..runners.ssh_cloud import same_machine

            if not same_machine(job_registry.get(tr["job_id"]).ssh, s.ssh):
                raise ValueError(
                    "微调用的云端机器和推理中心「云端」填的不是同一台：先在训练页把检查点「取回本机」，"
                    "或把推理中心的云端改成训练那台"
                )
            checkpoint = last["remote_path"]
            on_cloud = True
        elif last.get("source") == "ssh":
            raise ValueError("微调出来的检查点还在云端：推理位置是本机时，先在训练页点「取回本机」再部署")
        else:
            checkpoint = last["ref"]
    elif s.location == "cloud" and not Path(checkpoint).expanduser().exists():
        on_cloud = True  # 手动给的云端路径
    if not on_cloud and not (Path(checkpoint).expanduser() / "config.json").is_file():
        raise ValueError(f"不是检查点目录：{checkpoint}")
    old = s.checkpoint
    s.checkpoint = str(checkpoint)
    if s.is_remote:
        s.server.checkpoint = str(checkpoint)
    save_settings(prof.name, s)
    rnd["next_checkpoint"] = str(checkpoint)
    rnd["deployed_at"] = time.time()
    store.current_round(loop, str(checkpoint))
    store.save_loop(profile_name, loop)
    return {
        "checkpoint": str(checkpoint),
        "on_cloud": on_cloud,
        "previous": old,
        "remote": s.is_remote,
        "round": len(loop["rounds"]),
    }


# ================================================================== 版本关系 / 每轮统计
def loop_view(profile: str) -> dict:
    loop = store.load_loop(profile)
    sessions = store.list_sessions(profile)
    by_round: dict[int, list[dict]] = {}
    for s in sessions:
        by_round.setdefault(int(s.get("round") or 0), []).append(s)
    rounds = []
    for rnd in loop["rounds"]:
        ss = by_round.get(rnd["index"], [])
        n_int = sum((s.get("stats") or {}).get("interventions") or 0 for s in ss)
        auto = sum((s.get("stats") or {}).get("auto_s") or 0.0 for s in ss)
        corr = sum((s.get("stats") or {}).get("correction_s") or 0.0 for s in ss)
        eps = sum((s.get("stats") or {}).get("episodes") or 0 for s in ss)
        train = dict(rnd.get("train") or {})
        if train.get("job_id"):
            try:
                train.update(train_status(train["job_id"]))
            except Exception as e:
                train["state"] = f"找不到任务（{e}）"
        rounds.append(
            {
                **rnd,
                "train": train or None,
                "checkpoint_type": checkpoint_type(rnd["checkpoint"]),
                "sessions": [
                    {
                        "id": s["id"],
                        "dataset": s.get("dataset"),
                        "started_at": s.get("started_at"),
                        "finished": s.get("finished"),
                        "stats": s.get("stats"),
                        "record_mode": s.get("record_mode"),
                    }
                    for s in ss
                ],
                "summary": {
                    "sessions": len(ss),
                    "interventions": n_int,
                    "auto_s": round(auto, 1),
                    "correction_s": round(corr, 1),
                    "episodes": eps,
                    "mtbi_s": round(auto / n_int, 1) if n_int else None,
                    "per_min": round(n_int / (auto / 60.0), 2) if auto > 1 else None,
                    "autonomy": round(auto / (auto + corr), 3) if (auto + corr) > 0 else None,
                },
            }
        )
    return {"profile": profile, "base_dataset": loop.get("base_dataset"), "rounds": rounds}


# ================================================================== 模拟臂用的"原示教集"
def make_demo_dataset(
    repo_id: str,
    cameras: dict[str, tuple[int, int]],
    *,
    episodes: int = 6,
    fps: int = 30,
    noise_deg: float = 0.4,
    seed: int = 0,
    task: str = "把方块搬到右边",
) -> dict:
    """按演示策略的标准路线（不带缺陷、不绕路）生成一份完整示教集，当作模拟臂上的"原示教集"。
    格式和 LeLab / lerobot-record 录出来的一样（没有 intervention 列）。"""
    import numpy as np

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from ..episode_media import lerobot_cache_root
    from ..inference.cameras import SimCamera
    from ..inference.demo.modeling_lelab_demo import TABLE_N, _build_tables
    from ..inference.settings import CameraSpec
    from .recorder import ROBOT_TYPE, STATE_NAMES, build_features

    root = lerobot_cache_root() / repo_id
    if root.exists():
        raise ValueError(f"已经有同名数据集 {repo_id}")
    feats = build_features(cameras)
    feats.pop("intervention", None)
    ds = LeRobotDataset.create(
        repo_id,
        fps,
        root=root,
        robot_type=ROBOT_TYPE,
        features=feats,
        use_videos=True,
        image_writer_threads=4 * max(1, len(cameras)),
    )
    cams = {
        n: SimCamera(CameraSpec(name=n, source="sim", width=w, height=h)) for n, (h, w) in cameras.items()
    }
    base, _off = _build_tables(0.0)
    rng = np.random.default_rng(seed)
    cycle = 10.0
    n = int(cycle * fps)
    for _ep in range(episodes):
        start = int(rng.integers(0, TABLE_N // 8))
        for i in range(n):
            u = (start + i * TABLE_N / n) % TABLE_N
            u1 = (start + (i + 1) * TABLE_N / n) % TABLE_N
            q = base[int(u)].numpy() + rng.normal(0.0, noise_deg, 6)
            a = base[int(u1)].numpy()
            qd = {k: float(v) for k, v in zip(STATE_NAMES, q, strict=True)}
            frame = {
                "observation.state": q.astype(np.float32),
                "action": a.astype(np.float32),
                "task": task,
            }
            for name, cam in cams.items():
                cam.set_joints(qd)
                frame[f"observation.images.{name}"] = cam.read()
            ds.add_frame(frame)
        ds.save_episode(parallel_encoding=False)
    ds.finalize()
    return {"repo_id": repo_id, "root": str(root), "episodes": ds.num_episodes, "frames": ds.num_frames}
