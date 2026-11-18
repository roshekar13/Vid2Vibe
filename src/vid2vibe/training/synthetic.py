"""Synthetic data roots and reduced-size model configs for smoke tests.

Everything produced here is random tensors with correct shapes and metadata. It
exercises plumbing (manifests, dataloader, training, checkpoints, sampling) and
says nothing about model quality. Never point a real run at a synthetic root.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import yaml

from ..common import contracts as C
from ..common.config import VariantConfig, config_from_dict, config_to_dict, load_variant_config
from ..data.artifacts import artifact_relpath, save_artifact, save_json
from ..data.config import DataConfig
from ..data.manifest import ManifestRecord, write_manifest

SYNTHETIC_TAG = "SYNTHETIC SMOKE DATA - not training data, not a research result"


def synthetic_id(i: int, prefix: str = "syn") -> str:
    vid = f"{prefix}{i:0{11 - len(prefix)}d}"
    assert len(vid) == 11
    return vid


def tiny_variant_config(variant: C.Variant, *, width: int = 64, depth: int = 2, heads: int = 2,
                        feature_dim: int = 512) -> VariantConfig:
    """The real variant config with a reduced DiT (for fast CPU mechanics tests only)."""
    data = config_to_dict(load_variant_config(variant))
    data["dit"].update({"depth": depth, "embed_dim": width, "num_heads": heads, "cond_token_dim": width})
    data["conditioning"]["clip_feature_dim"] = feature_dim
    if variant is C.Variant.D_TEMPORAL:
        data["conditioning"]["temporal_branch"]["hidden_channels"] = 16
    return config_from_dict(data, source=f"tiny:{variant.value}")


def write_synthetic_root(root: Path, *, num_train: int = 6, num_val: int = 2, feature_dim: int = 512,
                         seed: int = 0, bench_ids: Tuple[str, ...] = ("benchAAAAAA",)) -> Dict[str, object]:
    """Create manifests and artifacts for ``num_train`` + ``num_val`` synthetic crops under ``root``."""
    root = Path(root)
    g = torch.Generator().manual_seed(seed)
    spec = C.TemporalTrackSpec()
    cfg = DataConfig()
    out: Dict[str, List[ManifestRecord]] = {"train": [], "val": []}
    index = 0
    for split, count in (("train", num_train), ("val", num_val)):
        derived = cfg.derived.train_root
        for _ in range(count):
            vid = synthetic_id(index)
            index += 1
            start = 12.5
            cid = f"{vid}_{int(round(start * 1000)):08d}"
            artifacts = {kind: f"{derived}/{artifact_relpath(kind, cid)}"
                         for kind in ("latent", "clip_sequence", "clip_global", "temporal_track")}
            base = {"crop_id": cid, "video_id": vid, "crop_start_s": start, "crop_duration_s": 30.0,
                    "synthetic": SYNTHETIC_TAG}
            save_artifact(root / artifacts["latent"], torch.randn(64, 645, generator=g).half(),
                          {**base, "kind": "latent", "rate_hz": C.LATENT_RATE_HZ, "num_frames": 645})
            save_artifact(root / artifacts["clip_sequence"], torch.randn(60, feature_dim, generator=g).half(),
                          {**base, "kind": "clip_sequence", "fps": 2.0, "num_frames": 60})
            save_artifact(root / artifacts["clip_global"], torch.randn(32, feature_dim, generator=g).half(),
                          {**base, "kind": "clip_global", "num_frames": 32})
            save_artifact(root / artifacts["temporal_track"], torch.rand(2, 645, generator=g),
                          {**base, "kind": "temporal_track", "rate_hz": C.LATENT_RATE_HZ, "num_frames": 645,
                           "track_spec": spec.as_metadata()})
            out[split].append(ManifestRecord(
                crop_id=cid, video_id=vid, split=split, video_path=f"synthetic/{vid}.mp4",
                source_duration_s=60.0, crop_start_s=start, source_fps=24.0, audio_path=None, artifacts=artifacts))
    manifests = root / cfg.derived.manifests_dir
    write_manifest(out["train"], manifests / "train.jsonl")
    write_manifest(out["val"], manifests / "val.jsonl")
    bench_list = root / cfg.sources.bench_ids
    bench_list.parent.mkdir(parents=True, exist_ok=True)
    bench_list.write_text("\n".join(bench_ids) + "\n", encoding="utf-8")
    save_json(root / "SYNTHETIC_README.json", {"warning": SYNTHETIC_TAG})
    return {"records": out, "manifests_dir": manifests}


def tiny_train_config_dict(base: dict, *, steps: int = 2) -> dict:
    data = copy.deepcopy(base)
    data["batch"].update({"micro_batch_size": 2, "grad_accum_steps": 2, "num_workers": 0})
    data["budget"]["max_steps"] = steps
    data["validation"].update({"every_steps": 1, "batch_size": 2})
    data["checkpoint"].update({"every_steps": 1, "keep_last": 2})
    data["logging"]["every_steps"] = 1
    data["precision"] = "fp32"
    data["device"] = "cpu"
    return data


def dump_yaml(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path
