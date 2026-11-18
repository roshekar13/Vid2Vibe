"""Manifest-driven dataset for training, validation, and conditioning-only inference.

The dataset reads precomputed artifacts only. It never downloads media and never
runs a feature extractor; a missing or misaligned artifact raises an error naming
the crop. ``check_on_init=True`` (the default) stats every required file up front,
so a training job fails in seconds instead of hours in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import torch
from torch.utils.data import Dataset

from ..common import contracts as C
from .artifacts import load_artifact, validate_crop_artifact
from .config import DataConfig
from .manifest import CONDITIONING_KINDS, REQUIRED_KINDS, ManifestRecord, read_manifest, require_artifacts

_BATCH_KEY = {"latent": "audio_latent", "clip_sequence": "clip_sequence", "clip_global": "clip_global",
              "temporal_track": "temporal_track"}


class ManifestDataset(Dataset):
    """Items: ``{"crop_id", "crop_start_s", "audio_latent"?, "clip_global" | "clip_sequence", "temporal_track"?}``."""

    def __init__(
        self,
        records_or_path: Union[Sequence[ManifestRecord], Path, str],
        variant: Union[C.Variant, str],
        data_cfg: DataConfig,
        *,
        feature_dim: int,
        with_latents: bool = True,
        check_on_init: bool = True,
        environ: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.variant = C.Variant.parse(variant)
        self.records: List[ManifestRecord] = (
            read_manifest(Path(records_or_path)) if isinstance(records_or_path, (str, Path)) else list(records_or_path)
        )
        if not self.records:
            raise C.ContractError("dataset needs at least one manifest record")
        self.data_cfg = data_cfg
        self.feature_dim = int(feature_dim)
        self.environ = environ
        self.kinds = REQUIRED_KINDS[self.variant] if with_latents else CONDITIONING_KINDS[self.variant]
        if check_on_init:
            require_artifacts(self.records, self.kinds, data_cfg, environ, context=f"{self.variant.value} dataset: ")

    def __len__(self) -> int:
        return len(self.records)

    def load_item(self, record: ManifestRecord) -> Dict[str, Any]:
        item: Dict[str, Any] = {"crop_id": record.crop_id, "crop_start_s": record.crop_start_s}
        for kind in self.kinds:
            rel = record.artifacts.get(kind)
            if rel is None:
                raise C.MissingArtifactError(f"{record.crop_id}: manifest has no {kind} entry")
            path = self.data_cfg.resolve(rel, self.environ)
            data, meta = load_artifact(path)
            item[_BATCH_KEY[kind]] = validate_crop_artifact(
                kind, data, meta, crop_id=record.crop_id, crop_start_s=record.crop_start_s,
                feature_dim=self.feature_dim, source=rel,
            )
        return item

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.load_item(self.records[index])


def collate(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not items:
        raise C.ContractError("cannot collate an empty batch")
    keys = set(items[0])
    for item in items[1:]:
        if set(item) != keys:
            raise C.ContractError("batch items carry different fields")
    batch: Dict[str, Any] = {"crop_id": [it["crop_id"] for it in items],
                             "crop_start_s": torch.tensor([it["crop_start_s"] for it in items], dtype=torch.float64)}
    for key in sorted(keys - {"crop_id", "crop_start_s"}):
        batch[key] = torch.stack([it[key] for it in items])
    return batch


def conditioning_batch(batch: Mapping[str, Any]) -> Dict[str, Any]:
    """Only the tensors a conditioner may read (drops ids, timing scalars, and the target)."""
    return {k: v for k, v in batch.items() if k in ("clip_global", "clip_sequence", "temporal_track")}
