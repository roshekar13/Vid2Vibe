"""Derived-artifact files: layout, on-disk format, and shape/timing validation.

Every per-crop artifact is a ``.pt`` file holding ``{"data": tensor, "meta": dict}``,
loaded with ``weights_only=True``. ``meta`` records what produced the tensor and
where it sits in time, so the dataloader can reject a stale or misaligned file
instead of training on it.

Layout under a derived root (``v2m_train/`` or ``v2m_bench/``)::

    latents/{crop_id}.pt                    [64, 645]  float16  (Stable Audio Open VAE)
    features/clip_sequence/{crop_id}.pt     [60, F]    float16  (CLIP at 2 FPS)
    features/clip_global/{crop_id}.pt       [32, F]    float16  (32 CLIP frames)
    features/temporal_track/{crop_id}.pt    [2, 645]   float32  (cut pulses, log motion)
    features/cuts/{video_id}.json           cut times over the whole video (TransNet V2)
    features/motion/{video_id}.pt           [N]        float32  (8 FPS log mean RAFT speed)
    audio/{video_id}.wav                    44.1 kHz stereo audio extracted from the video
    stems/{video_id}.wav                    Demucs "no_vocals" stem (the training target)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

from ..common import contracts as C

CROP_KINDS = ("latent", "clip_sequence", "clip_global", "temporal_track")
VIDEO_KINDS = ("cuts", "motion", "audio", "stem")

_RELPATH = {
    "latent": "latents/{key}.pt",
    "clip_sequence": "features/clip_sequence/{key}.pt",
    "clip_global": "features/clip_global/{key}.pt",
    "temporal_track": "features/temporal_track/{key}.pt",
    "cuts": "features/cuts/{key}.json",
    "motion": "features/motion/{key}.pt",
    "audio": "audio/{key}.wav",
    "stem": "stems/{key}.wav",
}


class ArtifactError(C.ContractError):
    """A derived artifact is malformed, misaligned, or inconsistent with its manifest record."""


def artifact_relpath(kind: str, key: str) -> str:
    if kind not in _RELPATH:
        raise ArtifactError(f"unknown artifact kind {kind!r}")
    return _RELPATH[kind].format(key=key)


def save_artifact(path: Path, data: torch.Tensor, meta: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"data": data.detach().cpu().contiguous(), "meta": dict(meta)}, tmp)
    tmp.replace(path)
    return path


def load_artifact(path: Path) -> Tuple[torch.Tensor, Dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise C.MissingArtifactError(f"artifact not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # corrupt or truncated file
        raise ArtifactError(f"cannot read artifact {path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, dict) or "data" not in payload or "meta" not in payload:
        raise ArtifactError(f"{path}: expected a dict with 'data' and 'meta'")
    if not isinstance(payload["data"], torch.Tensor):
        raise ArtifactError(f"{path}: 'data' is not a tensor")
    return payload["data"], dict(payload["meta"])


def save_json(path: Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)
    return path


def load_json(path: Path) -> Any:
    path = Path(path)
    if not path.is_file():
        raise C.MissingArtifactError(f"artifact not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"{path}: invalid JSON ({exc})") from exc


# --------------------------------------------------------------------------------------
# Validation of per-crop artifacts against the model contracts and the manifest
# --------------------------------------------------------------------------------------

_EXPECTED_SHAPES = {
    "latent": (C.LATENT_CHANNELS, C.LATENT_FRAMES),
    "clip_sequence": (C.SEQ_CLIP_TOKENS, None),
    "clip_global": (C.GLOBAL_CLIP_FRAMES, None),
    "temporal_track": (C.TEMPORAL_CHANNELS, C.LATENT_FRAMES),
}


def validate_crop_artifact(
    kind: str,
    data: torch.Tensor,
    meta: Mapping[str, Any],
    *,
    crop_id: str,
    crop_start_s: float,
    feature_dim: Optional[int] = None,
    source: str = "",
) -> torch.Tensor:
    """Check shape, dtype, finiteness, identity, and timing; return a float32 tensor."""
    where = f"{kind} artifact for {crop_id}{(' (' + source + ')') if source else ''}"
    if kind not in _EXPECTED_SHAPES:
        raise ArtifactError(f"{kind!r} is not a per-crop artifact")
    expected = list(_EXPECTED_SHAPES[kind])
    if kind in ("clip_sequence", "clip_global"):
        expected[1] = feature_dim
    if data.dim() != 2 or any(e is not None and g != e for g, e in zip(data.shape, expected)):
        raise ArtifactError(f"{where}: shape {list(data.shape)}, expected {expected}")
    if not torch.is_floating_point(data):
        raise ArtifactError(f"{where}: dtype {data.dtype} is not floating point")
    data = data.float()
    if not bool(torch.isfinite(data).all()):
        raise ArtifactError(f"{where}: contains NaN or Inf")
    if meta.get("kind") != kind:
        raise ArtifactError(f"{where}: meta.kind={meta.get('kind')!r}")
    if meta.get("crop_id") != crop_id:
        raise ArtifactError(f"{where}: meta.crop_id={meta.get('crop_id')!r} does not match the manifest")
    start = meta.get("crop_start_s")
    if start is None or not math.isclose(float(start), crop_start_s, abs_tol=1e-3):
        raise ArtifactError(f"{where}: crop_start_s {start} != manifest {crop_start_s} (stale or misaligned)")
    if kind in ("latent", "temporal_track"):
        rate = meta.get("rate_hz")
        if rate is None or not math.isclose(float(rate), C.LATENT_RATE_HZ, rel_tol=1e-9):
            raise ArtifactError(f"{where}: rate_hz {rate} != latent rate {C.LATENT_RATE_HZ}")
    if kind == "clip_sequence":
        fps = meta.get("fps")
        if fps is None or not math.isclose(float(fps), C.SEQ_CLIP_FPS):
            raise ArtifactError(f"{where}: fps {fps} != {C.SEQ_CLIP_FPS}")
    if kind == "temporal_track":
        spec = C.TemporalTrackSpec().as_metadata()
        track_meta = meta.get("track_spec") or {}
        for key, value in spec.items():
            if track_meta.get(key) != value:
                raise ArtifactError(f"{where}: track_spec.{key}={track_meta.get(key)!r}, expected {value!r}")
    return data
