"""Checkpoint format, atomic saving, retention, and strict compatibility checks on resume.

Layout of a run directory (outside Git)::

    run.json                    config snapshot, hashes, environment
    metrics.jsonl               train and validation metrics, one JSON object per line
    checkpoints/step_0001000.pt full training state (model, EMA, optimizer, scheduler, RNG)
    checkpoints/latest.json     pointer to the newest full checkpoint
    checkpoints/best.pt         EMA weights of the best validation step (for inference)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from ..common.config import ConfigError, config_from_dict
from ..common.contracts import MissingArtifactError, Variant

FORMAT = "vid2vibe-train-checkpoint-v1"
BEST_FORMAT = "vid2vibe-weights-v1"


def _atomic_save(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return path


def step_path(run_dir: Path, step: int) -> Path:
    return Path(run_dir) / "checkpoints" / f"step_{step:07d}.pt"


def save_training_checkpoint(run_dir: Path, state: Dict[str, Any], *, keep_last: int) -> Path:
    state = {"format": FORMAT, **state}
    path = _atomic_save(state, step_path(run_dir, state["step"]))
    pointer = Path(run_dir) / "checkpoints" / "latest.json"
    tmp = pointer.with_name("latest.json.tmp")
    tmp.write_text(json.dumps({"path": path.name, "step": state["step"]}), encoding="utf-8")
    os.replace(tmp, pointer)
    steps = sorted(Path(run_dir, "checkpoints").glob("step_*.pt"))
    for old in steps[:-keep_last] if keep_last > 0 else []:
        old.unlink(missing_ok=True)
    return path


def save_best_weights(run_dir: Path, *, variant: Variant, weights: Dict[str, torch.Tensor], step: int,
                      metric: str, value: float, model_config: dict, extra: Optional[dict] = None) -> Path:
    payload = {"format": BEST_FORMAT, "variant": variant.value, "step": step, "metric": metric, "value": value,
               "weights": weights, "model_config": model_config, **(extra or {})}
    return _atomic_save(payload, Path(run_dir) / "checkpoints" / "best.pt")


def latest_checkpoint(run_dir: Path) -> Optional[Path]:
    pointer = Path(run_dir) / "checkpoints" / "latest.json"
    if not pointer.is_file():
        return None
    path = pointer.parent / json.loads(pointer.read_text(encoding="utf-8"))["path"]
    if not path.is_file():
        raise MissingArtifactError(f"{pointer} points at a missing checkpoint {path}")
    return path


def load_checkpoint(path: Path, map_location="cpu") -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise MissingArtifactError(f"checkpoint not found: {path}")
    # Our own checkpoints contain only tensors and plain Python containers.
    state = torch.load(path, map_location=map_location, weights_only=True)
    if state.get("format") not in (FORMAT, BEST_FORMAT):
        raise ConfigError(f"{path}: unknown checkpoint format {state.get('format')!r}")
    return state


def weights_from_checkpoint(state: Dict[str, Any], which: str = "ema") -> Dict[str, torch.Tensor]:
    if state["format"] == BEST_FORMAT:
        return state["weights"]
    if which == "ema":
        if state.get("ema") is None:
            raise ConfigError("checkpoint has no EMA weights")
        return state["ema"]["model"]
    return state["model"]


def variant_config_from_checkpoint(state: Dict[str, Any]):
    return config_from_dict(state["model_config"], source="checkpoint")
