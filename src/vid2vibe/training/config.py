"""Training configuration schema (strict YAML, shared by all variants)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple, Union

import yaml

from ..common.config import ConfigError, _build

TRAIN_CONFIG_PATH = Path(__file__).with_name("train_config.yaml")

#: Fields that may change when resuming (they do not change what is learned).
RESUME_MUTABLE = {"budget.max_steps", "batch.num_workers", "device", "logging.every_steps",
                  "validation.every_steps", "checkpoint.every_steps", "checkpoint.keep_last"}


@dataclass(frozen=True)
class DataPaths:
    train_manifest: str = "v2m_train/manifests/vid2vibe/train.jsonl"
    val_manifest: str = "v2m_train/manifests/vid2vibe/val.jsonl"


@dataclass(frozen=True)
class OptimizerConfig:
    type: str = "adamw"
    lr: float = 1e-4
    betas: Tuple[float, ...] = (0.9, 0.999)
    weight_decay: float = 1e-3
    eps: float = 1e-8


@dataclass(frozen=True)
class SchedulerConfig:
    type: str = "inverse_lr"
    inv_gamma: float = 1_000_000.0
    power: float = 0.5
    warmup: float = 0.99


@dataclass(frozen=True)
class BatchConfig:
    micro_batch_size: int = 8
    grad_accum_steps: int = 4
    num_workers: int = 4

    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps


@dataclass(frozen=True)
class BudgetConfig:
    max_steps: int = 40_000


@dataclass(frozen=True)
class EMAConfig:
    enabled: bool = True
    beta: float = 0.9999
    power: float = 0.75
    update_after_step: int = 0


@dataclass(frozen=True)
class ValidationConfig:
    every_steps: int = 1000
    max_batches: int = 0
    seed: int = 1234
    batch_size: int = 8


@dataclass(frozen=True)
class CheckpointConfig:
    every_steps: int = 1000
    keep_last: int = 3
    select_metric: str = "val/loss_ema"


@dataclass(frozen=True)
class LoggingConfig:
    every_steps: int = 50


@dataclass(frozen=True)
class InitConfig:
    policy: str = "scratch"
    checkpoint: str = ""
    weights: str = "ema"


@dataclass(frozen=True)
class TrainConfig:
    schema_version: int = 1
    seed: int = 42
    data: DataPaths = field(default_factory=DataPaths)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    batch: BatchConfig = field(default_factory=BatchConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    precision: str = "bf16"
    grad_clip_norm: float = 1.0
    timestep_sampler: str = "uniform"
    device: str = "auto"
    ema: EMAConfig = field(default_factory=EMAConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    init: InitConfig = field(default_factory=InitConfig)

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ConfigError("train config schema_version must be 1")
        if self.optimizer.type != "adamw" or len(self.optimizer.betas) != 2:
            raise ConfigError("optimizer must be adamw with two betas")
        if self.scheduler.type not in ("inverse_lr", "constant"):
            raise ConfigError("scheduler.type must be inverse_lr or constant")
        if not 0.0 <= self.scheduler.warmup < 1.0:
            raise ConfigError("scheduler.warmup must be in [0, 1)")
        if self.batch.micro_batch_size < 1 or self.batch.grad_accum_steps < 1:
            raise ConfigError("batch sizes must be >= 1")
        if self.budget.max_steps < 1:
            raise ConfigError("budget.max_steps must be >= 1")
        if self.precision not in ("bf16", "fp32"):
            raise ConfigError("precision must be bf16 or fp32 (fp16 would need loss scaling)")
        if self.timestep_sampler != "uniform":
            raise ConfigError("timestep_sampler must be uniform")
        if not 0.0 < self.ema.beta < 1.0:
            raise ConfigError("ema.beta must be in (0, 1)")
        if self.init.policy not in ("scratch", "from_checkpoint"):
            raise ConfigError("init.policy must be scratch or from_checkpoint")
        if self.init.policy == "from_checkpoint" and not self.init.checkpoint:
            raise ConfigError("init.checkpoint is required for policy from_checkpoint")
        if self.init.weights not in ("ema", "model"):
            raise ConfigError("init.weights must be ema or model")
        if self.checkpoint.select_metric not in ("val/loss_ema", "val/loss"):
            raise ConfigError("checkpoint.select_metric must be val/loss_ema or val/loss")
        if self.checkpoint.select_metric == "val/loss_ema" and not self.ema.enabled:
            raise ConfigError("val/loss_ema selection needs ema.enabled")
        for name in ("every_steps",):
            for section in (self.validation, self.checkpoint, self.logging):
                if getattr(section, name) < 1:
                    raise ConfigError(f"{type(section).__name__}.{name} must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        def convert(obj):
            if dataclasses.is_dataclass(obj):
                return {f.name: convert(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
            if isinstance(obj, tuple):
                return [convert(v) for v in obj]
            return obj

        return convert(self)

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def replace(self, **overrides: Any) -> "TrainConfig":
        """``cfg.replace(**{"budget.max_steps": 10})`` with dotted keys."""
        data = self.to_dict()
        for dotted, value in overrides.items():
            node = data
            *parents, leaf = dotted.split(".")
            for key in parents:
                node = node[key]
            if leaf not in node:
                raise ConfigError(f"unknown train config key {dotted}")
            node[leaf] = value
        return train_config_from_dict(data)


def train_config_from_dict(data: Mapping[str, Any], source: str = "<dict>") -> TrainConfig:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{source}: top level must be a mapping")
    cfg = _build(TrainConfig, data, source)
    cfg.validate()
    return cfg


def load_train_config(path: Union[str, Path, None] = None) -> TrainConfig:
    path = Path(path) if path is not None else TRAIN_CONFIG_PATH
    if not path.is_file():
        raise ConfigError(f"train config not found: {path}")
    return train_config_from_dict(yaml.safe_load(path.read_text(encoding="utf-8")), str(path))


def changed_keys(a: Mapping[str, Any], b: Mapping[str, Any], prefix: str = "") -> set:
    keys = set()
    for key in set(a) | set(b):
        dotted = f"{prefix}{key}"
        va, vb = a.get(key), b.get(key)
        if isinstance(va, Mapping) and isinstance(vb, Mapping):
            keys |= changed_keys(va, vb, dotted + ".")
        elif va != vb:
            keys.add(dotted)
    return keys
