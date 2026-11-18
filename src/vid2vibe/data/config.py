"""Dataset configuration: where data lives and how splits and crops are made."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Tuple, Union

import yaml

from ..common.config import ConfigError, PathsConfig, _build

DATA_CONFIG_PATH = Path(__file__).with_name("data_config.yaml")
CROP_POLICIES = ("evenly_spaced", "center", "start")


@dataclass(frozen=True)
class SourcesConfig:
    v2m_ids: str = "v2m_metadata/V2M.txt"
    v2m_20k_ids: str = "v2m_metadata/V2M-20k.txt"
    bench_ids: str = "v2m_metadata/V2M-bench.txt"
    bench_video_dir: str = "v2m_bench/video"
    bench_audio_dir: str = "v2m_bench/audio"
    train_candidate_ids: str = "v2m_train/manifests/train_candidate_ids.txt"
    val_candidate_ids: Tuple[str, ...] = (
        "v2m_train/manifests/validation_ids.txt",
        "v2m_train/manifests/validation_replacement_ids.txt",
    )
    train_video_dirs: Tuple[str, ...] = ("v2m_train/raw/train",)
    val_video_dirs: Tuple[str, ...] = ("v2m_train/raw/validation",)


@dataclass(frozen=True)
class DerivedConfig:
    train_root: str = "v2m_train"
    bench_root: str = "v2m_bench"
    manifests_dir: str = "v2m_train/manifests/vid2vibe"
    runs_dir: str = "runs"
    outputs_dir: str = "outputs"


@dataclass(frozen=True)
class SplitConfig:
    validation_size: int = 200
    max_train_videos: int = 2800
    seed: int = 623
    min_duration_s: float = 30.0
    require_audio_stream: bool = True

    def validate(self) -> None:
        if self.validation_size < 1:
            raise ConfigError("split.validation_size must be >= 1")
        if self.max_train_videos < 0:
            raise ConfigError("split.max_train_videos must be >= 0 (0 = no cap)")
        if self.min_duration_s <= 0:
            raise ConfigError("split.min_duration_s must be positive")


@dataclass(frozen=True)
class CropConfig:
    crop_seconds: float = 30.0
    train_policy: str = "evenly_spaced"
    crops_per_video: int = 1
    bench_policy: str = "start"

    def validate(self) -> None:
        if self.crop_seconds != 30.0:
            raise ConfigError("crops.crop_seconds must be 30.0 (the latent and feature contracts assume 30 s)")
        for name in ("train_policy", "bench_policy"):
            if getattr(self, name) not in CROP_POLICIES:
                raise ConfigError(f"crops.{name} must be one of {CROP_POLICIES}")
        if self.crops_per_video < 1:
            raise ConfigError("crops.crops_per_video must be >= 1")


@dataclass(frozen=True)
class DataConfig:
    sources: SourcesConfig = field(default_factory=SourcesConfig)
    derived: DerivedConfig = field(default_factory=DerivedConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    crops: CropConfig = field(default_factory=CropConfig)
    schema_version: int = 1
    paths: PathsConfig = field(default_factory=PathsConfig)

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ConfigError(f"data config schema_version {self.schema_version} is not supported")
        self.split.validate()
        self.crops.validate()

    # ---- path resolution -----------------------------------------------------------

    def data_root(self, environ: Optional[Mapping[str, str]] = None) -> Path:
        return self.paths.data_root(environ)

    def resolve(self, relative: Union[str, Path], environ: Optional[Mapping[str, str]] = None) -> Path:
        return self.paths.resolve(str(relative), environ)

    def relative(self, path: Path, environ: Optional[Mapping[str, str]] = None) -> str:
        """Path relative to the data root (manifests store relative paths only).

        Symlinks inside the data root (for example media on an external drive) are kept
        as-is rather than resolved, so the stored path stays under the root.
        """
        root = self.data_root(environ)
        for candidate in (Path(os.path.abspath(path)), Path(path).resolve()):
            try:
                return str(candidate.relative_to(root))
            except ValueError:
                continue
        raise ConfigError(f"{path} is outside the data root {root}")

    def derived_root(self, split: str, environ: Optional[Mapping[str, str]] = None) -> Path:
        base = self.derived.bench_root if split == "bench" else self.derived.train_root
        return self.resolve(base, environ)

    def manifests_dir(self, environ: Optional[Mapping[str, str]] = None) -> Path:
        return self.resolve(self.derived.manifests_dir, environ)


def load_data_config(path: Union[str, Path, None] = None) -> DataConfig:
    path = Path(path) if path is not None else DATA_CONFIG_PATH
    if not path.is_file():
        raise ConfigError(f"data config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path}: top level must be a mapping")
    allowed = {"schema_version", "sources", "derived", "split", "crops"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"{path}: unknown top-level keys {unknown}")
    cfg = _build(DataConfig, {k: v for k, v in raw.items()}, str(path))
    cfg.validate()
    return cfg


def env_with_data_root(root: Union[str, Path]) -> dict:
    """An environment mapping that points VID2VIBE_DATA_ROOT at ``root`` (for tests and tools)."""
    env = dict(os.environ)
    env[PathsConfig().data_root_env] = str(root)
    return env
