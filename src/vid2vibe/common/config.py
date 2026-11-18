"""Configuration schema, YAML loading, and shared-default enforcement.

Each variant directory owns a self-contained ``config.yaml``. The sections
``paths``, ``audio_latent``, ``vae``, ``dit``, ``diffusion`` and ``sampling`` form
the *shared backend* and must be identical across D-Global, D-Seq and D-Temporal;
only ``conditioning`` may differ. Loading is strict: unknown keys, missing
sections, and type mismatches raise :class:`ConfigError`.

The dataclass defaults are the proposal's values (Section 5 of MODEL_BUILDING.md):
DiT 12 layers / 768 dims / 12 heads, v-objective, CFG dropout 0.1, 250-step DDIM,
guidance scale 3.0. ``load_variant_config(..., enforce_proposal_defaults=True)``
rejects any file that changes them, so they cannot drift during model building.
"""

from __future__ import annotations

import dataclasses
import math
import os
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import yaml

from . import contracts as C

SCHEMA_VERSION = 1
PACKAGE_ROOT = Path(__file__).resolve().parents[1]  # src/vid2vibe


class ConfigError(C.ContractError):
    """A configuration file is malformed or violates the shared-backend contract."""


# --------------------------------------------------------------------------------------
# Shared backend sections
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PathsConfig:
    """Artifact locations. All are resolved under the data root, outside Git and iCloud."""

    data_root_env: str = "VID2VIBE_DATA_ROOT"
    default_data_root: str = "~/vid2vibe_data"
    vae_checkpoint_dir: str = "checkpoints/pretrained/stable-audio-open-1.0"
    features_dir: str = "features"
    latents_dir: str = "latents"
    manifests_dir: str = "manifests"
    checkpoints_dir: str = "checkpoints"
    outputs_dir: str = "outputs"

    def data_root(self, environ: Optional[Mapping[str, str]] = None) -> Path:
        env = os.environ if environ is None else environ
        raw = env.get(self.data_root_env) or self.default_data_root
        return Path(os.path.expanduser(raw)).resolve()

    def resolve(self, relative: str, environ: Optional[Mapping[str, str]] = None) -> Path:
        path = Path(os.path.expanduser(relative))
        return path if path.is_absolute() else self.data_root(environ) / path

    def vae_dir(self, environ: Optional[Mapping[str, str]] = None) -> Path:
        return self.resolve(self.vae_checkpoint_dir, environ)


@dataclass(frozen=True)
class AudioLatentConfig:
    sample_rate: int = C.SAMPLE_RATE_HZ
    audio_channels: int = C.AUDIO_CHANNELS
    crop_seconds: float = C.CROP_SECONDS
    downsampling_ratio: int = C.VAE_DOWNSAMPLING_RATIO
    latent_channels: int = C.LATENT_CHANNELS
    latent_frames: int = C.LATENT_FRAMES

    @property
    def latent_rate_hz(self) -> float:
        return self.sample_rate / self.downsampling_ratio

    @property
    def latent_grid_samples(self) -> int:
        return self.latent_frames * self.downsampling_ratio

    def validate(self) -> None:
        crop_samples = int(round(self.crop_seconds * self.sample_rate))
        expected = C.oobleck_latent_frames(crop_samples)
        if self.latent_frames != expected:
            raise ConfigError(
                f"audio_latent.latent_frames={self.latent_frames} but a {self.crop_seconds}s crop at "
                f"{self.sample_rate} Hz encodes to {expected} Oobleck frames"
            )
        if self.downsampling_ratio != math.prod(C.VAE_ENCODER_STRIDES):
            raise ConfigError("audio_latent.downsampling_ratio must equal the product of the VAE strides (2048)")


@dataclass(frozen=True)
class VAEArchitectureConfig:
    """Oobleck VAE geometry of Stable Audio Open (cross-checked against the checkpoint config)."""

    encoder_type: str = "oobleck"
    channels: int = 128
    c_mults: Tuple[int, ...] = (1, 2, 4, 8, 16)
    strides: Tuple[int, ...] = C.VAE_ENCODER_STRIDES
    encoder_latent_dim: int = 128  # mean and scale before the VAE bottleneck
    latent_dim: int = C.LATENT_CHANNELS
    use_snake: bool = True
    bottleneck: str = "vae"


@dataclass(frozen=True)
class VAEConfig:
    backend: str = "stable-audio-tools"
    pretrained_repo: str = "stabilityai/stable-audio-open-1.0"
    config_filename: str = "vae_model_config.json"
    checkpoint_filename: str = "vae_model.ckpt"
    frozen: bool = True
    architecture: VAEArchitectureConfig = field(default_factory=VAEArchitectureConfig)


@dataclass(frozen=True)
class DiTConfig:
    """Arguments for ``stable_audio_tools.models.dit.DiffusionTransformer``."""

    backend: str = "stable-audio-tools"
    transformer_type: str = "continuous_transformer"
    depth: int = 12
    embed_dim: int = 768
    num_heads: int = 12
    io_channels: int = C.LATENT_CHANNELS
    cond_token_dim: int = 768
    project_cond_tokens: bool = False
    patch_size: int = 1
    global_cond_type: str = "prepend"
    timestep_features_type: str = "learned"

    def validate(self) -> None:
        if self.embed_dim % self.num_heads:
            raise ConfigError(f"dit.embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})")
        if self.io_channels != C.LATENT_CHANNELS:
            raise ConfigError(f"dit.io_channels must equal the latent channels ({C.LATENT_CHANNELS})")
        if self.patch_size != 1:
            raise ConfigError("dit.patch_size must be 1 so latent frames stay aligned with the temporal track")


@dataclass(frozen=True)
class DiffusionConfig:
    objective: str = "v"
    schedule: str = "cosine"  # alpha_t = cos(pi t / 2), sigma_t = sin(pi t / 2)
    cfg_dropout_prob: float = 0.1
    null_conditioning: str = "zeros"

    def validate(self) -> None:
        if self.objective != "v":
            raise ConfigError("diffusion.objective must be 'v'")
        if self.schedule != "cosine":
            raise ConfigError("diffusion.schedule must be 'cosine' (the stable-audio-tools v-diffusion schedule)")
        if not 0.0 <= self.cfg_dropout_prob < 1.0:
            raise ConfigError("diffusion.cfg_dropout_prob must be in [0, 1)")
        if self.null_conditioning != "zeros":
            raise ConfigError("diffusion.null_conditioning must be 'zeros' (stable-audio-tools convention)")


@dataclass(frozen=True)
class SamplingConfig:
    sampler: str = "ddim"
    steps: int = 250
    eta: float = 0.0
    guidance_scale: float = 3.0

    def validate(self) -> None:
        if self.sampler != "ddim":
            raise ConfigError("sampling.sampler must be 'ddim'")
        if self.steps < 1:
            raise ConfigError("sampling.steps must be >= 1")
        if self.eta != 0.0:
            raise ConfigError("sampling.eta must be 0.0 (deterministic DDIM, as upstream v-ddim)")
        if self.guidance_scale < 1.0:
            raise ConfigError("sampling.guidance_scale must be >= 1.0")


@dataclass(frozen=True)
class SharedBackendConfig:
    """Everything that must be identical across the three variants."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    audio_latent: AudioLatentConfig = field(default_factory=AudioLatentConfig)
    vae: VAEConfig = field(default_factory=VAEConfig)
    dit: DiTConfig = field(default_factory=DiTConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    def validate(self) -> None:
        self.audio_latent.validate()
        self.dit.validate()
        self.diffusion.validate()
        self.sampling.validate()
        if self.vae.architecture.latent_dim != self.audio_latent.latent_channels:
            raise ConfigError("vae.architecture.latent_dim must equal audio_latent.latent_channels")
        if tuple(self.vae.architecture.strides) != C.VAE_ENCODER_STRIDES:
            raise ConfigError(f"vae.architecture.strides must be {C.VAE_ENCODER_STRIDES}")
        if not self.vae.frozen:
            raise ConfigError("vae.frozen must be true: the Stable Audio Open VAE is never trained")


# --------------------------------------------------------------------------------------
# Variant conditioning sections
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GlobalConditioningConfig:
    clip_feature_dim: int = 512
    num_frames: int = C.GLOBAL_CLIP_FRAMES
    pooling: str = "mean"
    frame_span: str = C.GlobalFrameSpan.CROP.value

    def validate(self) -> None:
        if self.num_frames != C.GLOBAL_CLIP_FRAMES:
            raise ConfigError(f"d_global conditioning.num_frames must be {C.GLOBAL_CLIP_FRAMES}")
        if self.pooling != "mean":
            raise ConfigError("d_global conditioning.pooling must be 'mean'")
        C.GlobalFrameSpan(self.frame_span)
        if self.clip_feature_dim <= 0:
            raise ConfigError("conditioning.clip_feature_dim must be positive")


@dataclass(frozen=True)
class SequenceConditioningConfig:
    clip_feature_dim: int = 512
    num_tokens: int = C.SEQ_CLIP_TOKENS
    fps: float = C.SEQ_CLIP_FPS
    crop_seconds: float = C.CROP_SECONDS
    frame_convention: str = C.FrameTimeConvention.CENTER.value
    positional_encoding: str = "sinusoidal"

    def validate(self) -> None:
        if self.num_tokens != C.SEQ_CLIP_TOKENS:
            raise ConfigError(f"conditioning.num_tokens must be {C.SEQ_CLIP_TOKENS}")
        if not math.isclose(self.fps, C.SEQ_CLIP_FPS):
            raise ConfigError(f"conditioning.fps must be {C.SEQ_CLIP_FPS} (2 FPS, not one token per second)")
        if not math.isclose(self.num_tokens, self.fps * self.crop_seconds):
            raise ConfigError(
                f"conditioning.num_tokens ({self.num_tokens}) must equal fps * crop_seconds "
                f"({self.fps} * {self.crop_seconds})"
            )
        C.FrameTimeConvention(self.frame_convention)
        if self.positional_encoding != "sinusoidal":
            raise ConfigError("conditioning.positional_encoding must be 'sinusoidal'")
        if self.clip_feature_dim <= 0:
            raise ConfigError("conditioning.clip_feature_dim must be positive")

    @property
    def timeline(self) -> C.Timeline:
        return C.Timeline("clip_sequence", self.fps, self.num_tokens, C.FrameTimeConvention(self.frame_convention))


@dataclass(frozen=True)
class TemporalTrackConfig:
    channel_names: Tuple[str, ...] = C.TEMPORAL_CHANNEL_NAMES
    rate_hz: float = C.LATENT_RATE_HZ
    num_frames: int = C.LATENT_FRAMES
    frame_convention: str = C.FrameTimeConvention.CENTER.value
    cut_pulse_sigma_s: float = C.CUT_PULSE_SIGMA_S
    motion_source_fps: float = C.MOTION_SOURCE_FPS
    motion_transform: str = "log_mean_speed"
    motion_normalization: str = C.MotionNormalization.PER_VIDEO.value

    def to_spec(self) -> C.TemporalTrackSpec:
        return C.TemporalTrackSpec(
            channel_names=tuple(self.channel_names),
            rate_hz=self.rate_hz,
            num_frames=self.num_frames,
            frame_convention=C.FrameTimeConvention(self.frame_convention),
            cut_pulse_sigma_s=self.cut_pulse_sigma_s,
            motion_source_fps=self.motion_source_fps,
            motion_transform=self.motion_transform,
            motion_normalization=C.MotionNormalization(self.motion_normalization),
        )


@dataclass(frozen=True)
class TemporalBranchConfig:
    in_channels: int = C.TEMPORAL_CHANNELS
    hidden_channels: int = 128
    conv_kernel_size: int = 5
    activation: str = "silu"
    zero_init_projection: bool = True
    injection_point: str = "dit_input_projection"

    def validate(self) -> None:
        if self.in_channels != C.TEMPORAL_CHANNELS:
            raise ConfigError(f"temporal_branch.in_channels must be exactly {C.TEMPORAL_CHANNELS}")
        if self.conv_kernel_size < 1 or self.conv_kernel_size % 2 == 0:
            raise ConfigError("temporal_branch.conv_kernel_size must be a positive odd integer (length-preserving)")
        if self.hidden_channels < 1:
            raise ConfigError("temporal_branch.hidden_channels must be positive")
        if self.activation != "silu":
            raise ConfigError("temporal_branch.activation must be 'silu'")
        if not self.zero_init_projection:
            raise ConfigError("temporal_branch.zero_init_projection must be true so D-Temporal starts as D-Seq")
        if self.injection_point != "dit_input_projection":
            raise ConfigError("temporal_branch.injection_point must be 'dit_input_projection'")


@dataclass(frozen=True)
class TemporalConditioningConfig(SequenceConditioningConfig):
    track: TemporalTrackConfig = field(default_factory=TemporalTrackConfig)
    temporal_branch: TemporalBranchConfig = field(default_factory=TemporalBranchConfig)

    def validate(self) -> None:
        super().validate()
        self.track.to_spec()  # raises ContractError on any mismatch
        self.temporal_branch.validate()


ConditioningConfig = Union[GlobalConditioningConfig, SequenceConditioningConfig, TemporalConditioningConfig]

CONDITIONING_SCHEMAS: Dict[C.Variant, type] = {
    C.Variant.D_GLOBAL: GlobalConditioningConfig,
    C.Variant.D_SEQ: SequenceConditioningConfig,
    C.Variant.D_TEMPORAL: TemporalConditioningConfig,
}


@dataclass(frozen=True)
class VariantConfig:
    variant: C.Variant
    backend: SharedBackendConfig
    conditioning: ConditioningConfig
    schema_version: int = SCHEMA_VERSION
    source_path: Optional[str] = None

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ConfigError(f"schema_version {self.schema_version} is not supported (expected {SCHEMA_VERSION})")
        expected_schema = CONDITIONING_SCHEMAS[self.variant]
        if type(self.conditioning) is not expected_schema:
            raise ConfigError(
                f"{self.variant.value} needs a {expected_schema.__name__} conditioning section, "
                f"got {type(self.conditioning).__name__}"
            )
        self.backend.validate()
        self.conditioning.validate()


# --------------------------------------------------------------------------------------
# Strict dict -> dataclass construction
# --------------------------------------------------------------------------------------


def _coerce(value: Any, annotation: Any, where: str) -> Any:
    origin = typing.get_origin(annotation)
    if dataclasses.is_dataclass(annotation):
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where} must be a mapping, got {type(value).__name__}")
        return _build(annotation, value, where)
    if origin in (tuple, Tuple):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where} must be a list, got {type(value).__name__}")
        args = typing.get_args(annotation)
        item_type = args[0] if args else Any
        return tuple(_coerce(v, item_type, f"{where}[{i}]") for i, v in enumerate(value))
    if annotation is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where} must be a boolean, got {value!r}")
        return value
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where} must be an integer, got {value!r}")
        return value
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where} must be a number, got {value!r}")
        return float(value)
    if annotation is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be a string, got {value!r}")
        return value
    return value


def _build(cls: type, data: Mapping[str, Any], where: str) -> Any:
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls) if f.init}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}; allowed: {sorted(fields)}")
    kwargs = {}
    for name in fields:
        if name in data:
            kwargs[name] = _coerce(data[name], hints[name], f"{where}.{name}")
    return cls(**kwargs)


_SHARED_SECTIONS = ("paths", "audio_latent", "vae", "dit", "diffusion", "sampling")


def config_from_dict(data: Mapping[str, Any], *, source: str = "<dict>") -> VariantConfig:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{source}: top level must be a mapping")
    allowed = {"schema_version", "variant", "conditioning", *_SHARED_SECTIONS}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(f"{source}: unknown top-level keys {unknown}")
    missing = sorted(k for k in ("schema_version", "variant", "conditioning", *_SHARED_SECTIONS) if k not in data)
    if missing:
        raise ConfigError(f"{source}: missing required sections {missing}")
    variant = C.Variant.parse(data["variant"])
    backend = _build(SharedBackendConfig, {k: data[k] for k in _SHARED_SECTIONS}, source)
    conditioning = _build(CONDITIONING_SCHEMAS[variant], data["conditioning"], f"{source}.conditioning")
    version = data["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int):
        raise ConfigError(f"{source}: schema_version must be an integer")
    cfg = VariantConfig(
        variant=variant, backend=backend, conditioning=conditioning, schema_version=version, source_path=source
    )
    cfg.validate()
    return cfg


def default_config_path(variant: Union[C.Variant, str]) -> Path:
    return PACKAGE_ROOT / C.Variant.parse(variant).value / "config.yaml"


def load_variant_config(
    variant_or_path: Union[C.Variant, str, Path], *, enforce_proposal_defaults: bool = True
) -> VariantConfig:
    """Load and validate a variant configuration.

    ``variant_or_path`` is a :class:`~vid2vibe.common.contracts.Variant`, a variant
    name (``"d_seq"``), or a path to a YAML file.
    """
    if isinstance(variant_or_path, Path) or (
        isinstance(variant_or_path, str) and variant_or_path.endswith((".yaml", ".yml"))
    ):
        path = Path(variant_or_path)
    else:
        path = default_config_path(variant_or_path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    cfg = config_from_dict(data, source=str(path))
    if path.parent.name in {v.value for v in C.Variant} and path.parent.name != cfg.variant.value:
        raise ConfigError(f"{path} declares variant {cfg.variant.value!r} but lives in {path.parent.name}/")
    if enforce_proposal_defaults:
        check_proposal_defaults(cfg.backend)
    return cfg


def load_all_variant_configs(**kwargs: Any) -> Dict[C.Variant, VariantConfig]:
    configs = {variant: load_variant_config(variant, **kwargs) for variant in C.Variant}
    assert_shared_backend_identical(configs.values())
    return configs


def _diff(a: Any, b: Any, prefix: str = "") -> list:
    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b):
        out = []
        for f in dataclasses.fields(a):
            out += _diff(getattr(a, f.name), getattr(b, f.name), f"{prefix}{f.name}.")
        return out
    return [] if a == b else [f"{prefix.rstrip('.')}: {a!r} != {b!r}"]


def check_proposal_defaults(backend: SharedBackendConfig) -> None:
    """Reject shared settings that differ from the proposal (no tuning in this phase)."""
    differences = _diff(backend, SharedBackendConfig())
    if differences:
        raise ConfigError("Shared backend differs from the proposal defaults: " + "; ".join(differences))


def assert_shared_backend_identical(configs: typing.Iterable[VariantConfig]) -> None:
    configs = list(configs)
    if not configs:
        return
    reference = configs[0]
    for other in configs[1:]:
        differences = _diff(reference.backend, other.backend)
        if differences:
            raise ConfigError(
                f"Shared backend differs between {reference.variant.value} and {other.variant.value}: "
                + "; ".join(differences)
            )


def config_to_dict(cfg: VariantConfig) -> Dict[str, Any]:
    """Plain-dict view (for logging run metadata)."""

    def convert(obj: Any) -> Any:
        if dataclasses.is_dataclass(obj):
            return {f.name: convert(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
        if isinstance(obj, tuple):
            return [convert(v) for v in obj]
        if isinstance(obj, C.Variant):
            return obj.value
        return obj

    out = {"schema_version": cfg.schema_version, "variant": cfg.variant.value}
    out.update(convert(cfg.backend))
    out["conditioning"] = convert(cfg.conditioning)
    return out
