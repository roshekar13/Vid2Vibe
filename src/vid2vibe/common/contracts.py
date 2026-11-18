"""Typed tensor and metadata contracts shared by every Vid2Vibe variant.

The model is, conceptually::

    noisy_audio_latent, diffusion_timestep, conditioning -> predicted_velocity

with these layouts (``B`` = batch):

=====================  =====================  =======================================
Quantity               Shape                  Notes
=====================  =====================  =======================================
audio latent ``z``     ``[B, 64, 645]``       Stable Audio Open VAE, channels-first
timestep ``t``         ``[B]`` float32        continuous, ``t=0`` clean, ``t=1`` noise
D-Global CLIP input    ``[B, 32, F]``         32 frames, mean-pooled to one token
D-Seq CLIP input       ``[B, 60, F]``         60 ordered frames at 2 FPS over 30 s
token mask             ``[B, N]`` bool        ``True`` = valid token
D-Temporal track       ``[B, 2, 645]``        channels-first, one value per latent frame
velocity ``v``         ``[B, 64, 645]``       same layout as ``z``
=====================  =====================  =======================================

Every validator raises :class:`ShapeError` (a :class:`ContractError`) with the
offending name, expected shape, and received shape instead of letting a
broadcasting bug pass silently.

Latent geometry. The Stable Audio Open VAE (Oobleck encoder, strides
``2, 4, 4, 8, 8``) downsamples 44.1 kHz stereo audio by 2048, giving
``44100 / 2048 = 21.533203125`` latent frames per second. A nominal 30 s crop is
1,323,000 samples, which is *not* a multiple of 2048:

* raw strided encoding floors to **645** frames (the proposal's number and the
  Diff-V2M ``sample_size: 1323000`` convention);
* upstream ``AudioAutoencoder.preprocess_audio_for_encoder`` pads to a multiple of
  2048 first and would give **646** frames.

Vid2Vibe fixes the latent at 645 frames, which covers exactly
``645 * 2048 = 1,320,960`` samples (about 29.954 s). The final 2,040 samples (about
46 ms) of a 30 s crop are outside the latent grid. See :func:`oobleck_latent_frames`.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence, Tuple

import torch

# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------


class ContractError(ValueError):
    """A tensor, metadata record, or configuration violates a Vid2Vibe contract."""


class ShapeError(ContractError):
    """A tensor has the wrong rank, shape, dtype, or value range."""


class ForbiddenInputError(ContractError):
    """A variant received a conditioning signal it must not consume."""


class MissingArtifactError(FileNotFoundError):
    """A required pretrained artifact (for example the VAE checkpoint) is absent."""


class BackendUnavailableError(ImportError):
    """The external diffusion backend (stable-audio-tools) cannot be imported."""


class UnsupportedBackendFeatureError(NotImplementedError):
    """The pinned backend cannot honor a requested feature faithfully."""


# --------------------------------------------------------------------------------------
# Audio and latent geometry (proposal values, validated against the backend in tests)
# --------------------------------------------------------------------------------------

SAMPLE_RATE_HZ: int = 44_100
AUDIO_CHANNELS: int = 2
VAE_ENCODER_STRIDES: Tuple[int, ...] = (2, 4, 4, 8, 8)
VAE_DOWNSAMPLING_RATIO: int = math.prod(VAE_ENCODER_STRIDES)  # 2048
LATENT_CHANNELS: int = 64
CROP_SECONDS: float = 30.0
LATENT_RATE_HZ: float = SAMPLE_RATE_HZ / VAE_DOWNSAMPLING_RATIO  # 21.533203125
LATENT_FRAMES: int = 645
LATENT_GRID_SAMPLES: int = LATENT_FRAMES * VAE_DOWNSAMPLING_RATIO  # 1,320,960

# Conditioning geometry
GLOBAL_CLIP_FRAMES: int = 32
SEQ_CLIP_FPS: float = 2.0
SEQ_CLIP_TOKENS: int = 60
TEMPORAL_CHANNEL_NAMES: Tuple[str, str] = ("scene_cut_pulse", "log_motion_speed")
TEMPORAL_CHANNELS: int = len(TEMPORAL_CHANNEL_NAMES)
CUT_PULSE_SIGMA_S: float = 0.050
MOTION_SOURCE_FPS: float = 8.0

# Inputs that no Vid2Vibe variant may consume (targets or evaluation labels).
FORBIDDEN_CONDITIONING_KEYS = frozenset(
    {
        "reference_audio",
        "audio",
        "target_audio",
        "onsets",
        "onset_times",
        "musical_onsets",
        "beats",
        "sync_gain",
        "sync_gain_labels",
    }
)
# Inputs reserved for D-Temporal.
TEMPORAL_CONDITIONING_KEYS = frozenset(
    {"temporal_track", "scene_cuts", "cut_times", "cut_pulses", "motion", "optical_flow", "flow_speed"}
)


def oobleck_latent_frames(num_samples: int, strides: Sequence[int] = VAE_ENCODER_STRIDES) -> int:
    """Number of latent frames the Oobleck encoder produces for ``num_samples`` inputs.

    Each encoder block ends in ``Conv1d(kernel=2*s, stride=s, padding=ceil(s/2))``;
    the stem, residual units, and output convolutions preserve length. This is the
    analytic form of the upstream module and is cross-checked against the real
    ``stable_audio_tools`` encoder in ``tests/architecture/test_vae_interface.py``.
    """
    if num_samples <= 0:
        raise ContractError(f"num_samples must be positive, got {num_samples}")
    length = int(num_samples)
    for stride in strides:
        padding = math.ceil(stride / 2)
        length = (length + 2 * padding - 2 * stride) // stride + 1
        if length <= 0:
            raise ContractError(f"{num_samples} samples are too short for strides {tuple(strides)}")
    return length


def latent_frames_to_samples(num_frames: int) -> int:
    """Audio samples covered by ``num_frames`` latent frames (decoder output length)."""
    return int(num_frames) * VAE_DOWNSAMPLING_RATIO


# --------------------------------------------------------------------------------------
# Variants
# --------------------------------------------------------------------------------------


class Variant(str, enum.Enum):
    """The three controlled conditioning ablations."""

    D_GLOBAL = "d_global"
    D_SEQ = "d_seq"
    D_TEMPORAL = "d_temporal"

    @property
    def clip_frames(self) -> int:
        return GLOBAL_CLIP_FRAMES if self is Variant.D_GLOBAL else SEQ_CLIP_TOKENS

    @property
    def semantic_tokens(self) -> int:
        """Number of cross-attention tokens delivered to the DiT."""
        return 1 if self is Variant.D_GLOBAL else SEQ_CLIP_TOKENS

    @property
    def uses_temporal_track(self) -> bool:
        return self is Variant.D_TEMPORAL

    @classmethod
    def parse(cls, value: "Variant | str") -> "Variant":
        try:
            return value if isinstance(value, Variant) else cls(str(value))
        except ValueError as exc:
            valid = ", ".join(v.value for v in cls)
            raise ContractError(f"Unknown variant {value!r}; expected one of: {valid}") from exc


def check_allowed_inputs(variant: Variant, provided_keys: Iterable[str]) -> None:
    """Reject conditioning inputs a variant must not read.

    No variant reads reference audio, onsets, beats, or Sync Gain labels. Only
    D-Temporal reads scene-cut or motion signals.
    """
    keys = set(provided_keys)
    forbidden = sorted(keys & FORBIDDEN_CONDITIONING_KEYS)
    if forbidden:
        raise ForbiddenInputError(
            f"{variant.value} must not consume {forbidden}: reference audio, onsets, beats and "
            "Sync Gain labels are targets or evaluation signals, never conditioning."
        )
    if not variant.uses_temporal_track:
        temporal = sorted(keys & TEMPORAL_CONDITIONING_KEYS)
        if temporal:
            raise ForbiddenInputError(
                f"{variant.value} must not consume temporal signals {temporal}; only d_temporal does."
            )


# --------------------------------------------------------------------------------------
# Timelines and crop-relative metadata
# --------------------------------------------------------------------------------------


class FrameTimeConvention(str, enum.Enum):
    """Where in its bin a sampled frame is timestamped."""

    START = "start"
    CENTER = "center"


@dataclass(frozen=True)
class Timeline:
    """A uniformly sampled, crop-relative feature timeline.

    ``times_s()`` returns timestamps in seconds measured from the crop start
    (``0.0`` = first sample of the crop), never from the start of the source video.
    """

    name: str
    rate_hz: float
    num_frames: int
    convention: FrameTimeConvention = FrameTimeConvention.CENTER

    def __post_init__(self) -> None:
        if not (self.rate_hz > 0 and math.isfinite(self.rate_hz)):
            raise ContractError(f"{self.name}: rate_hz must be positive and finite, got {self.rate_hz}")
        if self.num_frames <= 0:
            raise ContractError(f"{self.name}: num_frames must be positive, got {self.num_frames}")
        object.__setattr__(self, "convention", FrameTimeConvention(self.convention))

    @property
    def frame_period_s(self) -> float:
        return 1.0 / self.rate_hz

    @property
    def span_s(self) -> float:
        """Duration covered by the frames' bins."""
        return self.num_frames / self.rate_hz

    def times_s(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        offset = 0.5 if self.convention is FrameTimeConvention.CENTER else 0.0
        return (torch.arange(self.num_frames, dtype=dtype) + offset) / self.rate_hz

    def frame_index_at(self, time_s: float) -> int:
        """Index of the bin containing crop-relative ``time_s``."""
        if not (0.0 <= time_s < self.span_s):
            raise ContractError(f"{self.name}: time {time_s}s outside [0, {self.span_s})")
        return int(math.floor(time_s * self.rate_hz))


LATENT_TIMELINE = Timeline("audio_latent", LATENT_RATE_HZ, LATENT_FRAMES, FrameTimeConvention.CENTER)
SEQ_CLIP_TIMELINE = Timeline("clip_sequence", SEQ_CLIP_FPS, SEQ_CLIP_TOKENS, FrameTimeConvention.CENTER)
GLOBAL_CLIP_TIMELINE = Timeline(
    "clip_global", GLOBAL_CLIP_FRAMES / CROP_SECONDS, GLOBAL_CLIP_FRAMES, FrameTimeConvention.CENTER
)


@dataclass(frozen=True)
class CropWindow:
    """A fixed crop of a source video, in source-video seconds.

    All feature timestamps inside the model are crop-relative; use
    :meth:`to_relative` and :meth:`to_absolute` to convert.
    """

    source_id: str
    start_s: float
    duration_s: float = CROP_SECONDS

    def __post_init__(self) -> None:
        if not self.source_id:
            raise ContractError("CropWindow.source_id must be non-empty")
        if not (math.isfinite(self.start_s) and self.start_s >= 0.0):
            raise ContractError(f"CropWindow.start_s must be finite and >= 0, got {self.start_s}")
        if not (math.isfinite(self.duration_s) and self.duration_s > 0.0):
            raise ContractError(f"CropWindow.duration_s must be finite and > 0, got {self.duration_s}")

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s

    def to_relative(self, absolute_s: float) -> float:
        return absolute_s - self.start_s

    def to_absolute(self, relative_s: float) -> float:
        return self.start_s + relative_s

    def contains_relative(self, relative_s: float) -> bool:
        return 0.0 <= relative_s < self.duration_s


class GlobalFrameSpan(str, enum.Enum):
    """Which interval the 32 D-Global frames are spread across.

    The proposal says "32 frames across the video"; MODEL_TRAINING.md says "across
    the relevant video interval". The default is the crop; the data phase must record
    its choice in feature metadata.
    """

    CROP = "crop"
    FULL_VIDEO = "full_video"


class MotionNormalization(str, enum.Enum):
    PER_VIDEO = "per_video"
    PER_CROP = "per_crop"


@dataclass(frozen=True)
class TemporalTrackSpec:
    """Metadata contract for the D-Temporal two-channel latent-rate track.

    Channel 0: TransNet V2 scene cuts rendered as Gaussian pulses (sigma 50 ms),
    evaluated at the latent frame times. Channel 1: log mean RAFT optical-flow speed,
    sampled at 8 FPS, normalized per video (or per crop), then resampled to the
    latent timeline. This phase defines and validates the track; it never runs
    TransNet V2 or RAFT.
    """

    channel_names: Tuple[str, ...] = TEMPORAL_CHANNEL_NAMES
    rate_hz: float = LATENT_RATE_HZ
    num_frames: int = LATENT_FRAMES
    frame_convention: FrameTimeConvention = FrameTimeConvention.CENTER
    cut_pulse_sigma_s: float = CUT_PULSE_SIGMA_S
    motion_source_fps: float = MOTION_SOURCE_FPS
    motion_transform: str = "log_mean_speed"
    motion_normalization: MotionNormalization = MotionNormalization.PER_VIDEO

    def __post_init__(self) -> None:
        object.__setattr__(self, "channel_names", tuple(self.channel_names))
        object.__setattr__(self, "frame_convention", FrameTimeConvention(self.frame_convention))
        object.__setattr__(self, "motion_normalization", MotionNormalization(self.motion_normalization))
        if self.channel_names != TEMPORAL_CHANNEL_NAMES:
            raise ContractError(
                f"D-Temporal track channels must be exactly {TEMPORAL_CHANNEL_NAMES}, got {self.channel_names}"
            )
        if not math.isclose(self.rate_hz, LATENT_RATE_HZ, rel_tol=1e-9):
            raise ContractError(
                f"Temporal track rate {self.rate_hz} Hz must equal the latent rate {LATENT_RATE_HZ} Hz"
            )
        if self.num_frames != LATENT_FRAMES:
            raise ContractError(f"Temporal track must have {LATENT_FRAMES} frames, got {self.num_frames}")
        if not self.cut_pulse_sigma_s > 0:
            raise ContractError("cut_pulse_sigma_s must be positive")
        if not self.motion_source_fps > 0:
            raise ContractError("motion_source_fps must be positive")

    @property
    def timeline(self) -> Timeline:
        return Timeline("temporal_track", self.rate_hz, self.num_frames, self.frame_convention)

    @property
    def cut_pulse_sigma_frames(self) -> float:
        return self.cut_pulse_sigma_s * self.rate_hz

    def as_metadata(self) -> Mapping[str, object]:
        return {
            "channel_names": list(self.channel_names),
            "rate_hz": self.rate_hz,
            "num_frames": self.num_frames,
            "frame_convention": self.frame_convention.value,
            "cut_pulse_sigma_s": self.cut_pulse_sigma_s,
            "motion_source_fps": self.motion_source_fps,
            "motion_transform": self.motion_transform,
            "motion_normalization": self.motion_normalization.value,
        }


# --------------------------------------------------------------------------------------
# Tensor validators
# --------------------------------------------------------------------------------------


def _shape_str(shape: Sequence[Optional[int]]) -> str:
    return "[" + ", ".join("*" if s is None else str(s) for s in shape) + "]"


def validate_shape(tensor: torch.Tensor, expected: Sequence[Optional[int]], name: str) -> None:
    """Check rank and every non-``None`` dimension of ``tensor``."""
    if not isinstance(tensor, torch.Tensor):
        raise ShapeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dim() != len(expected):
        raise ShapeError(
            f"{name} must have rank {len(expected)} {_shape_str(expected)}, got rank {tensor.dim()} "
            f"{list(tensor.shape)}"
        )
    for axis, (got, want) in enumerate(zip(tensor.shape, expected)):
        if want is not None and got != want:
            raise ShapeError(
                f"{name} has size {got} on axis {axis}; expected {_shape_str(expected)}, got {list(tensor.shape)}"
            )


def validate_floating(tensor: torch.Tensor, name: str, *, finite: bool = True) -> None:
    if not torch.is_floating_point(tensor):
        raise ShapeError(f"{name} must be a floating-point tensor, got dtype {tensor.dtype}")
    if finite and not bool(torch.isfinite(tensor).all()):
        raise ShapeError(f"{name} contains NaN or Inf values")


def validate_audio_latent(
    z: torch.Tensor,
    *,
    batch: Optional[int] = None,
    channels: int = LATENT_CHANNELS,
    frames: Optional[int] = LATENT_FRAMES,
    name: str = "audio_latent",
) -> None:
    """``z`` must be ``[B, 64, 645]`` (channels-first, as stable-audio-tools uses)."""
    validate_shape(z, (batch, channels, frames), name)
    validate_floating(z, name)


def validate_timesteps(t: torch.Tensor, *, batch: int, name: str = "timesteps") -> None:
    """``t`` must be a float ``[B]`` tensor of continuous diffusion times in ``[0, 1]``."""
    validate_shape(t, (batch,), name)
    validate_floating(t, name)
    if bool((t < 0).any()) or bool((t > 1).any()):
        raise ShapeError(
            f"{name} must lie in [0, 1] (0 = clean, 1 = pure noise); got range "
            f"[{float(t.min()):.4g}, {float(t.max()):.4g}]"
        )


def validate_mask(mask: torch.Tensor, *, batch: int, length: int, name: str) -> None:
    """Masks are boolean ``[B, N]`` with at least one valid entry per row."""
    validate_shape(mask, (batch, length), name)
    if mask.dtype != torch.bool:
        raise ShapeError(f"{name} must have dtype torch.bool (True = valid), got {mask.dtype}")
    if not bool(mask.any(dim=1).all()):
        empty = torch.nonzero(~mask.any(dim=1)).flatten().tolist()
        raise ShapeError(f"{name} has no valid entries for batch rows {empty}")


def validate_feature_sequence(
    features: torch.Tensor, *, length: int, feature_dim: Optional[int], name: str
) -> None:
    """Feature sequences are ``[B, length, feature_dim]`` floating tensors."""
    validate_shape(features, (None, length, feature_dim), name)
    validate_floating(features, name)


def validate_temporal_track(
    track: torch.Tensor,
    *,
    batch: Optional[int] = None,
    spec: TemporalTrackSpec = TemporalTrackSpec(),
    name: str = "temporal_track",
) -> None:
    """The D-Temporal track is ``[B, 2, 645]`` (channels-first, latent-aligned)."""
    validate_shape(track, (batch, len(spec.channel_names), spec.num_frames), name)
    validate_floating(track, name)


# --------------------------------------------------------------------------------------
# Typed conditioning inputs
# --------------------------------------------------------------------------------------


def _check_crops(crops: Optional[Tuple[CropWindow, ...]], batch: int, name: str) -> None:
    if crops is None:
        return
    if len(crops) != batch:
        raise ContractError(f"{name}: got {len(crops)} crop windows for batch size {batch}")
    for crop in crops:
        if not isinstance(crop, CropWindow):
            raise ContractError(f"{name}: crops must be CropWindow instances, got {type(crop).__name__}")


@dataclass
class ClipFrameFeatures:
    """D-Global input: 32 CLIP frame embeddings per example, ``[B, 32, F]``.

    Order is irrelevant to D-Global (it mean-pools). ``mask`` marks valid frames.
    """

    features: torch.Tensor
    mask: Optional[torch.Tensor] = None
    crops: Optional[Tuple[CropWindow, ...]] = None
    span: GlobalFrameSpan = GlobalFrameSpan.CROP

    def validate(self, feature_dim: Optional[int] = None) -> None:
        validate_feature_sequence(
            self.features, length=GLOBAL_CLIP_FRAMES, feature_dim=feature_dim, name="clip_global.features"
        )
        batch = self.features.shape[0]
        if self.mask is not None:
            validate_mask(self.mask, batch=batch, length=GLOBAL_CLIP_FRAMES, name="clip_global.mask")
        _check_crops(self.crops, batch, "clip_global")
        GlobalFrameSpan(self.span)

    @property
    def batch_size(self) -> int:
        return int(self.features.shape[0])


@dataclass
class ClipTokenSequence:
    """D-Seq / D-Temporal input: 60 ordered CLIP embeddings at 2 FPS, ``[B, 60, F]``.

    Token ``i`` is sampled at crop-relative time ``(i + 0.5) / 2`` seconds
    (see :data:`SEQ_CLIP_TIMELINE`). ``mask`` is ``[B, 60]`` bool.
    """

    features: torch.Tensor
    mask: Optional[torch.Tensor] = None
    crops: Optional[Tuple[CropWindow, ...]] = None
    timeline: Timeline = SEQ_CLIP_TIMELINE

    def validate(self, feature_dim: Optional[int] = None) -> None:
        if self.timeline.num_frames != SEQ_CLIP_TOKENS or not math.isclose(self.timeline.rate_hz, SEQ_CLIP_FPS):
            raise ContractError(
                f"Sequential CLIP timeline must be {SEQ_CLIP_TOKENS} frames at {SEQ_CLIP_FPS} FPS, got "
                f"{self.timeline.num_frames} at {self.timeline.rate_hz}"
            )
        validate_feature_sequence(
            self.features, length=SEQ_CLIP_TOKENS, feature_dim=feature_dim, name="clip_sequence.features"
        )
        batch = self.features.shape[0]
        if self.mask is not None:
            validate_mask(self.mask, batch=batch, length=SEQ_CLIP_TOKENS, name="clip_sequence.mask")
        _check_crops(self.crops, batch, "clip_sequence")

    @property
    def batch_size(self) -> int:
        return int(self.features.shape[0])

    def resolved_mask(self) -> torch.Tensor:
        if self.mask is not None:
            return self.mask
        return torch.ones(self.features.shape[:2], dtype=torch.bool, device=self.features.device)


@dataclass
class TemporalTrack:
    """D-Temporal timing input: ``[B, 2, 645]`` with :class:`TemporalTrackSpec` metadata."""

    values: torch.Tensor
    spec: TemporalTrackSpec = field(default_factory=TemporalTrackSpec)

    def validate(self, batch: Optional[int] = None) -> None:
        validate_temporal_track(self.values, batch=batch, spec=self.spec)

    @property
    def batch_size(self) -> int:
        return int(self.values.shape[0])


@dataclass
class TemporalConditioningInputs:
    """D-Temporal input: the D-Seq token sequence plus the two-channel timing track."""

    clip: ClipTokenSequence
    track: TemporalTrack

    def validate(self, feature_dim: Optional[int] = None) -> None:
        self.clip.validate(feature_dim)
        self.track.validate(batch=self.clip.batch_size)
        if self.clip.crops is not None and self.track.values.shape[0] != len(self.clip.crops):
            raise ContractError("temporal track and CLIP crops disagree on batch size")

    @property
    def batch_size(self) -> int:
        return self.clip.batch_size
