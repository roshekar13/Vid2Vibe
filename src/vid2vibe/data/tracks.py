"""D-Temporal track construction from detector outputs (MODEL_TRAINING.md §3 steps 9-11).

Inputs are detector outputs over the *whole source video* (absolute seconds):

* scene-cut times from TransNet V2;
* log mean RAFT optical-flow speed sampled at 8 FPS.

Output: a ``[2, 645]`` float32 track on the crop's latent timeline. Frame ``k`` is
evaluated at crop-relative time ``(k + 0.5) / 21.533203125`` s (the center of latent
frame ``k``):

* channel 0: ``max_c exp(-0.5 * ((t_k - c) / 0.05) ** 2)`` over cuts ``c`` (crop-relative).
  Values lie in ``[0, 1]`` and peak at 1 on a cut. Cuts just outside the crop still
  contribute their tails, so pulses are continuous across crop boundaries.
* channel 1: per-video z-scored log speed, linearly interpolated at ``crop_start + t_k``
  (edge values are held outside the sampled range).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch

from ..common import contracts as C

LOG_SPEED_EPS = 1e-3  # pixels/frame added before the log
NORMALIZATION_STD_FLOOR = 1e-6


def latent_frame_times(spec: C.TemporalTrackSpec = C.TemporalTrackSpec()) -> np.ndarray:
    return spec.timeline.times_s(dtype=torch.float64).numpy()


def cut_pulse_channel(cut_times_rel: Sequence[float], frame_times: np.ndarray, sigma_s: float) -> np.ndarray:
    cuts = np.asarray(cut_times_rel, dtype=np.float64).reshape(-1)
    if cuts.size == 0:
        return np.zeros_like(frame_times, dtype=np.float32)
    if not np.isfinite(cuts).all():
        raise C.ContractError("cut times must be finite")
    pulses = np.exp(-0.5 * ((frame_times[:, None] - cuts[None, :]) / sigma_s) ** 2)
    return pulses.max(axis=1).astype(np.float32)


def log_mean_speed(mean_speeds: np.ndarray) -> np.ndarray:
    """``log(mean ||flow|| + eps)`` for per-interval mean flow magnitudes (pixels/frame)."""
    speeds = np.asarray(mean_speeds, dtype=np.float64)
    if (speeds < 0).any() or not np.isfinite(speeds).all():
        raise C.ContractError("mean flow speeds must be finite and non-negative")
    return np.log(speeds + LOG_SPEED_EPS)


def normalize(values: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Z-score normalization; returns ``(normalized, mean, std)``."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise C.ContractError("cannot normalize an empty motion curve")
    mean = float(values.mean())
    std = float(values.std())
    return (values - mean) / max(std, NORMALIZATION_STD_FLOOR), mean, std


def motion_channel(
    sample_times_abs: np.ndarray, values_normalized: np.ndarray, crop_start_s: float, frame_times: np.ndarray
) -> np.ndarray:
    times = np.asarray(sample_times_abs, dtype=np.float64)
    values = np.asarray(values_normalized, dtype=np.float64)
    if times.shape != values.shape or times.ndim != 1 or times.size == 0:
        raise C.ContractError(f"motion samples need matching 1-D times/values, got {times.shape} and {values.shape}")
    if np.any(np.diff(times) <= 0):
        raise C.ContractError("motion sample times must be strictly increasing")
    return np.interp(crop_start_s + frame_times, times, values).astype(np.float32)


def build_temporal_track(
    *,
    cut_times_abs: Sequence[float],
    motion_times_abs: np.ndarray,
    motion_log_speed: np.ndarray,
    crop_start_s: float,
    spec: C.TemporalTrackSpec = C.TemporalTrackSpec(),
    motion_crop_end_s: Optional[float] = None,
) -> np.ndarray:
    """Assemble the ``[2, 645]`` D-Temporal track for one crop."""
    frame_times = latent_frame_times(spec)
    cuts_rel = np.asarray(cut_times_abs, dtype=np.float64) - crop_start_s
    pulses = cut_pulse_channel(cuts_rel, frame_times, spec.cut_pulse_sigma_s)
    log_speed = np.asarray(motion_log_speed, dtype=np.float64)
    times = np.asarray(motion_times_abs, dtype=np.float64)
    if spec.motion_normalization is C.MotionNormalization.PER_CROP:
        end = crop_start_s + C.CROP_SECONDS if motion_crop_end_s is None else motion_crop_end_s
        in_crop = (times >= crop_start_s) & (times < end)
        if not in_crop.any():
            raise C.ContractError("no motion samples inside the crop for per-crop normalization")
        _, mean, std = normalize(log_speed[in_crop])
        normalized = (log_speed - mean) / max(std, NORMALIZATION_STD_FLOOR)
    else:
        normalized, _, _ = normalize(log_speed)
    motion = motion_channel(times, normalized, crop_start_s, frame_times)
    track = np.stack([pulses, motion]).astype(np.float32)
    C.validate_temporal_track(torch.from_numpy(track)[None], spec=spec)
    return track
