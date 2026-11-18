"""Output-duration policy for the 645-frame latent grid.

The model generates 645 latent frames, which decode to 645 x 2048 = 1,320,960 samples
(29.9537 s at 44.1 kHz), about 46 ms short of a 30 s video window.

* **Evaluation window.** Every system (Vid2Vibe variants, VidMuse, ground truth) is
  scored on the same ``[crop_start, crop_start + 29.9537 s)`` window. References and
  baseline outputs are trimmed to it, so no system is scored on padding.
* **Deliverable audio.** To match a requested duration (for example muxing back onto
  the 30 s clip), the decoded audio is padded with silence after a 10 ms fade-out, or
  trimmed if longer. Longer videos are handled window by window by the caller; this
  module never time-stretches.
"""

from __future__ import annotations

import math

import numpy as np

from ..common import contracts as C

EVAL_WINDOW_SECONDS = C.LATENT_GRID_SAMPLES / C.SAMPLE_RATE_HZ  # 29.953741...
FADE_MS = 10.0


def eval_window_samples(sample_rate: int) -> int:
    """Samples in the evaluation window at ``sample_rate`` (floor, never past the latent grid)."""
    return int(math.floor(EVAL_WINDOW_SECONDS * sample_rate + 1e-9))


def requested_samples(duration_s: float, sample_rate: int = C.SAMPLE_RATE_HZ) -> int:
    if duration_s <= 0:
        raise C.ContractError("requested duration must be positive")
    return int(round(duration_s * sample_rate))


def fit_to_duration(audio: np.ndarray, target_samples: int, *, sample_rate: int = C.SAMPLE_RATE_HZ,
                    fade_ms: float = FADE_MS) -> np.ndarray:
    """Trim, or fade out and zero-pad, ``[channels, samples]`` audio to ``target_samples``."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 2:
        raise C.ShapeError(f"audio must be [channels, samples], got {audio.shape}")
    if target_samples <= 0:
        raise C.ContractError("target_samples must be positive")
    n = audio.shape[1]
    if n >= target_samples:
        return audio[:, :target_samples].copy()
    out = np.zeros((audio.shape[0], target_samples), dtype=np.float32)
    out[:, :n] = audio
    fade = min(n, int(round(fade_ms * sample_rate / 1000)))
    if fade > 0:
        out[:, n - fade : n] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def trim_to_eval_window(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Cut ``[channels, samples]`` audio to the common evaluation window (error if too short)."""
    need = eval_window_samples(sample_rate)
    if audio.shape[-1] < need:
        shortfall_ms = (need - audio.shape[-1]) / sample_rate * 1000
        if shortfall_ms > 50:  # tolerate encoder/resampler rounding only
            raise C.ShapeError(f"audio has {audio.shape[-1]} samples; the evaluation window needs {need}")
        pad = np.zeros(audio.shape[:-1] + (need - audio.shape[-1],), dtype=audio.dtype)
        return np.concatenate([audio, pad], axis=-1)
    return audio[..., :need]
