"""Sync Gain: chance-corrected cut/onset alignment (MODEL_TRAINING.md §7.3, §19.2).

For one fixed evaluation window of length ``L``:

* ``H(C, O, tau)`` = fraction of cuts ``c`` in ``C`` with some onset ``o`` in ``O`` and
  ``|c - o| <= tau`` (symmetric: an onset may precede or follow a cut);
* null = mean of ``H((C + s) mod L, O, tau)`` over ``n_shifts >= 300`` circular
  shifts ``s ~ U(2, L - 2)`` drawn with a fixed seed (no trivial near-zero shifts);
* Sync Gain = ``H(C, O, tau) - null``.

A window needs at least ``min_cuts = 5`` cuts to be scored; otherwise the result is
marked not qualified and excluded from aggregates (report how many qualify).

Defaults (frozen before any model comparison): ``tau = 0.100`` s, ``n_shifts = 1000``,
``seed = 0``, ``min_cuts = 5``. A post-cut-only variant would be a different metric
and is deliberately not offered here.

Note: the proposal designates ``sync_gain.py`` for human finalization and validation by
the team; review this implementation and its synthetic tests before using it for claims.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence

import numpy as np

TAU_S = 0.100
N_SHIFTS = 1000
MIN_SHIFTS = 300
MIN_CUTS = 5
SHIFT_MARGIN_S = 2.0
SEED = 0


@dataclass(frozen=True)
class SyncGainResult:
    qualified: bool
    gain: Optional[float]
    raw_hit_rate: Optional[float]
    null_mean: Optional[float]
    null_std: Optional[float]
    n_cuts: int
    n_onsets: int
    n_shifts: int
    tau_s: float
    window_s: float
    reason: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _as_times(values: Sequence[float], window_s: float, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contain non-finite values")
    return np.sort(arr[(arr >= 0.0) & (arr < window_s)])


def hit_rate(cuts: np.ndarray, onsets: np.ndarray, tau: float) -> float:
    """Fraction of cuts with an onset within ``tau`` (vectorized nearest-neighbour search)."""
    if cuts.size == 0:
        return float("nan")
    if onsets.size == 0:
        return 0.0
    idx = np.searchsorted(onsets, cuts)
    left = onsets[np.clip(idx - 1, 0, onsets.size - 1)]
    right = onsets[np.clip(idx, 0, onsets.size - 1)]
    nearest = np.minimum(np.abs(cuts - left), np.abs(cuts - right))
    return float(np.mean(nearest <= tau + 1e-12))


def sync_gain(
    cut_times_s: Sequence[float],
    onset_times_s: Sequence[float],
    window_s: float,
    *,
    tau_s: float = TAU_S,
    n_shifts: int = N_SHIFTS,
    min_cuts: int = MIN_CUTS,
    seed: int = SEED,
) -> SyncGainResult:
    """Sync Gain for one window. Times are window-relative seconds; events outside ``[0, L)`` are ignored."""
    if window_s <= 2 * SHIFT_MARGIN_S:
        raise ValueError(f"window {window_s}s is too short for shifts in [2, L - 2]")
    if n_shifts < MIN_SHIFTS:
        raise ValueError(f"n_shifts must be >= {MIN_SHIFTS}")
    cuts = _as_times(cut_times_s, window_s, "cut times")
    onsets = _as_times(onset_times_s, window_s, "onset times")
    base = dict(n_cuts=int(cuts.size), n_onsets=int(onsets.size), n_shifts=n_shifts, tau_s=tau_s, window_s=window_s)
    if cuts.size < min_cuts:
        return SyncGainResult(qualified=False, gain=None, raw_hit_rate=None, null_mean=None, null_std=None,
                              reason=f"fewer than {min_cuts} cuts", **base)
    raw = hit_rate(cuts, onsets, tau_s)
    shifts = np.random.default_rng(seed).uniform(SHIFT_MARGIN_S, window_s - SHIFT_MARGIN_S, size=n_shifts)
    null = np.array([hit_rate(np.sort((cuts + s) % window_s), onsets, tau_s) for s in shifts])
    return SyncGainResult(qualified=True, gain=raw - float(null.mean()), raw_hit_rate=raw,
                          null_mean=float(null.mean()), null_std=float(null.std()), **base)


def hit_rate_vs_lag(cut_times_s, onset_times_s, window_s: float, lags_s: Sequence[float],
                    tau_s: float = TAU_S) -> np.ndarray:
    """Raw hit rate after shifting cuts by each lag (no wrap-around), for lag analysis."""
    cuts = _as_times(cut_times_s, window_s, "cut times")
    onsets = _as_times(onset_times_s, window_s, "onset times")
    return np.array([hit_rate(cuts + lag, onsets, tau_s) for lag in lags_s])
