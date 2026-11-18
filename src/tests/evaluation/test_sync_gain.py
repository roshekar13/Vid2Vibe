"""Sync Gain sanity cases on synthetic event timings (MODEL_TRAINING.md §7.3)."""

from __future__ import annotations

import numpy as np
import pytest

from vid2vibe.evaluation.sync_gain import hit_rate, hit_rate_vs_lag, sync_gain

L = 29.953741


def _cuts(rng, n=12):
    return np.sort(rng.uniform(0.5, L - 0.5, size=n))


def test_perfect_alignment_scores_high():
    rng = np.random.default_rng(0)
    cuts = _cuts(rng)
    onsets = np.sort(np.concatenate([cuts + 0.02, rng.uniform(0, L, size=20)]))
    result = sync_gain(cuts, onsets, L)
    assert result.qualified and result.raw_hit_rate == 1.0
    assert result.gain > 0.5 and result.null_mean < 0.5


def test_independent_onsets_score_near_zero():
    rng = np.random.default_rng(1)
    gains = []
    for _ in range(60):
        result = sync_gain(_cuts(rng), np.sort(rng.uniform(0, L, size=int(2.7 * L))), L)
        gains.append(result.gain)
    assert abs(np.mean(gains)) < 0.03


def test_dense_onsets_do_not_inflate_the_gain():
    rng = np.random.default_rng(2)
    cuts = _cuts(rng)
    onsets = np.arange(0.0, L, 0.05)  # an onset every 50 ms hits every cut by chance
    result = sync_gain(cuts, onsets, L)
    assert result.raw_hit_rate == 1.0 and result.null_mean == 1.0 and result.gain == 0.0


def test_known_offset_is_detectable_by_lag_analysis():
    rng = np.random.default_rng(3)
    cuts = _cuts(rng, 15)
    onsets = cuts + 0.3
    lags = np.round(np.arange(-0.5, 0.51, 0.05), 3)
    rates = hit_rate_vs_lag(cuts, onsets, L, lags, tau_s=0.02)
    assert lags[int(np.argmax(rates))] == pytest.approx(0.3)
    assert sync_gain(cuts, onsets, L).gain < 0.2  # 300 ms is outside the 100 ms tolerance


def test_tolerance_is_symmetric():
    cuts = np.array([5.0, 10.0, 15.0, 20.0, 25.0])
    assert hit_rate(cuts, np.sort(cuts - 0.08), 0.1) == 1.0
    assert hit_rate(cuts, np.sort(cuts + 0.08), 0.1) == 1.0
    assert hit_rate(cuts, np.sort(cuts + 0.12), 0.1) == 0.0
    assert hit_rate(cuts, np.array([]), 0.1) == 0.0


def test_minimum_cuts_and_window_bounds():
    result = sync_gain([1.0, 2.0, 3.0, 4.0], [1.0, 2.0], L)
    assert not result.qualified and result.gain is None and result.n_cuts == 4
    outside = sync_gain([1, 2, 3, 4, 31.0, -1.0], [1, 2, 3, 4], L)
    assert outside.n_cuts == 4 and not outside.qualified


def test_null_uses_seeded_shifts_in_range():
    rng = np.random.default_rng(4)
    cuts, onsets = _cuts(rng), np.sort(rng.uniform(0, L, 60))
    result = sync_gain(cuts, onsets, L, seed=11, n_shifts=500)
    shifts = np.random.default_rng(11).uniform(2.0, L - 2.0, size=500)
    assert shifts.min() >= 2.0 and shifts.max() <= L - 2.0
    expected = np.mean([hit_rate(np.sort((cuts + s) % L), onsets, 0.1) for s in shifts])
    assert result.null_mean == pytest.approx(expected)
    assert sync_gain(cuts, onsets, L, seed=11, n_shifts=500) == result


def test_parameter_validation():
    with pytest.raises(ValueError, match="n_shifts"):
        sync_gain([1, 2, 3, 4, 5], [1], L, n_shifts=100)
    with pytest.raises(ValueError, match="too short"):
        sync_gain([1, 2, 3, 4, 5], [1], 3.0)
    with pytest.raises(ValueError, match="non-finite"):
        sync_gain([1, 2, np.nan, 4, 5], [1], L)
