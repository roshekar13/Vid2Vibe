"""D-Temporal track construction: crop-relative alignment at the latent frame rate."""

from __future__ import annotations

import numpy as np
import pytest

from vid2vibe.common import contracts as C
from vid2vibe.data.tracks import (
    build_temporal_track,
    cut_pulse_channel,
    latent_frame_times,
    log_mean_speed,
    motion_channel,
    normalize,
)

FRAMES = latent_frame_times()
MOTION_T = 0.5 / 8 + np.arange(8 * 120) / 8  # 120 s of 8 FPS samples (pair midpoints)


def _track(cuts, start, motion=None, spec=C.TemporalTrackSpec()):
    motion = np.zeros_like(MOTION_T) if motion is None else motion
    return build_temporal_track(cut_times_abs=cuts, motion_times_abs=MOTION_T, motion_log_speed=motion,
                                crop_start_s=start, spec=spec)


def test_frame_times_are_latent_frame_centers():
    assert FRAMES.shape == (645,)
    assert FRAMES[0] == pytest.approx(0.5 * 2048 / 44100)
    assert np.allclose(np.diff(FRAMES), 2048 / 44100)


@pytest.mark.parametrize("crop_start,cut_abs", [(0.0, 10.0), (37.25, 50.0), (100.0, 100.5)])
def test_cut_pulse_peaks_at_the_crop_relative_frame(crop_start, cut_abs):
    track = _track([cut_abs], crop_start)
    assert track.shape == (2, 645) and track.dtype == np.float32
    peak = int(np.argmax(track[0]))
    assert abs(FRAMES[peak] - (cut_abs - crop_start)) <= 0.5 * 2048 / 44100 + 1e-9
    assert 0.8 < track[0].max() <= 1.0


def test_pulse_width_matches_sigma():
    pulse = cut_pulse_channel([10.0], FRAMES, 0.05)
    # Values at +/- 50 ms (one sigma) relative to the cut equal exp(-0.5)
    expected = np.exp(-0.5 * ((FRAMES - 10.0) / 0.05) ** 2)
    np.testing.assert_allclose(pulse, expected, rtol=1e-6, atol=1e-7)
    assert pulse[np.abs(FRAMES - 10.0) > 0.3].max() < 1e-7


def test_overlapping_cuts_use_max_not_sum():
    pulse = cut_pulse_channel([10.0, 10.02], FRAMES, 0.05)
    assert pulse.max() <= 1.0


def test_cuts_outside_the_crop_contribute_tails_only():
    track = _track([29.97, 31.0, -5.0], 0.0)
    assert track[0, -1] > 0.5  # cut just after the latent grid end still shows its tail
    np.testing.assert_allclose(_track([], 0.0)[0], 0.0)


def test_shifting_the_crop_shifts_the_pulse():
    a = _track([20.0], 0.0)[0]
    b = _track([25.0], 5.0)[0]
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_motion_normalization_and_interpolation():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.0, 5.0, size=MOTION_T.size)
    logs = log_mean_speed(raw)
    z, mean, std = normalize(logs)
    assert abs(z.mean()) < 1e-9 and abs(z.std() - 1) < 1e-9
    track = _track([], 40.0, motion=logs)
    expected = np.interp(40.0 + FRAMES, MOTION_T, z)
    np.testing.assert_allclose(track[1], expected, rtol=1e-5, atol=1e-5)


def test_motion_ramp_is_time_aligned():
    ramp = MOTION_T.copy()  # value == absolute time
    track = _track([], 12.0, motion=ramp)
    z_expected = (12.0 + FRAMES - ramp.mean()) / ramp.std()
    np.testing.assert_allclose(track[1], z_expected, rtol=1e-5, atol=1e-4)


def test_per_crop_normalization_option():
    ramp = MOTION_T.copy()
    spec = C.TemporalTrackSpec(motion_normalization=C.MotionNormalization.PER_CROP)
    track = _track([], 50.0, motion=ramp, spec=spec)
    assert abs(float(track[1].mean())) < 0.05


def test_invalid_inputs():
    with pytest.raises(C.ContractError):
        log_mean_speed(np.array([-1.0]))
    with pytest.raises(C.ContractError):
        motion_channel(np.array([0.0, 0.0]), np.array([1.0, 2.0]), 0.0, FRAMES)
    with pytest.raises(C.ContractError):
        motion_channel(np.array([0.0, 1.0]), np.array([1.0]), 0.0, FRAMES)
    with pytest.raises(C.ContractError):
        cut_pulse_channel([np.nan], FRAMES, 0.05)
    with pytest.raises(C.ContractError):
        normalize(np.array([]))
