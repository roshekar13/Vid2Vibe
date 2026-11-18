"""Crop-relative timestamps and the target temporal rate are represented in metadata."""

from __future__ import annotations

import math

import pytest
import torch

from vid2vibe.common import contracts as C


def test_crop_window_conversions():
    crop = C.CropWindow(source_id="abc123XYZ_0", start_s=42.5)
    assert crop.duration_s == 30.0 and crop.end_s == 72.5
    assert crop.to_relative(50.0) == pytest.approx(7.5)
    assert crop.to_absolute(7.5) == pytest.approx(50.0)
    assert crop.contains_relative(0.0) and crop.contains_relative(29.99) and not crop.contains_relative(30.0)
    assert not crop.contains_relative(-0.1)


@pytest.mark.parametrize("kwargs", [{"source_id": "", "start_s": 0.0}, {"source_id": "x", "start_s": -1.0},
                                     {"source_id": "x", "start_s": 0.0, "duration_s": 0.0},
                                     {"source_id": "x", "start_s": float("nan")}])
def test_invalid_crop_windows(kwargs):
    with pytest.raises(C.ContractError):
        C.CropWindow(**kwargs)


def test_latent_timeline():
    tl = C.LATENT_TIMELINE
    assert tl.rate_hz == 44100 / 2048 and tl.num_frames == 645
    times = tl.times_s()
    assert times[0].item() == pytest.approx(0.5 * 2048 / 44100)
    assert times[-1].item() == pytest.approx(644.5 * 2048 / 44100)
    assert tl.span_s == pytest.approx(645 * 2048 / 44100)
    assert tl.frame_period_s * 1000 == pytest.approx(46.44, abs=0.01)
    assert tl.frame_index_at(10.0) == math.floor(10.0 * 44100 / 2048) == 215
    with pytest.raises(C.ContractError):
        tl.frame_index_at(29.99)  # beyond the 645-frame latent grid (29.954 s)


def test_clip_timelines_are_crop_relative():
    seq = C.SEQ_CLIP_TIMELINE.times_s()
    assert seq.shape == (60,) and seq.min() >= 0 and seq.max() < 30
    glob = C.GLOBAL_CLIP_TIMELINE.times_s()
    assert glob.shape == (32,) and glob.min() >= 0 and glob.max() < 30
    start = C.Timeline("x", 2.0, 60, C.FrameTimeConvention.START).times_s()
    assert start[0] == 0.0 and start[-1] == 29.5


def test_temporal_track_metadata():
    spec = C.TemporalTrackSpec()
    meta = spec.as_metadata()
    assert meta["channel_names"] == ["scene_cut_pulse", "log_motion_speed"]
    assert meta["rate_hz"] == pytest.approx(21.533203125)
    assert meta["num_frames"] == 645
    assert meta["cut_pulse_sigma_s"] == 0.05 and meta["motion_source_fps"] == 8.0
    assert meta["motion_transform"] == "log_mean_speed" and meta["motion_normalization"] == "per_video"
    assert meta["frame_convention"] == "center"
    assert spec.cut_pulse_sigma_frames == pytest.approx(0.05 * 44100 / 2048)
    torch.testing.assert_close(spec.timeline.times_s(), C.LATENT_TIMELINE.times_s())


def test_inputs_carry_crop_windows():
    crops = (C.CropWindow("a", 0.0), C.CropWindow("b", 12.0))
    clip = C.ClipTokenSequence(features=torch.zeros(2, 60, 512), crops=crops)
    clip.validate(512)
    with pytest.raises(C.ContractError, match="crop windows"):
        C.ClipTokenSequence(features=torch.zeros(3, 60, 512), crops=crops).validate(512)
    with pytest.raises(C.ContractError):
        C.ClipFrameFeatures(features=torch.zeros(2, 32, 512), crops=("a", "b")).validate(512)
