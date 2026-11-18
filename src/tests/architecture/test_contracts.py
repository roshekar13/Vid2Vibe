"""Latent geometry constants and explicit tensor validation errors."""

from __future__ import annotations

import pytest
import torch

from vid2vibe.common import contracts as C


def test_latent_geometry_constants():
    assert C.VAE_DOWNSAMPLING_RATIO == 2048
    assert C.LATENT_RATE_HZ == 44100 / 2048 == 21.533203125
    assert C.LATENT_FRAMES == 645
    assert C.LATENT_GRID_SAMPLES == 645 * 2048 == 1_320_960
    assert C.latent_frames_to_samples(645) / C.SAMPLE_RATE_HZ == pytest.approx(29.9537, abs=1e-4)


@pytest.mark.parametrize(
    "samples,frames",
    [
        (1_323_000, 645),  # exact 30 s at 44.1 kHz (floor; proposal / Diff-V2M convention)
        (1_320_960, 645),  # the 645-frame latent grid
        (1_323_008, 646),  # 30 s padded to a multiple of 2048 (upstream preprocess convention)
        (2048, 1),
        (4096, 2),
    ],
)
def test_oobleck_latent_frame_formula(samples, frames):
    assert C.oobleck_latent_frames(samples) == frames


def test_proposal_latent_frames_match_crop():
    assert C.oobleck_latent_frames(int(C.CROP_SECONDS * C.SAMPLE_RATE_HZ)) == C.LATENT_FRAMES


def test_variant_properties():
    assert C.Variant.D_GLOBAL.semantic_tokens == 1 and C.Variant.D_GLOBAL.clip_frames == 32
    assert C.Variant.D_SEQ.semantic_tokens == 60 and not C.Variant.D_SEQ.uses_temporal_track
    assert C.Variant.D_TEMPORAL.semantic_tokens == 60 and C.Variant.D_TEMPORAL.uses_temporal_track
    assert C.Variant.parse("d_seq") is C.Variant.D_SEQ
    with pytest.raises(C.ContractError, match="Unknown variant"):
        C.Variant.parse("d_onset")


@pytest.mark.parametrize(
    "shape",
    [(2, 64), (2, 64, 644), (2, 64, 646), (2, 32, 645), (2, 645, 64), (1, 2, 64, 645)],
)
def test_invalid_latent_shapes_raise(shape):
    with pytest.raises(C.ShapeError):
        C.validate_audio_latent(torch.zeros(shape))


def test_latent_dtype_and_finiteness():
    with pytest.raises(C.ShapeError, match="floating"):
        C.validate_audio_latent(torch.zeros(1, 64, 645, dtype=torch.long))
    bad = torch.zeros(1, 64, 645)
    bad[0, 0, 0] = float("nan")
    with pytest.raises(C.ShapeError, match="NaN"):
        C.validate_audio_latent(bad)


def test_shape_error_message_is_explicit():
    with pytest.raises(C.ShapeError) as info:
        C.validate_audio_latent(torch.zeros(2, 64, 644))
    message = str(info.value)
    assert "audio_latent" in message and "645" in message and "644" in message


def test_timestep_validation():
    C.validate_timesteps(torch.tensor([0.0, 0.5, 1.0]), batch=3)
    with pytest.raises(C.ShapeError, match=r"\[0, 1\]"):
        C.validate_timesteps(torch.tensor([0.5, 1.5]), batch=2)
    with pytest.raises(C.ShapeError):
        C.validate_timesteps(torch.tensor([[0.5], [0.5]]), batch=2)
    with pytest.raises(C.ShapeError):
        C.validate_timesteps(torch.tensor([10, 20]), batch=2)  # integer step indices are not allowed
    with pytest.raises(C.ShapeError):
        C.validate_timesteps(torch.tensor([0.5]), batch=2)


def test_mask_validation():
    C.validate_mask(torch.ones(2, 60, dtype=torch.bool), batch=2, length=60, name="m")
    with pytest.raises(C.ShapeError, match="bool"):
        C.validate_mask(torch.ones(2, 60), batch=2, length=60, name="m")
    empty = torch.ones(2, 60, dtype=torch.bool)
    empty[1] = False
    with pytest.raises(C.ShapeError, match="no valid entries"):
        C.validate_mask(empty, batch=2, length=60, name="m")


def test_temporal_track_validation():
    C.validate_temporal_track(torch.zeros(2, 2, 645))
    for shape in [(2, 1, 645), (2, 3, 645), (2, 645, 2), (2, 2, 644), (2, 2, 30), (2, 2)]:
        with pytest.raises(C.ShapeError):
            C.validate_temporal_track(torch.zeros(shape))


def test_forbidden_inputs():
    for variant in C.Variant:
        for key in ("reference_audio", "onsets", "beats", "sync_gain", "musical_onsets"):
            with pytest.raises(C.ForbiddenInputError):
                C.check_allowed_inputs(variant, {"clip_sequence", key})
    for variant in (C.Variant.D_GLOBAL, C.Variant.D_SEQ):
        for key in ("temporal_track", "scene_cuts", "motion"):
            with pytest.raises(C.ForbiddenInputError, match="only d_temporal"):
                C.check_allowed_inputs(variant, {key})
    C.check_allowed_inputs(C.Variant.D_TEMPORAL, {"clip_sequence", "temporal_track", "audio_latent"})
