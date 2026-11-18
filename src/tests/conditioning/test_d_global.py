"""D-Global: 32 CLIP frames -> exactly one pooled token; no temporal inputs."""

from __future__ import annotations

import pytest
import torch

from vid2vibe.common import contracts as C

from .. import _helpers as H


def test_produces_exactly_one_token(d_global_model):
    cond = d_global_model.condition(H.clip_global(3))
    assert cond.tokens.shape == (3, 1, 768)
    assert cond.mask.shape == (3, 1) and bool(cond.mask.all())
    assert bool(cond.keep.all()) and cond.temporal_track is None
    assert d_global_model.num_semantic_tokens == 1


def test_token_is_projection_of_mean_frame(d_global_model):
    inputs = H.clip_global(2)
    cond = d_global_model.condition(inputs)
    expected = d_global_model.conditioner.projection(inputs.features.mean(dim=1)).unsqueeze(1)
    torch.testing.assert_close(cond.tokens, expected)


def test_frame_order_is_discarded(d_global_model):
    inputs = H.clip_global(2)
    permuted = C.ClipFrameFeatures(features=inputs.features[:, torch.randperm(32, generator=H.generator(5))])
    torch.testing.assert_close(
        d_global_model.condition(inputs).tokens, d_global_model.condition(permuted).tokens, rtol=1e-5, atol=1e-6
    )


def test_masked_frames_are_ignored(d_global_model):
    mask = torch.ones(1, 32, dtype=torch.bool)
    mask[0, 20:] = False
    inputs = H.clip_global(1, mask=mask)
    altered = inputs.features.clone()
    altered[0, 20:] = 1e3
    a = d_global_model.condition(inputs).tokens
    b = d_global_model.condition(C.ClipFrameFeatures(features=altered, mask=mask)).tokens
    torch.testing.assert_close(a, b)
    expected = d_global_model.conditioner.projection(inputs.features[:, :20].mean(dim=1)).unsqueeze(1)
    torch.testing.assert_close(a, expected)


@pytest.mark.parametrize("shape", [(2, 31, 512), (2, 60, 512), (2, 32, 768), (32, 512), (2, 32, 512, 1)])
def test_invalid_feature_shapes_fail(d_global_model, shape):
    with pytest.raises(C.ShapeError):
        d_global_model.condition(C.ClipFrameFeatures(features=torch.zeros(shape)))


def test_invalid_mask_fails(d_global_model):
    with pytest.raises(C.ShapeError):
        d_global_model.condition(H.clip_global(2, mask=torch.ones(2, 31, dtype=torch.bool)))
    with pytest.raises(C.ShapeError, match="no valid entries"):
        d_global_model.condition(H.clip_global(2, mask=torch.zeros(2, 32, dtype=torch.bool)))


def test_rejects_sequence_and_temporal_inputs(d_global_model):
    with pytest.raises(C.ForbiddenInputError):
        d_global_model.condition(H.clip_sequence(2))
    with pytest.raises(C.ForbiddenInputError):
        d_global_model.condition(H.temporal_inputs(2))


@pytest.mark.parametrize("key", ["temporal_track", "scene_cuts", "motion", "onsets", "reference_audio", "sync_gain"])
def test_batch_builder_rejects_disallowed_signals(d_global_model, key):
    batch = {"clip_global": torch.zeros(2, 32, 512), key: torch.zeros(2, 2, 645)}
    with pytest.raises(C.ForbiddenInputError):
        d_global_model.conditioner.inputs_from_batch(batch)


def test_batch_builder_accepts_allowed_batch(d_global_model):
    batch = {"clip_global": torch.zeros(2, 32, 512), "audio_latent": torch.zeros(2, 64, 645)}
    assert d_global_model.conditioner.inputs_from_batch(batch).features.shape == (2, 32, 512)


def test_span_must_match_config(d_global_model):
    inputs = H.clip_global(1)
    inputs.span = C.GlobalFrameSpan.FULL_VIDEO
    with pytest.raises(C.ContractError, match="span"):
        d_global_model.condition(inputs)


def test_d_global_end_to_end_velocity(active_d_global):
    z, t = H.latents(2), H.timesteps(2)
    with torch.no_grad():
        v = active_d_global(z, t, H.clip_global(2))
    assert v.shape == (2, 64, 645) and torch.isfinite(v).all()
