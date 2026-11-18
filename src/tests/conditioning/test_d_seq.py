"""D-Seq: 60 ordered tokens at 2 FPS with positions and masks preserved."""

from __future__ import annotations

import pytest
import torch

from vid2vibe.common import contracts as C
from vid2vibe.common.conditioning_interface import sinusoidal_positional_encoding

from .. import _helpers as H


def test_produces_sixty_tokens(d_seq_model):
    cond = d_seq_model.condition(H.clip_sequence(3))
    assert cond.tokens.shape == (3, 60, 768)
    assert cond.mask.shape == (3, 60) and bool(cond.mask.all())
    assert cond.temporal_track is None
    assert d_seq_model.num_semantic_tokens == 60


def test_order_is_preserved_token_by_token(d_seq_model):
    inputs = H.clip_sequence(2)
    tokens = d_seq_model.condition(inputs).tokens
    pe = d_seq_model.conditioner.positional_encoding
    content = d_seq_model.conditioner.projection(inputs.features)
    torch.testing.assert_close(tokens, content + pe)

    perm = torch.randperm(60, generator=H.generator(1))
    permuted = d_seq_model.condition(C.ClipTokenSequence(features=inputs.features[:, perm])).tokens
    torch.testing.assert_close(permuted - pe, (tokens - pe)[:, perm], rtol=1e-5, atol=1e-5)
    assert not torch.allclose(permuted, tokens[:, perm]), "positions must not move with the content"


def test_positional_encoding_is_informative(d_seq_model):
    pe = d_seq_model.conditioner.positional_encoding
    assert pe.shape == (60, 768)
    torch.testing.assert_close(pe, sinusoidal_positional_encoding(60, 768))
    distances = torch.cdist(pe, pe) + torch.eye(60) * 1e9
    assert distances.min() > 0.1, "every position must be distinguishable"


def test_token_timestamps_are_two_fps(d_seq_model):
    timeline = d_seq_model.conditioner.timeline
    times = timeline.times_s()
    assert len(times) == 60
    assert times[0].item() == pytest.approx(0.25) and times[-1].item() == pytest.approx(29.75)
    torch.testing.assert_close(times[1:] - times[:-1], torch.full((59,), 0.5, dtype=times.dtype))


def test_masks_are_preserved_and_padding_zeroed(d_seq_model):
    mask = torch.ones(2, 60, dtype=torch.bool)
    mask[1, 45:] = False
    cond = d_seq_model.condition(H.clip_sequence(2, mask=mask))
    assert torch.equal(cond.mask, mask)
    assert bool((cond.tokens[1, 45:] == 0).all())
    assert bool((cond.tokens[1, :45].abs().sum(-1) > 0).all())


def test_partial_masks_are_refused_by_the_backend(d_seq_model):
    mask = torch.ones(2, 60, dtype=torch.bool)
    mask[1, 45:] = False
    with pytest.raises(C.UnsupportedBackendFeatureError):
        d_seq_model(H.latents(2), H.timesteps(2), H.clip_sequence(2, mask=mask))


@pytest.mark.parametrize("length", [1, 30, 59, 61, 120])
def test_wrong_sequence_length_fails(d_seq_model, length):
    with pytest.raises(C.ShapeError):
        d_seq_model.condition(C.ClipTokenSequence(features=torch.zeros(2, length, 512)))


@pytest.mark.parametrize("shape", [(2, 60, 768), (60, 512), (2, 60)])
def test_invalid_feature_shapes_fail(d_seq_model, shape):
    with pytest.raises(C.ShapeError):
        d_seq_model.condition(C.ClipTokenSequence(features=torch.zeros(shape)))


def test_one_fps_timeline_is_rejected(d_seq_model):
    one_fps = C.Timeline("clip_sequence", 1.0, 60)
    with pytest.raises(C.ContractError, match="2.0 FPS"):
        d_seq_model.condition(C.ClipTokenSequence(features=torch.zeros(1, 60, 512), timeline=one_fps))


def test_rejects_global_and_temporal_inputs(d_seq_model):
    with pytest.raises(C.ForbiddenInputError):
        d_seq_model.condition(H.clip_global(1))
    with pytest.raises(C.ForbiddenInputError):
        d_seq_model.condition(H.temporal_inputs(1))
    with pytest.raises(C.ForbiddenInputError):
        d_seq_model.conditioner.inputs_from_batch({"clip_sequence": torch.zeros(1, 60, 512), "temporal_track": 0})


def test_token_order_changes_the_velocity(active_pair):
    d_seq, _ = active_pair
    z, t = H.latents(1), H.timesteps(1)
    inputs = H.clip_sequence(1)
    reversed_inputs = C.ClipTokenSequence(features=inputs.features.flip(1))
    with torch.no_grad():
        a = d_seq(z, t, inputs)
        b = d_seq(z, t, reversed_inputs)
    assert (a - b).abs().max() > 1e-4
