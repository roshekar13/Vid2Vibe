"""Conditional/unconditional paths and classifier-free conditioning dropout (p = 0.1)."""

from __future__ import annotations

import pytest
import torch

from vid2vibe.common import contracts as C
from vid2vibe.common.conditioning_interface import ConditioningOutput, sample_cfg_keep_mask
from vid2vibe.common.diffusion_interface import classifier_free_guidance

from .. import _helpers as H


def _inputs(variant, batch=2):
    return {
        C.Variant.D_GLOBAL: lambda: H.clip_global(batch),
        C.Variant.D_SEQ: lambda: H.clip_sequence(batch),
        C.Variant.D_TEMPORAL: lambda: H.temporal_inputs(batch),
    }[variant]()


@pytest.fixture(scope="module")
def active_models(active_d_global, active_pair):
    d_seq, d_temporal = active_pair
    with torch.no_grad():
        d_temporal = H.clone(d_temporal)
        d_temporal.temporal_branch.projection.weight.normal_(0, 0.05, generator=H.generator(50))
    return {C.Variant.D_GLOBAL: active_d_global, C.Variant.D_SEQ: d_seq, C.Variant.D_TEMPORAL: d_temporal}


def test_keep_mask_rate_matches_dropout_probability(d_seq_model):
    keep = d_seq_model.sample_cfg_keep(200_000, generator=H.generator(0))
    assert keep.dtype == torch.bool and keep.shape == (200_000,)
    assert (~keep).float().mean().item() == pytest.approx(0.1, abs=0.003)
    assert torch.equal(keep, d_seq_model.sample_cfg_keep(200_000, generator=H.generator(0)))
    with pytest.raises(C.ContractError):
        sample_cfg_keep_mask(4, 1.0)


@pytest.mark.parametrize("variant", list(C.Variant))
def test_null_condition_representation(variant, d_global_model, d_seq_model, d_temporal_model):
    model = {C.Variant.D_GLOBAL: d_global_model, C.Variant.D_SEQ: d_seq_model, C.Variant.D_TEMPORAL: d_temporal_model}[variant]
    cond = model.condition(_inputs(variant))
    null = cond.null()
    assert null.tokens.shape == cond.tokens.shape and bool((null.tokens == 0).all())
    assert bool(null.mask.all()) and not bool(null.keep.any())
    built = model.null_condition(2, device=torch.device("cpu"), dtype=torch.float32)
    assert torch.equal(built.tokens, null.tokens) and torch.equal(built.mask, null.mask)
    if variant.uses_temporal_track:
        assert bool((null.temporal_track == 0).all()) and built.temporal_track.shape == (2, 2, 645)
    else:
        assert null.temporal_track is None and built.temporal_track is None


def test_with_keep_is_per_example(d_seq_model):
    cond = d_seq_model.condition(H.clip_sequence(3))
    keep = torch.tensor([True, False, True])
    mixed = cond.with_keep(keep)
    assert torch.equal(mixed.tokens[0], cond.tokens[0]) and torch.equal(mixed.tokens[2], cond.tokens[2])
    assert bool((mixed.tokens[1] == 0).all())
    assert torch.equal(mixed.keep, keep)
    with pytest.raises(C.ShapeError):
        cond.with_keep(torch.tensor([True, False]))
    with pytest.raises(C.ShapeError):
        cond.with_keep(torch.tensor([1, 0, 1]))


def test_concat_requires_matching_structure(d_seq_model, d_temporal_model):
    a = d_seq_model.condition(H.clip_sequence(1))
    b = d_temporal_model.condition(H.temporal_inputs(1))
    with pytest.raises(C.ContractError):
        ConditioningOutput.concat(a, b)


@pytest.mark.parametrize("variant", list(C.Variant))
def test_conditional_and_unconditional_paths(variant, active_models):
    model = active_models[variant]
    z, t, inputs = H.latents(2), H.timesteps(2), _inputs(variant)
    with torch.no_grad():
        v_cond = model(z, t, inputs)
        v_uncond = model.unconditional_velocity(z, t)
        v_all_dropped = model(z, t, inputs, keep=torch.zeros(2, dtype=torch.bool))
        v_mixed = model(z, t, inputs, keep=torch.tensor([True, False]))
    assert v_cond.shape == v_uncond.shape == (2, 64, 645)
    assert (v_cond - v_uncond).abs().max() > 1e-4, "conditioning must matter in an active network"
    torch.testing.assert_close(v_all_dropped, v_uncond)
    torch.testing.assert_close(v_mixed[0], v_cond[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_mixed[1], v_uncond[1], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("variant", list(C.Variant))
def test_guided_velocity(variant, active_models):
    model = active_models[variant]
    z, t, inputs = H.latents(2), H.timesteps(2), _inputs(variant)
    with torch.no_grad():
        cond = model.condition(inputs)
        v_cond = model.denoise(z, t, cond)
        v_uncond = model.denoise(z, t, cond.null())
        guided_default = model.guided_velocity(z, t, cond)
        guided_one = model.guided_velocity(z, t, cond, guidance_scale=1.0)
    expected = classifier_free_guidance(v_cond, v_uncond, 3.0)
    torch.testing.assert_close(guided_default, expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(guided_one, v_cond)
    assert model.config.backend.sampling.guidance_scale == 3.0
