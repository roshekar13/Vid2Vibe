"""The shared DiT is the real stable-audio-tools DiffusionTransformer (12 x 768 x 12)."""

from __future__ import annotations

import pytest
import torch

from vid2vibe import build_model
from vid2vibe.common import contracts as C
from vid2vibe.common.diffusion_interface import SharedDiT
from vid2vibe.common.upstream import import_backend

from .. import _helpers as H


def test_denoiser_is_upstream_diffusion_transformer(d_seq_model):
    dit_module = import_backend("stable_audio_tools.models.dit")
    transformer_module = import_backend("stable_audio_tools.models.transformer")
    backbone = d_seq_model.denoiser.backbone
    assert isinstance(backbone, dit_module.DiffusionTransformer)
    assert isinstance(backbone.transformer, transformer_module.ContinuousTransformer)
    assert backbone.diffusion_objective == "v"


def test_dit_matches_proposal_size(d_seq_model):
    backbone = d_seq_model.denoiser.backbone
    transformer = backbone.transformer
    assert len(transformer.layers) == 12
    assert transformer.dim == 768
    block = transformer.layers[0]
    assert block.self_attn.num_heads == 12 and block.self_attn.dim_heads == 64
    assert all(layer.cross_attend for layer in transformer.layers)
    assert transformer.project_in.in_features == 64  # latent channels, no input concat
    assert transformer.project_out.out_features == 64
    assert backbone.to_cond_embed[0].in_features == 768  # cond_token_dim
    assert 140e6 < d_seq_model.denoiser.num_parameters() < 150e6


def test_all_variants_share_identical_dit_architecture(d_global_model, d_seq_model, d_temporal_model):
    reference = {k: v.shape for k, v in d_global_model.denoiser.state_dict().items()}
    for model in (d_seq_model, d_temporal_model):
        assert {k: v.shape for k, v in model.denoiser.state_dict().items()} == reference


def test_synthetic_denoiser_forward_pass(d_seq_model):
    denoiser = d_seq_model.denoiser
    z = H.latents(2)
    with torch.no_grad():
        v = denoiser(z, H.timesteps(2), torch.randn(2, 60, 768))
    assert v.shape == (2, 64, 645) and v.dtype == torch.float32
    assert torch.isfinite(v).all()


def test_untrained_dit_ignores_conditioning(d_seq_model):
    """Upstream zero-initializes every block output, so conditioning has no effect at init."""
    z, t = H.latents(1), H.timesteps(1)
    with torch.no_grad():
        a = d_seq_model.denoiser(z, t, torch.randn(1, 60, 768))
        b = d_seq_model.denoiser(z, t, torch.zeros(1, 60, 768))
    assert torch.equal(a, b)


@pytest.mark.parametrize(
    "z_shape,t_shape,token_shape,error",
    [
        ((2, 64, 644), (2,), (2, 60, 768), C.ShapeError),
        ((2, 32, 645), (2,), (2, 60, 768), C.ShapeError),
        ((64, 645), (2,), (2, 60, 768), C.ShapeError),
        ((2, 64, 645), (3,), (2, 60, 768), C.ShapeError),
        ((2, 64, 645), (2, 1), (2, 60, 768), C.ShapeError),
        ((2, 64, 645), (2,), (2, 60, 512), C.ShapeError),
        ((2, 64, 645), (2,), (3, 60, 768), C.ShapeError),
        ((2, 64, 645), (2,), (2, 768), C.ShapeError),
    ],
)
def test_denoiser_rejects_invalid_shapes(d_seq_model, z_shape, t_shape, token_shape, error):
    with pytest.raises(error):
        d_seq_model.denoiser(torch.zeros(z_shape), torch.full(t_shape, 0.5), torch.zeros(token_shape))


def test_denoiser_rejects_out_of_range_timesteps(d_seq_model):
    with pytest.raises(C.ShapeError, match=r"\[0, 1\]"):
        d_seq_model.denoiser(H.latents(2), torch.tensor([0.5, 250.0]), torch.zeros(2, 60, 768))


def test_partial_cross_attention_mask_is_refused(d_seq_model):
    mask = torch.ones(2, 60, dtype=torch.bool)
    mask[0, 50:] = False
    with pytest.raises(C.UnsupportedBackendFeatureError, match="masks"):
        d_seq_model.denoiser(H.latents(2), H.timesteps(2), torch.zeros(2, 60, 768), mask)


def test_input_additive_validation_and_cleanup(d_seq_model):
    denoiser = d_seq_model.denoiser
    with pytest.raises(C.ShapeError, match="input_additive"):
        denoiser(H.latents(2), H.timesteps(2), torch.zeros(2, 60, 768), None, torch.zeros(2, 645, 64))
    assert denoiser._pending_additive is None
    with pytest.raises(C.ShapeError):
        denoiser(torch.zeros(2, 64, 644), H.timesteps(2), torch.zeros(2, 60, 768), None, torch.zeros(2, 644, 768))
    assert denoiser._pending_additive is None


def test_input_additive_enters_the_representation(d_seq_model):
    denoiser = d_seq_model.denoiser
    z, t, tokens = H.latents(1), H.timesteps(1), torch.zeros(1, 60, 768)
    with torch.no_grad():
        base = denoiser(z, t, tokens)
        zero = denoiser(z, t, tokens, None, torch.zeros(1, 645, 768))
        bumped = torch.zeros(1, 645, 768)
        bumped[:, 300] = 1.0
        changed = denoiser(z, t, tokens, None, bumped)
    assert torch.equal(base, zero)
    assert not torch.allclose(base, changed)
    assert denoiser._pending_additive is None


def test_variants_instantiate_from_configuration(configs):
    for variant, cfg in configs.items():
        model = build_model(variant.value)
        assert model.variant is variant
        assert model.config.backend == cfg.backend
        assert model.num_semantic_tokens == variant.semantic_tokens
        assert isinstance(model.denoiser, SharedDiT)


def test_model_rejects_mismatched_config(configs):
    from vid2vibe.common.config import ConfigError
    from vid2vibe.d_seq.model import DSeqModel

    with pytest.raises(ConfigError, match="d_seq config"):
        DSeqModel(configs[C.Variant.D_GLOBAL])


def test_parameter_breakdown(d_global_model, d_seq_model, d_temporal_model):
    g, s, t = (m.parameter_counts() for m in (d_global_model, d_seq_model, d_temporal_model))
    assert g["denoiser"] == s["denoiser"] == t["denoiser"]
    assert g["conditioner"] == s["conditioner"] == t["conditioner"]
    assert "temporal_branch" not in g and "temporal_branch" not in s
    assert t["temporal_branch"] == (2 * 128 * 5 + 128) + (128 * 768 + 768)


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple MPS device not available")
def test_denoiser_forward_on_mps(d_seq_model):
    import copy

    denoiser = copy.deepcopy(d_seq_model.denoiser).to("mps")
    z, t, tokens = H.latents(1), H.timesteps(1), torch.randn(1, 60, 768)
    with torch.no_grad():
        v_mps = denoiser(z.to("mps"), t.to("mps"), tokens.to("mps")).cpu()
        v_cpu = d_seq_model.denoiser(z, t, tokens)
    assert v_mps.shape == (1, 64, 645) and torch.isfinite(v_mps).all()
    torch.testing.assert_close(v_mps, v_cpu, rtol=1e-3, atol=1e-3)
