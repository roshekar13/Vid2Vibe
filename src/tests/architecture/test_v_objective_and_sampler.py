"""v-objective algebra, guidance, and the upstream DDIM sampler (synthetic oracle only)."""

from __future__ import annotations

import math

import pytest
import torch

from vid2vibe.common import contracts as C
from vid2vibe.common.diffusion_interface import DDIMSampler, VObjective, classifier_free_guidance
from vid2vibe.common.upstream import import_backend

from .. import _helpers as H

OBJ = VObjective()


def _batch(seed=0, batch=4):
    g = H.generator(seed)
    z0 = torch.randn(batch, 64, 645, generator=g)
    eps = torch.randn(batch, 64, 645, generator=g)
    t = torch.tensor([0.0, 0.25, 0.7, 1.0])[:batch]
    return z0, eps, t


def test_schedule_is_variance_preserving_and_matches_upstream():
    t = torch.linspace(0, 1, 101)
    alpha, sigma = OBJ.alpha_sigma(t)
    torch.testing.assert_close(alpha**2 + sigma**2, torch.ones_like(t))
    up_alpha, up_sigma = import_backend("stable_audio_tools.inference.sampling").get_alphas_sigmas(t)
    torch.testing.assert_close(alpha, up_alpha)
    torch.testing.assert_close(sigma, up_sigma)
    assert alpha[0] == 1 and sigma[0] == 0
    assert alpha[-1] == pytest.approx(0, abs=1e-7) and sigma[-1] == 1


def test_forward_process_and_target_formulas():
    z0, eps, t = _batch()
    alpha = torch.cos(t * math.pi / 2)[:, None, None]
    sigma = torch.sin(t * math.pi / 2)[:, None, None]
    torch.testing.assert_close(OBJ.add_noise(z0, eps, t), alpha * z0 + sigma * eps)
    torch.testing.assert_close(OBJ.target(z0, eps, t), alpha * eps - sigma * z0)


def test_target_matches_upstream_training_wrapper_formula():
    """stable_audio_tools.training.diffusion: noised = x*a + n*s ; targets = n*a - x*s."""
    z0, eps, t = _batch(1)
    a, s = import_backend("stable_audio_tools.inference.sampling").get_alphas_sigmas(t)
    a, s = a[:, None, None], s[:, None, None]
    torch.testing.assert_close(OBJ.add_noise(z0, eps, t), z0 * a + eps * s)
    torch.testing.assert_close(OBJ.target(z0, eps, t), eps * a - z0 * s)


def test_clean_latent_and_noise_are_recoverable_from_v():
    z0, eps, t = _batch(2)
    z_t = OBJ.add_noise(z0, eps, t)
    v = OBJ.target(z0, eps, t)
    torch.testing.assert_close(OBJ.predict_z0(z_t, v, t), z0, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(OBJ.predict_eps(z_t, v, t), eps, rtol=1e-5, atol=1e-5)


def test_endpoints():
    z0, eps, _ = _batch(3, batch=2)
    zero, one = torch.zeros(2), torch.ones(2)
    torch.testing.assert_close(OBJ.add_noise(z0, eps, zero), z0)
    torch.testing.assert_close(OBJ.target(z0, eps, zero), eps)
    torch.testing.assert_close(OBJ.add_noise(z0, eps, one), eps, atol=1e-6, rtol=0)
    torch.testing.assert_close(OBJ.target(z0, eps, one), -z0, atol=1e-6, rtol=0)


def test_v_is_a_rotation_of_signal_and_noise():
    """(z_t, v) is an orthonormal rotation of (z_0, eps): norms are preserved."""
    z0, eps, t = _batch(4)
    z_t, v = OBJ.add_noise(z0, eps, t), OBJ.target(z0, eps, t)
    lhs = z_t.pow(2).sum(dim=(1, 2)) + v.pow(2).sum(dim=(1, 2))
    rhs = z0.pow(2).sum(dim=(1, 2)) + eps.pow(2).sum(dim=(1, 2))
    torch.testing.assert_close(lhs, rhs, rtol=1e-5, atol=1e-2)


def test_loss():
    z0, eps, t = _batch(5)
    v = OBJ.target(z0, eps, t)
    assert OBJ.loss(v, v).item() == 0.0
    assert OBJ.loss(v + 1.0, v).item() == pytest.approx(1.0)
    with pytest.raises(C.ShapeError):
        OBJ.loss(v, v[:, :, :-1])


def test_objective_validates_inputs():
    z0, eps, t = _batch(6)
    with pytest.raises(C.ShapeError):
        OBJ.add_noise(z0, eps[:, :, :10], t)
    with pytest.raises(C.ShapeError):
        OBJ.add_noise(z0, eps, t[:2])
    with pytest.raises(C.ShapeError):
        OBJ.add_noise(z0, eps, t + 2.0)


def test_classifier_free_guidance_algebra():
    g = H.generator(7)
    v_c, v_u = torch.randn(2, 64, 645, generator=g), torch.randn(2, 64, 645, generator=g)
    torch.testing.assert_close(classifier_free_guidance(v_c, v_u, 1.0), v_c)
    torch.testing.assert_close(classifier_free_guidance(v_c, v_u, 0.0), v_u)
    torch.testing.assert_close(classifier_free_guidance(v_c, v_u, 3.0), v_u + 3.0 * (v_c - v_u))


def test_guidance_equals_upstream_vanilla_cfg_in_denoised_space():
    """Upstream DiT (apg_scale=0): combine x0 estimates, then convert back to v."""
    g = H.generator(8)
    x = torch.randn(2, 64, 645, generator=g)
    v_c, v_u = torch.randn(2, 64, 645, generator=g), torch.randn(2, 64, 645, generator=g)
    t = torch.tensor([0.3, 0.8])
    alpha, sigma = OBJ.alpha_sigma(t)
    a, s = alpha[:, None, None], sigma[:, None, None]
    cond_denoised, uncond_denoised = x * a - v_c * s, x * a - v_u * s
    cfg_denoised = cond_denoised + (3.0 - 1) * (cond_denoised - uncond_denoised)
    upstream_v = (x * a - cfg_denoised) / s
    torch.testing.assert_close(classifier_free_guidance(v_c, v_u, 3.0), upstream_v, rtol=1e-5, atol=1e-5)


def test_ddim_schedule():
    t = DDIMSampler(steps=250).schedule()
    assert t.shape == (250,)
    assert t[0] == 1.0 and t[-1] > 0
    assert bool((t[1:] < t[:-1]).all())
    torch.testing.assert_close(t, torch.linspace(1, 0, 251)[:-1])


def test_ddim_sampler_recovers_target_with_oracle_velocity():
    """With an oracle v-predictor for a fixed z0, upstream v-DDIM must land on z0 exactly."""
    z0 = torch.randn(1, 64, 645, generator=H.generator(9))
    noise = torch.randn(1, 64, 645, generator=H.generator(10))

    def oracle(x, t):
        alpha, sigma = OBJ.alpha_sigma(t)
        eps_hat = (x - alpha[:, None, None] * z0) / sigma[:, None, None]
        return alpha[:, None, None] * eps_hat - sigma[:, None, None] * z0

    out = DDIMSampler(steps=250).sample(oracle, noise)
    torch.testing.assert_close(out, z0, rtol=1e-4, atol=1e-4)


def test_ddim_sampler_from_config(configs):
    sampler = DDIMSampler.from_config(configs[C.Variant.D_SEQ].backend.sampling)
    assert (sampler.steps, sampler.eta) == (250, 0.0)


def test_model_sampling_entry_point_wiring(d_seq_model, monkeypatch):
    """Exercise sample_latents' plumbing with an oracle velocity instead of the untrained DiT."""
    z0 = torch.randn(1, 64, 645, generator=H.generator(11))
    seen = {}

    def oracle_guided(z_t, t, cond, guidance_scale=None):
        seen["scale"], seen["tokens"] = guidance_scale, cond.tokens.shape
        alpha, sigma = OBJ.alpha_sigma(t)
        eps_hat = (z_t - alpha[:, None, None] * z0) / sigma[:, None, None]
        return alpha[:, None, None] * eps_hat - sigma[:, None, None] * z0

    monkeypatch.setattr(d_seq_model, "guided_velocity", oracle_guided)
    out = d_seq_model.sample_latents(H.clip_sequence(1), torch.randn(1, 64, 645), steps=25)
    assert seen == {"scale": None, "tokens": (1, 60, 768)}
    torch.testing.assert_close(out, z0, rtol=1e-4, atol=1e-4)
    with pytest.raises(C.ShapeError):
        d_seq_model.sample_latents(H.clip_sequence(1), torch.randn(1, 64, 600))
