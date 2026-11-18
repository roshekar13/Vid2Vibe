"""Functional backend smoke tests (MODEL_BUILDING.md §7.3, items 2 and 5).

MODEL_BUILDING.md §7.3 asks for a VAE encode/decode and a sampler/decoder smoke
test, while §10 forbids "VAE encoding" and "inference". These tests resolve that
conservatively: they are skipped unless the gated Stable Audio Open VAE checkpoint
is on disk *and* ``VID2VIBE_RUN_BACKEND_SMOKE=1`` is set. They use an in-memory
synthetic tone (never training media), keep nothing on disk, and compute no metrics.

§7.3 items 1, 3 (via architecture), and 4 run by default in tests/architecture.
"""

from __future__ import annotations

import math

import pytest
import torch

from vid2vibe.common import contracts as C
from vid2vibe.common.config import SharedBackendConfig
from vid2vibe.common.vae_interface import FrozenStableAudioOpenVAE, crop_to_latent_grid, vae_artifacts_present

from ..conftest import backend_smoke_enabled

BACKEND = SharedBackendConfig()

def _smoke_skip_reasons() -> list:
    reasons = []
    if not vae_artifacts_present(BACKEND):
        reasons.append(
            "BLOCKED: Stable Audio Open VAE checkpoint not on disk (gated HF repo returned 403; accept the "
            f"license, then download vae_model.ckpt and vae_model_config.json to {BACKEND.paths.vae_dir()})"
        )
    if not backend_smoke_enabled():
        reasons.append("DEFERRED: set VID2VIBE_RUN_BACKEND_SMOKE=1 to opt in (MODEL_BUILDING.md §7.3 vs §10)")
    return reasons


_REASONS = _smoke_skip_reasons()
requires_checkpoint_and_opt_in = pytest.mark.skipif(bool(_REASONS), reason=" | ".join(_REASONS) or "enabled")


def _tone(seconds: float = 30.0) -> torch.Tensor:
    n = int(seconds * C.SAMPLE_RATE_HZ)
    t = torch.arange(n) / C.SAMPLE_RATE_HZ
    wave = 0.2 * torch.sin(2 * math.pi * 440.0 * t)
    return torch.stack([wave, wave])[None]


@pytest.fixture(scope="module")
def vae():
    return FrozenStableAudioOpenVAE.from_pretrained(BACKEND)


@pytest.mark.requires_vae_checkpoint
@pytest.mark.backend_smoke
@requires_checkpoint_and_opt_in
def test_vae_loads_frozen(vae):
    assert vae.is_frozen
    assert vae.pretransform.downsampling_ratio == 2048 and vae.pretransform.encoded_channels == 64


@pytest.mark.requires_vae_checkpoint
@pytest.mark.backend_smoke
@requires_checkpoint_and_opt_in
def test_vae_encode_decode_round_trip_shapes(vae):
    audio = crop_to_latent_grid(_tone())
    z = vae.encode(audio)
    assert z.shape == (1, 64, 645)
    recon = vae.decode(z)
    assert recon.shape == audio.shape
    assert torch.isfinite(recon).all()


@pytest.mark.requires_vae_checkpoint
@pytest.mark.backend_smoke
@requires_checkpoint_and_opt_in
@pytest.mark.skipif(not torch.cuda.is_available(), reason="BLOCKED: sampler/decoder smoke test needs a CUDA GPU (§7.3 item 5)")
def test_sampler_decoder_smoke(vae, d_seq_model):  # pragma: no cover - not runnable on this machine
    noise = torch.randn(1, 64, 645)
    from .. import _helpers as H

    z = d_seq_model.sample_latents(H.clip_sequence(1), noise, steps=2)
    assert vae.decode(z).shape == (1, 2, C.LATENT_GRID_SAMPLES)
