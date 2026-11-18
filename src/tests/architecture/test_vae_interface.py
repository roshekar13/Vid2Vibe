"""Frozen Stable Audio Open VAE interface: geometry, config checks, strict loading, errors.

No test here loads real VAE weights or encodes audio. Tests that need the gated
checkpoint live in tests/integration/test_backend_smoke.py and are skipped unless
it is present and explicitly enabled.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from vid2vibe.common import contracts as C
from vid2vibe.common.config import ConfigError, SharedBackendConfig
from vid2vibe.common.upstream import STABLE_AUDIO_TOOLS, import_backend
from vid2vibe.common.vae_interface import (
    FrozenStableAudioOpenVAE,
    check_vae_geometry,
    crop_to_latent_grid,
    extract_autoencoder_config,
    select_autoencoder_state,
)

BACKEND = SharedBackendConfig()
UPSTREAM_VAE_CONFIG = (
    Path.home() / "vid2vibe_data/third_party/stable-audio-tools/stable_audio_tools/configs/model_configs"
    / "autoencoders/stable_audio_2_0_vae.json"
)


def _autoencoder_config_from_contract() -> dict:
    arch = BACKEND.vae.architecture
    return {
        "model_type": "autoencoder",
        "sample_rate": 44100,
        "model": {
            "encoder": {
                "type": "oobleck",
                "config": {
                    "in_channels": 2,
                    "channels": arch.channels,
                    "c_mults": list(arch.c_mults),
                    "strides": list(arch.strides),
                    "latent_dim": arch.encoder_latent_dim,
                    "use_snake": True,
                },
            },
            "decoder": {
                "type": "oobleck",
                "config": {
                    "out_channels": 2,
                    "channels": arch.channels,
                    "c_mults": list(arch.c_mults),
                    "strides": list(arch.strides),
                    "latent_dim": arch.latent_dim,
                    "use_snake": True,
                    "final_tanh": False,
                },
            },
            "bottleneck": {"type": "vae"},
            "latent_dim": 64,
            "downsampling_ratio": 2048,
            "io_channels": 2,
        },
    }


@pytest.mark.parametrize("samples,frames", [(1_323_000, 645), (1_320_960, 645), (1_323_008, 646)])
def test_upstream_oobleck_encoder_geometry(samples, frames):
    """Run the real upstream OobleckEncoder at reduced *width* (same strides/kernels).

    This probes downsampling arithmetic only; channel width does not affect output
    length. It is not a VAE and its output is never used as a latent.
    """
    autoencoders = import_backend("stable_audio_tools.models.autoencoders")
    probe = autoencoders.OobleckEncoder(
        in_channels=2, channels=1, c_mults=[1, 2, 4, 8, 16], strides=list(C.VAE_ENCODER_STRIDES), latent_dim=2
    ).eval()
    with torch.no_grad():
        out = probe(torch.zeros(1, 2, samples))
    assert out.shape[-1] == frames == C.oobleck_latent_frames(samples)


def test_crop_to_latent_grid():
    audio = torch.zeros(2, 2, 1_323_000)
    cropped = crop_to_latent_grid(audio)
    assert cropped.shape == (2, 2, C.LATENT_GRID_SAMPLES)
    assert C.oobleck_latent_frames(cropped.shape[-1]) == C.LATENT_FRAMES
    with pytest.raises(C.ShapeError):
        crop_to_latent_grid(torch.zeros(2, 1_323_000))
    with pytest.raises(C.ShapeError):
        crop_to_latent_grid(torch.zeros(1, 2, 100))


def test_contract_geometry_passes_check():
    check_vae_geometry(_autoencoder_config_from_contract(), BACKEND)


@pytest.mark.skipif(not UPSTREAM_VAE_CONFIG.is_file(), reason="local stable-audio-tools clone not present")
def test_contract_matches_upstream_sao_vae_config():
    """Cross-check against upstream's MIT-licensed Oobleck VAE config at the pinned commit."""
    upstream = json.loads(UPSTREAM_VAE_CONFIG.read_text())
    check_vae_geometry(extract_autoencoder_config(upstream), BACKEND)


def test_full_model_config_layout_is_supported():
    full = {"sample_rate": 44100, "model": {"pretransform": {"type": "autoencoder", "config": _autoencoder_config_from_contract()["model"]}}}
    check_vae_geometry(extract_autoencoder_config(full), BACKEND)
    with pytest.raises(ConfigError):
        extract_autoencoder_config({"model": {"pretransform": {"type": "wavelet"}}})


@pytest.mark.parametrize(
    "path,value",
    [
        (("model", "latent_dim"), 32),
        (("model", "downsampling_ratio"), 1024),
        (("model", "encoder", "config", "strides"), [4, 4, 8, 8]),
        (("sample_rate",), 48000),
        (("model", "bottleneck", "type"), "rvq"),
    ],
)
def test_geometry_mismatch_is_rejected(path, value):
    cfg = _autoencoder_config_from_contract()
    node = cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ConfigError, match="does not match"):
        check_vae_geometry(cfg, BACKEND)


def test_missing_checkpoint_raises_with_instructions(tmp_path):
    with pytest.raises(C.MissingArtifactError) as info:
        FrozenStableAudioOpenVAE.from_pretrained(BACKEND, local_dir=tmp_path)
    message = str(info.value)
    assert "vae_model.ckpt" in message and "Accept the license" in message
    assert "stabilityai/stable-audio-open-1.0" in message
    assert not any(tmp_path.iterdir()), "nothing may be downloaded without allow_download=True"


def test_default_artifact_location_is_under_data_root(tmp_path):
    config_path, ckpt_path = FrozenStableAudioOpenVAE.artifact_paths(BACKEND, environ={"VID2VIBE_DATA_ROOT": str(tmp_path)})
    assert ckpt_path == tmp_path.resolve() / "checkpoints/pretrained/stable-audio-open-1.0/vae_model.ckpt"
    assert config_path.name == "vae_model_config.json"


def test_strict_state_dict_selection():
    expected = {"encoder.w", "decoder.w"}
    tensor = torch.zeros(1)
    assert set(select_autoencoder_state({"encoder.w": tensor, "decoder.w": tensor}, expected)) == expected
    lightning = {"autoencoder.encoder.w": tensor, "autoencoder.decoder.w": tensor, "discriminator.x": tensor}
    assert set(select_autoencoder_state(lightning, expected)) == expected
    full_model = {"pretransform.model.encoder.w": tensor, "pretransform.model.decoder.w": tensor, "model.dit.x": tensor}
    assert set(select_autoencoder_state(full_model, expected)) == expected
    with pytest.raises(ConfigError, match="missing 1 of 2"):
        select_autoencoder_state({"autoencoder.encoder.w": tensor}, expected)


class _ShapeOnlyPretransformDouble(nn.Module):
    """Test double for wrapper mechanics only (freezing, validation). Not a VAE."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def encode(self, audio):
        return torch.zeros(audio.shape[0], 64, audio.shape[-1] // 2048)

    def decode(self, z):
        return torch.zeros(z.shape[0], 2, z.shape[-1] * 2048)


def test_wrapper_freezes_and_validates():
    vae = FrozenStableAudioOpenVAE(_ShapeOnlyPretransformDouble(), BACKEND)
    assert vae.is_frozen
    vae.train()
    assert vae.is_frozen and not vae.training
    container = nn.Sequential(vae).train()
    assert not vae.training
    assert vae.encode(torch.zeros(1, 2, C.LATENT_GRID_SAMPLES)).shape == (1, 64, 645)
    assert vae.decode(torch.zeros(1, 64, 645)).shape == (1, 2, C.LATENT_GRID_SAMPLES)
    with pytest.raises(C.ShapeError, match="multiple of 2048"):
        vae.encode(torch.zeros(1, 2, 1_323_000))
    with pytest.raises(C.ShapeError):
        vae.encode(torch.zeros(1, 1, C.LATENT_GRID_SAMPLES))
    with pytest.raises(C.ShapeError):
        vae.decode(torch.zeros(1, 32, 645))
    del container


def test_backend_commit_is_recorded():
    assert len(STABLE_AUDIO_TOOLS.commit) == 40
