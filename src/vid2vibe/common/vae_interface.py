"""Frozen Stable Audio Open VAE wrapper (stable-audio-tools Oobleck autoencoder).

The VAE is never trained. It is built by stable-audio-tools from the checkpoint's own
configuration (``vae_model_config.json``, or the ``pretransform`` section of the full
``model_config.json``). That configuration is checked against the Vid2Vibe geometry
(64 channels, 2048x downsampling, 44.1 kHz stereo), and weights are loaded *strictly*:
any missing or unexpected key is an error, never a silent partial load.

Tensor layout (channels-first, as in stable-audio-tools):

* ``encode``: audio ``[B, 2, N]`` with ``N % 2048 == 0`` -> latent ``[B, 64, N / 2048]``
* ``decode``: latent ``[B, 64, L]`` -> audio ``[B, 2, L * 2048]``

For a 30 s crop use :func:`crop_to_latent_grid` first: 1,323,000 samples become
1,320,960 samples, which encode to exactly 645 frames.

The weights are gated on Hugging Face (``stabilityai/stable-audio-open-1.0``, Stability
AI Community License). Missing files raise :class:`MissingArtifactError` explaining how
to obtain them; nothing is downloaded unless ``allow_download=True`` is passed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
from torch import nn

from . import contracts as C
from .config import ConfigError, SharedBackendConfig
from .upstream import STABLE_AUDIO_OPEN_VAE, import_backend

#: Prefixes under which autoencoder weights appear in known checkpoint layouts.
_STATE_DICT_PREFIXES: Tuple[str, ...] = ("", "autoencoder.", "model.", "pretransform.model.")


def crop_to_latent_grid(audio: torch.Tensor, ratio: int = C.VAE_DOWNSAMPLING_RATIO) -> torch.Tensor:
    """Trim the trailing samples so the length is a multiple of the downsampling ratio."""
    if audio.dim() != 3:
        raise C.ShapeError(f"audio must be [B, channels, samples], got {list(audio.shape)}")
    usable = (audio.shape[-1] // ratio) * ratio
    if usable == 0:
        raise C.ShapeError(f"audio with {audio.shape[-1]} samples is shorter than one latent frame ({ratio})")
    return audio[..., :usable]


def extract_autoencoder_config(model_config: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a ``create_autoencoder_from_config``-style dict from either SAO config file."""
    sample_rate = model_config.get("sample_rate")
    if model_config.get("model_type") == "autoencoder":
        model = model_config.get("model")
    else:
        pretransform = (model_config.get("model") or {}).get("pretransform") or {}
        if pretransform.get("type") != "autoencoder":
            raise ConfigError("VAE config has neither model_type=autoencoder nor an autoencoder pretransform")
        model = pretransform.get("config")
    if not isinstance(model, Mapping):
        raise ConfigError("VAE config is missing its autoencoder 'model' section")
    return {"model_type": "autoencoder", "sample_rate": sample_rate, "model": dict(model)}


def check_vae_geometry(autoencoder_config: Mapping[str, Any], backend: SharedBackendConfig) -> None:
    """Fail if the checkpoint's VAE does not match the Vid2Vibe latent contract."""
    arch = backend.vae.architecture
    latent = backend.audio_latent
    model = autoencoder_config["model"]
    encoder = model.get("encoder", {})
    decoder = model.get("decoder", {})
    enc_cfg, dec_cfg = encoder.get("config", {}), decoder.get("config", {})
    checks = {
        "sample_rate": (autoencoder_config.get("sample_rate"), latent.sample_rate),
        "io_channels": (model.get("io_channels"), latent.audio_channels),
        "latent_dim": (model.get("latent_dim"), latent.latent_channels),
        "downsampling_ratio": (model.get("downsampling_ratio"), latent.downsampling_ratio),
        "encoder.type": (encoder.get("type"), arch.encoder_type),
        "decoder.type": (decoder.get("type"), arch.encoder_type),
        "encoder.strides": (list(enc_cfg.get("strides", [])), list(arch.strides)),
        "decoder.strides": (list(dec_cfg.get("strides", [])), list(arch.strides)),
        "encoder.latent_dim": (enc_cfg.get("latent_dim"), arch.encoder_latent_dim),
        "decoder.latent_dim": (dec_cfg.get("latent_dim"), arch.latent_dim),
        "encoder.channels": (enc_cfg.get("channels"), arch.channels),
        "encoder.c_mults": (list(enc_cfg.get("c_mults", [])), list(arch.c_mults)),
        "bottleneck.type": ((model.get("bottleneck") or {}).get("type"), arch.bottleneck),
    }
    mismatches = [f"{k}: checkpoint={got!r} expected={want!r}" for k, (got, want) in checks.items() if got != want]
    if mismatches:
        raise ConfigError("Stable Audio Open VAE config does not match the Vid2Vibe contract: " + "; ".join(mismatches))


def _load_raw_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(path)))
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(payload, Mapping) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, Mapping):
        raise ConfigError(f"{path} does not contain a state dict")
    return dict(payload)


def select_autoencoder_state(raw: Mapping[str, torch.Tensor], expected_keys: set) -> Dict[str, torch.Tensor]:
    """Pick the prefix whose stripped keys exactly cover the autoencoder's parameters."""
    for prefix in _STATE_DICT_PREFIXES:
        stripped = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
        if expected_keys <= set(stripped):
            return {k: stripped[k] for k in expected_keys}
    best = max(
        _STATE_DICT_PREFIXES,
        key=lambda p: len(expected_keys & {k[len(p):] for k in raw if k.startswith(p)}),
    )
    found = expected_keys & {k[len(best):] for k in raw if k.startswith(best)}
    missing = sorted(expected_keys - found)
    raise ConfigError(
        f"Checkpoint does not contain a complete Oobleck VAE state dict (best prefix {best!r} is missing "
        f"{len(missing)} of {len(expected_keys)} keys, e.g. {missing[:3]})"
    )


def _missing_artifact_message(directory: Path, files: Tuple[str, ...]) -> str:
    return (
        f"Stable Audio Open VAE files not found in {directory}: {list(files)}.\n"
        f"The weights are gated ({STABLE_AUDIO_OPEN_VAE.license}).\n"
        f"1. Accept the license at https://huggingface.co/{STABLE_AUDIO_OPEN_VAE.repo_id} while signed in.\n"
        "2. Use a token that can read gated repositories (`hf auth login`).\n"
        f"3. hf download {STABLE_AUDIO_OPEN_VAE.repo_id} {' '.join(files)} --local-dir {directory}\n"
        "Keep the weights outside the Git repository and outside iCloud."
    )


class FrozenStableAudioOpenVAE(nn.Module):
    """Frozen Oobleck VAE from Stable Audio Open, wrapped with shape validation."""

    def __init__(self, pretransform: nn.Module, backend: SharedBackendConfig) -> None:
        super().__init__()
        self.pretransform = pretransform
        self.backend = backend
        self.pretransform.requires_grad_(False)
        self.pretransform.eval()

    # ---- construction -------------------------------------------------------------

    @staticmethod
    def artifact_paths(
        backend: SharedBackendConfig, local_dir: Optional[Path] = None, environ: Optional[Mapping[str, str]] = None
    ) -> Tuple[Path, Path]:
        directory = Path(local_dir) if local_dir is not None else backend.paths.vae_dir(environ)
        return directory / backend.vae.config_filename, directory / backend.vae.checkpoint_filename

    @classmethod
    def from_pretrained(
        cls,
        backend: SharedBackendConfig,
        *,
        local_dir: Optional[Path] = None,
        allow_download: bool = False,
        environ: Optional[Mapping[str, str]] = None,
    ) -> "FrozenStableAudioOpenVAE":
        config_path, ckpt_path = cls.artifact_paths(backend, local_dir, environ)
        missing = tuple(p.name for p in (config_path, ckpt_path) if not p.is_file())
        if missing:
            if not allow_download:
                raise C.MissingArtifactError(_missing_artifact_message(config_path.parent, missing))
            _download(backend, config_path.parent, missing)
        with config_path.open("r", encoding="utf-8") as handle:
            autoencoder_config = extract_autoencoder_config(json.load(handle))
        check_vae_geometry(autoencoder_config, backend)

        autoencoders = import_backend("stable_audio_tools.models.autoencoders")
        pretransforms = import_backend("stable_audio_tools.models.pretransforms")
        autoencoder = autoencoders.create_autoencoder_from_config(autoencoder_config)
        state = select_autoencoder_state(_load_raw_state_dict(ckpt_path), set(autoencoder.state_dict()))
        autoencoder.load_state_dict(state, strict=True)
        pretransform = pretransforms.AutoencoderPretransform(autoencoder, scale=1.0, iterate_batch=True)
        return cls(pretransform, backend)

    # ---- behavior -----------------------------------------------------------------

    def train(self, mode: bool = True) -> "FrozenStableAudioOpenVAE":
        """The VAE stays in eval mode regardless of the parent module's mode."""
        super().train(False)
        return self

    @property
    def is_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.parameters()) and not self.pretransform.training

    @torch.no_grad()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        latent_cfg = self.backend.audio_latent
        C.validate_shape(audio, (None, latent_cfg.audio_channels, None), "audio")
        C.validate_floating(audio, "audio")
        if audio.shape[-1] % latent_cfg.downsampling_ratio:
            raise C.ShapeError(
                f"audio length {audio.shape[-1]} is not a multiple of {latent_cfg.downsampling_ratio}; "
                "call crop_to_latent_grid() first"
            )
        z = self.pretransform.encode(audio)
        C.validate_audio_latent(
            z, batch=audio.shape[0], frames=audio.shape[-1] // latent_cfg.downsampling_ratio, name="encoded_latent"
        )
        return z

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        latent_cfg = self.backend.audio_latent
        C.validate_audio_latent(z, frames=None, name="latent")
        audio = self.pretransform.decode(z)
        C.validate_shape(
            audio, (z.shape[0], latent_cfg.audio_channels, z.shape[-1] * latent_cfg.downsampling_ratio), "decoded_audio"
        )
        return audio


def _download(backend: SharedBackendConfig, directory: Path, files: Tuple[str, ...]) -> None:
    """Explicit opt-in download of the gated VAE files into ``directory``."""
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
    except ImportError as exc:  # pragma: no cover - huggingface_hub ships with stable-audio-tools
        raise C.MissingArtifactError(_missing_artifact_message(directory, files)) from exc
    directory.mkdir(parents=True, exist_ok=True)
    for filename in files:
        try:
            hf_hub_download(backend.vae.pretrained_repo, filename, local_dir=str(directory))
        except (GatedRepoError, HfHubHTTPError) as exc:
            raise C.MissingArtifactError(_missing_artifact_message(directory, files) + f"\nDownload error: {exc}") from exc


def vae_artifacts_present(backend: SharedBackendConfig, environ: Optional[Mapping[str, str]] = None) -> bool:
    config_path, ckpt_path = FrozenStableAudioOpenVAE.artifact_paths(backend, environ=environ or os.environ)
    return config_path.is_file() and ckpt_path.is_file()
