"""Diffusion interface: v-objective, guidance, DDIM sampling, and the shared DiT.

Objective (cosine v-diffusion, identical to ``stable_audio_tools``)::

    alpha_t = cos(pi t / 2),  sigma_t = sin(pi t / 2),  t in [0, 1]
    z_t     = alpha_t * z_0 + sigma_t * eps
    v       = alpha_t * eps - sigma_t * z_0          (regression target)
    z_0     = alpha_t * z_t - sigma_t * v            (recovery from a prediction)
    eps     = sigma_t * z_t + alpha_t * v

Guidance (vanilla classifier-free guidance at scale ``s``)::

    v_cfg = v_uncond + s * (v_cond - v_uncond)

This equals upstream's ``DiffusionTransformer`` CFG with ``apg_scale=0`` and no
norm threshold, because the denoised estimate is affine in ``v``. Vid2Vibe runs
CFG itself instead of through the DiT's built-in path: upstream keeps
``local_add_cond`` in the unconditional branch, which would leak D-Temporal's
timing signal into the unconditional prediction.

Sampling uses upstream ``sample_v`` (v-diffusion DDIM, ``eta = 0``) on the upstream
``build_schedule(..., include_endpoint=False)`` grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch
from torch import nn

from . import contracts as C
from .config import DiTConfig, SamplingConfig
from .upstream import import_backend

VelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


# --------------------------------------------------------------------------------------
# v-objective
# --------------------------------------------------------------------------------------


def _expand(coeff: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return coeff.reshape(coeff.shape + (1,) * (like.dim() - coeff.dim())).to(like.dtype)


class VObjective:
    """Cosine-schedule v-prediction (Salimans and Ho, 2022) as used by stable-audio-tools."""

    @staticmethod
    def alpha_sigma(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t = t.to(torch.float32)
        return torch.cos(t * math.pi / 2), torch.sin(t * math.pi / 2)

    @staticmethod
    def _check(z: torch.Tensor, t: torch.Tensor, name: str) -> None:
        if z.dim() < 2:
            raise C.ShapeError(f"{name} must be batched, got shape {list(z.shape)}")
        C.validate_timesteps(t, batch=z.shape[0])

    def add_noise(self, z0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """``z_t = alpha_t * z_0 + sigma_t * eps``."""
        self._check(z0, t, "z0")
        if eps.shape != z0.shape:
            raise C.ShapeError(f"noise shape {list(eps.shape)} must equal latent shape {list(z0.shape)}")
        alpha, sigma = self.alpha_sigma(t)
        return _expand(alpha, z0) * z0 + _expand(sigma, z0) * eps

    def target(self, z0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """``v = alpha_t * eps - sigma_t * z_0``."""
        self._check(z0, t, "z0")
        if eps.shape != z0.shape:
            raise C.ShapeError(f"noise shape {list(eps.shape)} must equal latent shape {list(z0.shape)}")
        alpha, sigma = self.alpha_sigma(t)
        return _expand(alpha, z0) * eps - _expand(sigma, z0) * z0

    def predict_z0(self, z_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        self._check(z_t, t, "z_t")
        alpha, sigma = self.alpha_sigma(t)
        return _expand(alpha, z_t) * z_t - _expand(sigma, z_t) * v

    def predict_eps(self, z_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        self._check(z_t, t, "z_t")
        alpha, sigma = self.alpha_sigma(t)
        return _expand(sigma, z_t) * z_t + _expand(alpha, z_t) * v

    @staticmethod
    def loss(v_pred: torch.Tensor, v_target: torch.Tensor) -> torch.Tensor:
        """Mean squared error between predicted and target velocity."""
        if v_pred.shape != v_target.shape:
            raise C.ShapeError(f"prediction {list(v_pred.shape)} and target {list(v_target.shape)} differ")
        return torch.mean((v_pred.float() - v_target.float()) ** 2)


def classifier_free_guidance(v_cond: torch.Tensor, v_uncond: torch.Tensor, scale: float) -> torch.Tensor:
    """``v_uncond + scale * (v_cond - v_uncond)``; ``scale = 1`` returns ``v_cond``."""
    if v_cond.shape != v_uncond.shape:
        raise C.ShapeError(f"conditional {list(v_cond.shape)} and unconditional {list(v_uncond.shape)} differ")
    return v_uncond + scale * (v_cond - v_uncond)


# --------------------------------------------------------------------------------------
# DDIM sampler (upstream implementation)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DDIMSampler:
    """Deterministic v-diffusion DDIM using ``stable_audio_tools.inference.sampling``."""

    steps: int = 250
    eta: float = 0.0

    @classmethod
    def from_config(cls, cfg: SamplingConfig) -> "DDIMSampler":
        cfg.validate()
        return cls(steps=cfg.steps, eta=cfg.eta)

    def schedule(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """Times ``t_0 = 1 > t_1 > ... > t_{steps-1} > 0`` (the final step outputs ``z_0``)."""
        sampling = import_backend("stable_audio_tools.inference.sampling")
        return sampling.build_schedule(steps=self.steps, sigma_max=1.0, include_endpoint=False, device=device)

    @torch.no_grad()
    def sample(self, velocity_fn: VelocityFn, noise: torch.Tensor) -> torch.Tensor:
        """Integrate from pure noise ``z_1 = noise`` to a clean latent estimate."""
        sampling = import_backend("stable_audio_tools.inference.sampling")
        t = self.schedule(noise.device)

        def model_fn(x: torch.Tensor, t_batch: torch.Tensor, **_: object) -> torch.Tensor:
            return velocity_fn(x, t_batch.to(torch.float32))

        return sampling.sample_v(model_fn, noise, sigmas=t, eta=self.eta, disable_tqdm=True)


# --------------------------------------------------------------------------------------
# Shared DiT (upstream DiffusionTransformer)
# --------------------------------------------------------------------------------------


class SharedDiT(nn.Module):
    """Wrapper around ``stable_audio_tools.models.dit.DiffusionTransformer``.

    The same class and configuration are used by all three variants. Inputs:

    * ``z_t`` ``[B, 64, T]`` noisy latent, ``t`` ``[B]`` in ``[0, 1]``;
    * ``tokens`` ``[B, N, cond_token_dim]`` cross-attention conditioning;
    * ``token_mask`` ``[B, N]`` bool (see the note below);
    * ``input_additive`` ``[B, T, embed_dim]`` or ``None``: a per-frame signal added to
      the transformer's input representation, right after its input projection
      (``transformer.project_in``) and before the first block. D-Temporal uses it;
      D-Global and D-Seq pass ``None``.

    The additive term enters through a PyTorch forward hook on ``project_in``; the
    upstream module itself is not modified. The timestep embedding is prepended as a
    token *after* ``project_in``, so the additive signal aligns exactly with the
    latent frames.

    Masks: upstream ``DiffusionTransformer.forward`` at the pinned commit discards
    ``cross_attn_cond_mask`` ("Temporarily disabling conditioning masks"). Rather than
    silently attending to padding, a mask with any ``False`` entry raises
    :class:`~vid2vibe.common.contracts.UnsupportedBackendFeatureError`. Full 30 s
    crops (the planned data contract) always produce all-valid masks.
    """

    def __init__(self, cfg: DiTConfig, *, latent_frames: int = C.LATENT_FRAMES) -> None:
        super().__init__()
        cfg.validate()
        dit_module = import_backend("stable_audio_tools.models.dit")
        self.cfg = cfg
        self.latent_frames = int(latent_frames)
        self.backbone = dit_module.DiffusionTransformer(
            io_channels=cfg.io_channels,
            patch_size=cfg.patch_size,
            embed_dim=cfg.embed_dim,
            cond_token_dim=cfg.cond_token_dim,
            project_cond_tokens=cfg.project_cond_tokens,
            global_cond_dim=0,
            depth=cfg.depth,
            num_heads=cfg.num_heads,
            transformer_type=cfg.transformer_type,
            global_cond_type=cfg.global_cond_type,
            diffusion_objective="v",
            timestep_features_type=cfg.timestep_features_type,
        )
        self._pending_additive: Optional[torch.Tensor] = None
        self.backbone.transformer.project_in.register_forward_hook(self._inject_additive)

    @property
    def embed_dim(self) -> int:
        return self.cfg.embed_dim

    @property
    def cond_token_dim(self) -> int:
        return self.cfg.cond_token_dim

    def _inject_additive(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> Optional[torch.Tensor]:
        additive = self._pending_additive
        if additive is None:
            return None
        if additive.shape != output.shape:
            raise C.ShapeError(
                f"input_additive {list(additive.shape)} must match the DiT input representation {list(output.shape)}"
            )
        return output + additive.to(dtype=output.dtype)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
        input_additive: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        C.validate_audio_latent(z_t, frames=self.latent_frames, name="z_t")
        batch = z_t.shape[0]
        C.validate_timesteps(t, batch=batch, name="t")
        C.validate_shape(tokens, (batch, None, self.cfg.cond_token_dim), "tokens")
        C.validate_floating(tokens, "tokens")
        if token_mask is not None:
            C.validate_mask(token_mask, batch=batch, length=tokens.shape[1], name="token_mask")
            if not bool(token_mask.all()):
                raise C.UnsupportedBackendFeatureError(
                    "stable-audio-tools @3241adb ignores cross-attention masks in DiffusionTransformer.forward, "
                    "so partially masked conditioning cannot be honored. Use full 30 s crops (all tokens valid)."
                )
        if input_additive is not None:
            C.validate_shape(input_additive, (batch, z_t.shape[2], self.cfg.embed_dim), "input_additive")
            C.validate_floating(input_additive, "input_additive")
        self._pending_additive = input_additive
        try:
            v = self.backbone(z_t, t, cross_attn_cond=tokens, cfg_scale=1.0, cfg_dropout_prob=0.0)
        finally:
            self._pending_additive = None
        C.validate_audio_latent(v, batch=batch, frames=z_t.shape[2], name="predicted_velocity")
        return v

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
