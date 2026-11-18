"""Variant-independent latent diffusion model.

``Vid2VibeLatentDiffusion`` = variant conditioner + the shared DiT + the v-objective
+ DDIM sampling. Variants differ only in their conditioner and, for D-Temporal,
the additive temporal branch (via :meth:`input_additive`). The frozen VAE is not
part of this module: training reads precomputed latents, and decoding is a
separate step through :class:`~vid2vibe.common.vae_interface.FrozenStableAudioOpenVAE`.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch
from torch import nn

from . import contracts as C
from .conditioning_interface import BaseConditioner, ConditioningOutput, sample_cfg_keep_mask
from .config import ConfigError, VariantConfig, config_to_dict
from .diffusion_interface import DDIMSampler, SharedDiT, VObjective, classifier_free_guidance


class Vid2VibeLatentDiffusion(nn.Module):
    """``(z_t, t, conditioning) -> v`` for one Vid2Vibe variant."""

    variant: C.Variant

    @classmethod
    def check_config(cls, config: VariantConfig) -> VariantConfig:
        """Fail fast (before any module is built) if ``config`` belongs to another variant."""
        if not isinstance(config, VariantConfig):
            raise ConfigError(f"{cls.__name__} needs a VariantConfig, got {type(config).__name__}")
        if config.variant is not cls.variant:
            raise ConfigError(f"{cls.__name__} needs a {cls.variant.value} config, got {config.variant.value}")
        config.validate()
        return config

    def __init__(self, config: VariantConfig, conditioner: BaseConditioner) -> None:
        super().__init__()
        self.check_config(config)
        if conditioner.variant is not self.variant:
            raise ConfigError(f"{type(self).__name__} got a {conditioner.variant.value} conditioner")
        if conditioner.token_dim != config.backend.dit.cond_token_dim:
            raise ConfigError("conditioner token_dim must equal dit.cond_token_dim")
        self.config = config
        self.conditioner = conditioner
        self.denoiser = SharedDiT(config.backend.dit, latent_frames=config.backend.audio_latent.latent_frames)
        self.objective = VObjective()

    # ---- conditioning -------------------------------------------------------------

    @property
    def cfg_dropout_prob(self) -> float:
        return self.config.backend.diffusion.cfg_dropout_prob

    @property
    def num_semantic_tokens(self) -> int:
        return self.conditioner.num_tokens

    def condition(self, inputs: Any) -> ConditioningOutput:
        return self.conditioner(inputs)

    def null_condition(self, batch_size: int, *, device: torch.device, dtype: torch.dtype) -> ConditioningOutput:
        return self.conditioner.null_output(batch_size, device=device, dtype=dtype)

    def sample_cfg_keep(
        self, batch_size: int, *, device: Optional[torch.device] = None, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Per-example keep mask for classifier-free conditioning dropout (p = 0.1)."""
        return sample_cfg_keep_mask(batch_size, self.cfg_dropout_prob, device=device, generator=generator)

    def input_additive(self, cond: ConditioningOutput) -> Optional[torch.Tensor]:
        """Per-frame signal added to the DiT input representation (D-Temporal only)."""
        return None

    # ---- prediction ---------------------------------------------------------------

    def denoise(self, z_t: torch.Tensor, t: torch.Tensor, cond: ConditioningOutput) -> torch.Tensor:
        """Predicted velocity for already-built conditioning."""
        if cond.batch_size != z_t.shape[0]:
            raise C.ShapeError(f"conditioning batch {cond.batch_size} != latent batch {z_t.shape[0]}")
        return self.denoiser(z_t, t, cond.tokens, cond.mask, self.input_additive(cond))

    def forward(
        self, z_t: torch.Tensor, t: torch.Tensor, inputs: Any, *, keep: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Velocity given typed inputs; ``keep[i] == False`` makes example ``i`` unconditional."""
        cond = self.condition(inputs)
        if keep is not None:
            cond = cond.with_keep(keep)
        return self.denoise(z_t, t, cond)

    def unconditional_velocity(self, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        cond = self.null_condition(z_t.shape[0], device=z_t.device, dtype=z_t.dtype)
        return self.denoise(z_t, t, cond)

    def guided_velocity(
        self, z_t: torch.Tensor, t: torch.Tensor, cond: ConditioningOutput, guidance_scale: Optional[float] = None
    ) -> torch.Tensor:
        """Classifier-free guided velocity (one batched forward for both branches)."""
        scale = self.config.backend.sampling.guidance_scale if guidance_scale is None else float(guidance_scale)
        if scale == 1.0:
            return self.denoise(z_t, t, cond)
        both = ConditioningOutput.concat(cond, cond.null())
        v = self.denoise(torch.cat([z_t, z_t], dim=0), torch.cat([t, t], dim=0), both)
        v_cond, v_uncond = v.chunk(2, dim=0)
        return classifier_free_guidance(v_cond, v_uncond, scale)

    @torch.no_grad()
    def sample_latents(
        self,
        inputs: Any,
        noise: torch.Tensor,
        *,
        guidance_scale: Optional[float] = None,
        steps: Optional[int] = None,
    ) -> torch.Tensor:
        """DDIM sampling (250 steps, guidance 3.0 by default).

        This is the inference entry point for MODEL_TRAINING.md. Model building does
        not call it on a real model: without trained weights it would not produce
        meaningful latents.
        """
        C.validate_audio_latent(noise, frames=self.config.backend.audio_latent.latent_frames, name="noise")
        cond = self.condition(inputs)
        sampler = DDIMSampler(steps=steps or self.config.backend.sampling.steps, eta=self.config.backend.sampling.eta)
        return sampler.sample(lambda x, t: self.guided_velocity(x, t, cond, guidance_scale), noise)

    # ---- introspection ------------------------------------------------------------

    def parameter_counts(self) -> Dict[str, int]:
        counts = {name: sum(p.numel() for p in module.parameters()) for name, module in self.named_children()}
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts

    def describe(self) -> Mapping[str, Any]:
        return {
            "variant": self.variant.value,
            "semantic_tokens": self.num_semantic_tokens,
            "uses_temporal_track": self.variant.uses_temporal_track,
            "parameters": self.parameter_counts(),
            "config": config_to_dict(self.config),
        }
