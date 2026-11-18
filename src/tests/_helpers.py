"""Synthetic-input builders and controlled weight utilities for the architecture tests.

Everything here is synthetic: random tensors, no media, no checkpoints, no network.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
from torch import nn

from vid2vibe.common import contracts as C

FEATURE_DIM = 512  # matches conditioning.clip_feature_dim in every config.yaml


def generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def latents(batch: int = 2, seed: int = 0) -> torch.Tensor:
    return torch.randn(batch, C.LATENT_CHANNELS, C.LATENT_FRAMES, generator=generator(seed))


def timesteps(batch: int = 2, seed: int = 1) -> torch.Tensor:
    # Avoid the exact endpoints so every alpha/sigma is strictly positive.
    return torch.rand(batch, generator=generator(seed)) * 0.9 + 0.05


def clip_global(batch: int = 2, seed: int = 2, mask: Optional[torch.Tensor] = None) -> C.ClipFrameFeatures:
    return C.ClipFrameFeatures(
        features=torch.randn(batch, C.GLOBAL_CLIP_FRAMES, FEATURE_DIM, generator=generator(seed)), mask=mask
    )


def clip_sequence(batch: int = 2, seed: int = 3, mask: Optional[torch.Tensor] = None) -> C.ClipTokenSequence:
    return C.ClipTokenSequence(
        features=torch.randn(batch, C.SEQ_CLIP_TOKENS, FEATURE_DIM, generator=generator(seed)), mask=mask
    )


def cut_pulse_track(cut_times_s, *, sigma_s: float = C.CUT_PULSE_SIGMA_S) -> torch.Tensor:
    """Synthetic scene-cut channel: Gaussian pulses evaluated at latent frame centers."""
    times = C.LATENT_TIMELINE.times_s(dtype=torch.float64)
    track = torch.zeros_like(times)
    for cut in cut_times_s:
        track = torch.maximum(track, torch.exp(-0.5 * ((times - cut) / sigma_s) ** 2))
    return track.to(torch.float32)


def temporal_track(batch: int = 2, seed: int = 4) -> torch.Tensor:
    """``[B, 2, 645]``: Gaussian cut pulses plus a smooth, normalized log-motion curve."""
    g = generator(seed)
    rows = []
    for _ in range(batch):
        cuts = (torch.rand(6, generator=g) * 29.0 + 0.5).tolist()
        motion = torch.cumsum(torch.randn(C.LATENT_FRAMES, generator=g), dim=0)
        motion = (motion - motion.mean()) / motion.std()
        rows.append(torch.stack([cut_pulse_track(cuts), motion.float()]))
    return torch.stack(rows)


def temporal_inputs(batch: int = 2, seed: int = 3, track: Optional[torch.Tensor] = None) -> C.TemporalConditioningInputs:
    return C.TemporalConditioningInputs(
        clip=clip_sequence(batch, seed), track=C.TemporalTrack(values=temporal_track(batch) if track is None else track)
    )


@torch.no_grad()
def perturb_zero_initialized_(module: nn.Module, seed: int, std: float = 0.02, skip_prefixes=()) -> nn.Module:
    """Give every all-zero parameter small random values (a controlled stand-in for trained weights).

    The upstream DiT zero-initializes every block's output projection, so an untrained
    DiT ignores its conditioning entirely. Behavioral tests (order sensitivity, CFG,
    temporal response) need a network whose blocks are active.
    """
    g = generator(seed)
    for name, param in module.named_parameters():
        if any(name.startswith(prefix) for prefix in skip_prefixes):
            continue
        if bool((param == 0).all()):
            param.copy_(torch.randn(param.shape, generator=g) * std)
    return module


def clone(module: nn.Module) -> nn.Module:
    return copy.deepcopy(module)
