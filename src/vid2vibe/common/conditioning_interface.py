"""Conditioning interface shared by the three variants.

A conditioner turns validated video features into a :class:`ConditioningOutput`:

* ``tokens`` ``[B, N, D]``: cross-attention tokens for the DiT (``D`` = ``dit.cond_token_dim``);
* ``mask`` ``[B, N]`` bool: valid tokens;
* ``temporal_track`` ``[B, 2, 645]`` or ``None``: D-Temporal's latent-rate track;
* ``keep`` ``[B]`` bool: ``False`` marks an *unconditional* (null) example.

Classifier-free guidance (CFG) semantics follow stable-audio-tools: the null
condition is an all-zero token tensor of the same shape with every position
attended. Vid2Vibe additionally drops the D-Temporal track together with the
tokens (the temporal branch contributes exactly zero for ``keep == False``), so an
unconditional D-Temporal prediction is identical to an unconditional D-Seq one.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass, replace
from typing import Any, Optional

import torch
from torch import nn

from . import contracts as C


@dataclass
class ConditioningOutput:
    tokens: torch.Tensor
    mask: torch.Tensor
    keep: torch.Tensor
    temporal_track: Optional[torch.Tensor] = None

    @property
    def batch_size(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def num_tokens(self) -> int:
        return int(self.tokens.shape[1])

    def validate(self, *, num_tokens: int, token_dim: int, requires_temporal: bool) -> None:
        C.validate_shape(self.tokens, (None, num_tokens, token_dim), "conditioning.tokens")
        C.validate_floating(self.tokens, "conditioning.tokens")
        batch = self.batch_size
        C.validate_mask(self.mask, batch=batch, length=num_tokens, name="conditioning.mask")
        C.validate_shape(self.keep, (batch,), "conditioning.keep")
        if self.keep.dtype != torch.bool:
            raise C.ShapeError(f"conditioning.keep must be torch.bool, got {self.keep.dtype}")
        if requires_temporal:
            if self.temporal_track is None:
                raise C.ContractError("D-Temporal conditioning requires a temporal_track")
            C.validate_temporal_track(self.temporal_track, batch=batch)
        elif self.temporal_track is not None:
            raise C.ForbiddenInputError("This variant's conditioning must not carry a temporal_track")

    def with_keep(self, keep: torch.Tensor) -> "ConditioningOutput":
        """Replace dropped examples (``keep == False``) by the null condition."""
        C.validate_shape(keep, (self.batch_size,), "keep")
        if keep.dtype != torch.bool:
            raise C.ShapeError(f"keep must be torch.bool, got {keep.dtype}")
        keep = keep.to(self.tokens.device)
        tokens = torch.where(keep[:, None, None], self.tokens, torch.zeros_like(self.tokens))
        mask = torch.where(keep[:, None], self.mask, torch.ones_like(self.mask))
        track = self.temporal_track
        if track is not None:
            track = torch.where(keep[:, None, None], track, torch.zeros_like(track))
        return replace(self, tokens=tokens, mask=mask, keep=self.keep & keep, temporal_track=track)

    def null(self) -> "ConditioningOutput":
        """The unconditional counterpart of this batch."""
        return self.with_keep(torch.zeros(self.batch_size, dtype=torch.bool, device=self.tokens.device))

    @property
    def is_unconditional(self) -> torch.Tensor:
        return ~self.keep

    @staticmethod
    def concat(first: "ConditioningOutput", second: "ConditioningOutput") -> "ConditioningOutput":
        if (first.temporal_track is None) != (second.temporal_track is None):
            raise C.ContractError("Cannot concatenate conditioning with and without temporal tracks")
        track = None
        if first.temporal_track is not None:
            track = torch.cat([first.temporal_track, second.temporal_track], dim=0)
        return ConditioningOutput(
            tokens=torch.cat([first.tokens, second.tokens], dim=0),
            mask=torch.cat([first.mask, second.mask], dim=0),
            keep=torch.cat([first.keep, second.keep], dim=0),
            temporal_track=track,
        )


def sample_cfg_keep_mask(
    batch_size: int,
    drop_prob: float,
    *,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Per-example CFG dropout: ``True`` keeps the condition, ``False`` drops it."""
    if not 0.0 <= drop_prob < 1.0:
        raise C.ContractError(f"CFG drop probability must be in [0, 1), got {drop_prob}")
    draw_device = generator.device if generator is not None else device
    keep = torch.rand(batch_size, generator=generator, device=draw_device) >= drop_prob
    return keep if device is None else keep.to(device)


def sinusoidal_positional_encoding(num_positions: int, dim: int, *, base: float = 10_000.0) -> torch.Tensor:
    """Standard fixed sin/cos table ``[num_positions, dim]`` (Vaswani et al., 2017)."""
    if dim % 2:
        raise C.ContractError(f"sinusoidal encoding needs an even dimension, got {dim}")
    positions = torch.arange(num_positions, dtype=torch.float64)[:, None]
    freqs = torch.exp(-math.log(base) * torch.arange(0, dim, 2, dtype=torch.float64) / dim)[None, :]
    table = torch.zeros(num_positions, dim, dtype=torch.float64)
    table[:, 0::2] = torch.sin(positions * freqs)
    table[:, 1::2] = torch.cos(positions * freqs)
    return table.to(torch.float32)


class FeatureProjection(nn.Module):
    """``Linear(F -> D)`` followed by ``LayerNorm(D)``, shared by all CLIP conditioners."""

    def __init__(self, feature_dim: int, token_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, token_dim)
        self.norm = nn.LayerNorm(token_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.norm(self.linear(features))


class BaseConditioner(nn.Module, abc.ABC):
    """Maps a variant's typed inputs to :class:`ConditioningOutput`."""

    variant: C.Variant

    def __init__(self, *, feature_dim: int, token_dim: int, num_tokens: int) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.token_dim = int(token_dim)
        self.num_tokens = int(num_tokens)

    @abc.abstractmethod
    def encode(self, inputs: Any) -> ConditioningOutput:
        """Validate ``inputs`` and produce conditioning for every example."""

    def forward(self, inputs: Any) -> ConditioningOutput:
        output = self.encode(inputs)
        output.validate(
            num_tokens=self.num_tokens,
            token_dim=self.token_dim,
            requires_temporal=self.variant.uses_temporal_track,
        )
        return output

    def null_output(
        self, batch_size: int, *, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32
    ) -> ConditioningOutput:
        """Unconditional conditioning built without any video input."""
        track = None
        if self.variant.uses_temporal_track:
            track = torch.zeros(batch_size, C.TEMPORAL_CHANNELS, C.LATENT_FRAMES, device=device, dtype=dtype)
        return ConditioningOutput(
            tokens=torch.zeros(batch_size, self.num_tokens, self.token_dim, device=device, dtype=dtype),
            mask=torch.ones(batch_size, self.num_tokens, dtype=torch.bool, device=device),
            keep=torch.zeros(batch_size, dtype=torch.bool, device=device),
            temporal_track=track,
        )
