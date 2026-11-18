"""D-Temporal timing branch: two latent-rate channels -> additive DiT signal.

::

    track [B, 2, 645]
      -> Conv1d(2 -> H, kernel k, "same" padding)     local temporal features
      -> SiLU
      -> Linear(H -> embed_dim), zero-initialized       per-frame projection
      -> [B, 645, embed_dim]                            added to the DiT input representation

The convolution keeps frame alignment (odd kernel, symmetric padding, stride 1), so
frame ``k`` of the output depends only on track frames ``k - k//2 .. k + k//2``
(about +/-93 ms for ``k = 5`` at 21.53 Hz). The projection's weight and bias start
at exactly zero, so an untrained D-Temporal produces the same velocity as a D-Seq
with identical shared weights. Gradients still reach the projection (its input is
non-zero), so the branch can learn.

For classifier-free guidance the branch output is multiplied by the per-example
``keep`` mask: a dropped (unconditional) example receives no timing signal at all.

Note: the project proposal designates ``temporal_branch.py`` for human finalization
and validation by the team. This implementation is a reviewed starting point that
satisfies the architecture contract and its tests.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from ..common import contracts as C
from ..common.config import TemporalBranchConfig


class TemporalBranch(nn.Module):
    def __init__(self, cfg: TemporalBranchConfig, *, embed_dim: int) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embed_dim = int(embed_dim)
        self.conv = nn.Conv1d(
            cfg.in_channels, cfg.hidden_channels, kernel_size=cfg.conv_kernel_size, padding=cfg.conv_kernel_size // 2
        )
        self.activation = nn.SiLU()
        self.projection = nn.Linear(cfg.hidden_channels, self.embed_dim)
        self.reset_projection()

    def reset_projection(self) -> None:
        """Zero-initialize the output projection (D-Temporal == D-Seq at initialization)."""
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    @property
    def projection_is_zero(self) -> bool:
        return bool((self.projection.weight == 0).all()) and bool((self.projection.bias == 0).all())

    def features(self, track: torch.Tensor) -> torch.Tensor:
        """Hidden temporal features ``[B, H, T]`` before the projection."""
        C.validate_temporal_track(track)
        return self.activation(self.conv(track))

    def forward(self, track: torch.Tensor, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        hidden = self.features(track)  # [B, H, T]
        signal = self.projection(hidden.transpose(1, 2))  # [B, T, E]
        if keep is not None:
            C.validate_shape(keep, (track.shape[0],), "keep")
            signal = signal * keep.to(dtype=signal.dtype)[:, None, None]
        return signal
