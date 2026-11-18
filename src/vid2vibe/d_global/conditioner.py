"""D-Global conditioner: 32 CLIP frame features -> mean pooling -> one token.

D-Global is the no-timing control. Mean pooling is permutation-invariant, so frame
order cannot influence the token. It accepts only :class:`ClipFrameFeatures`;
scene cuts, motion, onsets and reference audio are rejected.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from ..common import contracts as C
from ..common.conditioning_interface import BaseConditioner, ConditioningOutput, FeatureProjection
from ..common.config import GlobalConditioningConfig


class GlobalCLIPConditioner(BaseConditioner):
    variant = C.Variant.D_GLOBAL

    def __init__(self, cfg: GlobalConditioningConfig, *, token_dim: int) -> None:
        cfg.validate()
        super().__init__(feature_dim=cfg.clip_feature_dim, token_dim=token_dim, num_tokens=1)
        self.cfg = cfg
        self.projection = FeatureProjection(cfg.clip_feature_dim, token_dim)

    @staticmethod
    def mean_pool(features: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Masked mean over the frame axis: ``[B, 32, F] -> [B, F]``."""
        if mask is None:
            return features.mean(dim=1)
        weights = mask.to(features.dtype).unsqueeze(-1)
        return (features * weights).sum(dim=1) / weights.sum(dim=1)

    def encode(self, inputs: Any) -> ConditioningOutput:
        if not isinstance(inputs, C.ClipFrameFeatures):
            raise C.ForbiddenInputError(
                f"d_global accepts only ClipFrameFeatures (32 CLIP frames), got {type(inputs).__name__}"
            )
        inputs.validate(self.feature_dim)
        if C.GlobalFrameSpan(inputs.span).value != self.cfg.frame_span:
            raise C.ContractError(
                f"CLIP frames span {C.GlobalFrameSpan(inputs.span).value!r} but the config expects {self.cfg.frame_span!r}"
            )
        pooled = self.mean_pool(inputs.features, inputs.mask)
        tokens = self.projection(pooled).unsqueeze(1)  # [B, 1, D]
        batch = tokens.shape[0]
        return ConditioningOutput(
            tokens=tokens,
            mask=torch.ones(batch, 1, dtype=torch.bool, device=tokens.device),
            keep=torch.ones(batch, dtype=torch.bool, device=tokens.device),
        )

    @staticmethod
    def inputs_from_batch(batch: Mapping[str, Any]) -> C.ClipFrameFeatures:
        """Build typed inputs from a dataloader batch, rejecting disallowed signals."""
        C.check_allowed_inputs(C.Variant.D_GLOBAL, batch.keys())
        if "clip_global" not in batch:
            raise C.ContractError("d_global batch needs 'clip_global' [B, 32, F]")
        return C.ClipFrameFeatures(features=batch["clip_global"], mask=batch.get("clip_global_mask"))
