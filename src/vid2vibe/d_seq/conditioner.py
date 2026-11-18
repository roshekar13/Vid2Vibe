"""D-Seq conditioner: 60 ordered CLIP features at 2 FPS -> 60 positioned tokens.

Each token is ``LayerNorm(Linear(clip_i)) + PE(i)`` where ``PE`` is a fixed
sinusoidal table over token index ``i`` (token ``i`` sits at crop-relative time
``(i + 0.5) / 2`` s). The positional term is needed because the upstream DiT applies
rotary position only to self-attention; its cross-attention keys carry no position.
The sequence length is fixed at 60 = 30 s x 2 FPS and is never reduced or pooled.
"""

from __future__ import annotations

from typing import Any, Mapping, Tuple

import torch

from ..common import contracts as C
from ..common.conditioning_interface import (
    BaseConditioner,
    ConditioningOutput,
    FeatureProjection,
    sinusoidal_positional_encoding,
)
from ..common.config import SequenceConditioningConfig


class SequentialCLIPConditioner(BaseConditioner):
    variant = C.Variant.D_SEQ

    def __init__(self, cfg: SequenceConditioningConfig, *, token_dim: int) -> None:
        cfg.validate()
        super().__init__(feature_dim=cfg.clip_feature_dim, token_dim=token_dim, num_tokens=cfg.num_tokens)
        self.cfg = cfg
        self.timeline = cfg.timeline
        self.projection = FeatureProjection(cfg.clip_feature_dim, token_dim)
        self.register_buffer(
            "positional_encoding", sinusoidal_positional_encoding(cfg.num_tokens, token_dim), persistent=False
        )

    def encode_sequence(self, clip: C.ClipTokenSequence) -> Tuple[torch.Tensor, torch.Tensor]:
        """Validate and embed the ordered CLIP sequence: returns ``([B, 60, D], [B, 60])``."""
        clip.validate(self.feature_dim)
        if clip.timeline != self.timeline:
            raise C.ContractError(f"CLIP timeline {clip.timeline} does not match the configured {self.timeline}")
        mask = clip.resolved_mask()
        tokens = self.projection(clip.features)
        tokens = tokens + self.positional_encoding.to(dtype=tokens.dtype).unsqueeze(0)
        tokens = tokens * mask.unsqueeze(-1).to(tokens.dtype)  # padded positions carry no content
        return tokens, mask

    def encode(self, inputs: Any) -> ConditioningOutput:
        if not isinstance(inputs, C.ClipTokenSequence):
            raise C.ForbiddenInputError(
                f"d_seq accepts only ClipTokenSequence (60 CLIP tokens at 2 FPS), got {type(inputs).__name__}"
            )
        tokens, mask = self.encode_sequence(inputs)
        return ConditioningOutput(
            tokens=tokens, mask=mask, keep=torch.ones(tokens.shape[0], dtype=torch.bool, device=tokens.device)
        )

    @staticmethod
    def inputs_from_batch(batch: Mapping[str, Any]) -> C.ClipTokenSequence:
        """Build typed inputs from a dataloader batch, rejecting disallowed signals."""
        C.check_allowed_inputs(C.Variant.D_SEQ, batch.keys())
        if "clip_sequence" not in batch:
            raise C.ContractError("d_seq batch needs 'clip_sequence' [B, 60, F]")
        return C.ClipTokenSequence(features=batch["clip_sequence"], mask=batch.get("clip_sequence_mask"))
