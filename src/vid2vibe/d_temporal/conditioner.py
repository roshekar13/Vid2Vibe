"""D-Temporal conditioner: D-Seq's 60 positioned CLIP tokens plus the timing track.

It reuses :class:`~vid2vibe.d_seq.conditioner.SequentialCLIPConditioner` unchanged
(same parameters and parameter names) and adds validation of the two-channel,
latent-rate track and its metadata. The track itself is consumed by
:class:`~vid2vibe.d_temporal.temporal_branch.TemporalBranch` inside the model.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from ..common import contracts as C
from ..common.conditioning_interface import ConditioningOutput
from ..common.config import TemporalConditioningConfig
from ..d_seq.conditioner import SequentialCLIPConditioner


class TemporalConditioner(SequentialCLIPConditioner):
    variant = C.Variant.D_TEMPORAL

    def __init__(self, cfg: TemporalConditioningConfig, *, token_dim: int) -> None:
        super().__init__(cfg, token_dim=token_dim)
        self.track_spec = cfg.track.to_spec()

    def encode(self, inputs: Any) -> ConditioningOutput:
        if not isinstance(inputs, C.TemporalConditioningInputs):
            raise C.ContractError(
                "d_temporal needs TemporalConditioningInputs (60 CLIP tokens + [B, 2, 645] track), got "
                f"{type(inputs).__name__}"
            )
        inputs.validate(self.feature_dim)
        if inputs.track.spec != self.track_spec:
            raise C.ContractError(
                f"temporal track metadata {inputs.track.spec.as_metadata()} does not match the configured "
                f"{self.track_spec.as_metadata()}"
            )
        tokens, mask = self.encode_sequence(inputs.clip)
        return ConditioningOutput(
            tokens=tokens,
            mask=mask,
            keep=torch.ones(tokens.shape[0], dtype=torch.bool, device=tokens.device),
            temporal_track=inputs.track.values.to(device=tokens.device, dtype=tokens.dtype),
        )

    @staticmethod
    def inputs_from_batch(batch: Mapping[str, Any]) -> C.TemporalConditioningInputs:
        C.check_allowed_inputs(C.Variant.D_TEMPORAL, batch.keys())
        for key in ("clip_sequence", "temporal_track"):
            if key not in batch:
                raise C.ContractError(f"d_temporal batch needs {key!r}")
        clip = C.ClipTokenSequence(features=batch["clip_sequence"], mask=batch.get("clip_sequence_mask"))
        return C.TemporalConditioningInputs(clip=clip, track=C.TemporalTrack(values=batch["temporal_track"]))
