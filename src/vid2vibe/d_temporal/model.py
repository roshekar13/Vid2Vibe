"""D-Temporal model: D-Seq plus an additive, zero-initialized timing branch."""

from __future__ import annotations

from typing import Optional

import torch

from ..common import contracts as C
from ..common.conditioning_interface import ConditioningOutput
from ..common.config import VariantConfig, load_variant_config
from ..d_seq.model import DSeqModel
from .conditioner import TemporalConditioner
from .temporal_branch import TemporalBranch


class DTemporalModel(DSeqModel):
    """Same conditioner parameters, DiT, and objective as D-Seq, plus ``temporal_branch``.

    ``state_dict`` keys are D-Seq's keys plus ``temporal_branch.*``, so a D-Seq
    state dict loads into D-Temporal with only the temporal branch missing.
    """

    variant = C.Variant.D_TEMPORAL

    def __init__(self, config: Optional[VariantConfig] = None) -> None:
        config = self.check_config(config or load_variant_config(self.variant))
        conditioner = TemporalConditioner(config.conditioning, token_dim=config.backend.dit.cond_token_dim)
        super().__init__(config, conditioner)
        self.temporal_branch = TemporalBranch(
            config.conditioning.temporal_branch, embed_dim=config.backend.dit.embed_dim
        )

    def input_additive(self, cond: ConditioningOutput) -> Optional[torch.Tensor]:
        if cond.temporal_track is None:
            raise C.ContractError("D-Temporal conditioning is missing its temporal track")
        return self.temporal_branch(cond.temporal_track, keep=cond.keep)
