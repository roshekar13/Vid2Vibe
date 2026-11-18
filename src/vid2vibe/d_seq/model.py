"""D-Seq model: 60 ordered CLIP tokens read by the shared DiT's cross-attention."""

from __future__ import annotations

from typing import Optional

from ..common import contracts as C
from ..common.base_model import Vid2VibeLatentDiffusion
from ..common.config import VariantConfig, load_variant_config
from .conditioner import SequentialCLIPConditioner


class DSeqModel(Vid2VibeLatentDiffusion):
    variant = C.Variant.D_SEQ

    def __init__(
        self, config: Optional[VariantConfig] = None, conditioner: Optional[SequentialCLIPConditioner] = None
    ) -> None:
        config = self.check_config(config or load_variant_config(self.variant))
        if conditioner is None:
            conditioner = SequentialCLIPConditioner(config.conditioning, token_dim=config.backend.dit.cond_token_dim)
        super().__init__(config, conditioner)
