"""Vid2Vibe: latent-diffusion video-to-music models (D-Global, D-Seq, D-Temporal).

Model building only: these classes define and validate the architecture. Training,
inference, and evaluation follow MODEL_TRAINING.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Union

from .common.config import VariantConfig, load_variant_config
from .common.contracts import Variant

if TYPE_CHECKING:  # pragma: no cover
    from .common.base_model import Vid2VibeLatentDiffusion

__version__ = "0.1.0"


def build_model(variant_or_config: Union[Variant, str, VariantConfig]) -> "Vid2VibeLatentDiffusion":
    """Instantiate a variant from its name or a loaded :class:`VariantConfig`."""
    config = (
        variant_or_config
        if isinstance(variant_or_config, VariantConfig)
        else load_variant_config(variant_or_config)
    )
    if config.variant is Variant.D_GLOBAL:
        from .d_global.model import DGlobalModel

        return DGlobalModel(config)
    if config.variant is Variant.D_SEQ:
        from .d_seq.model import DSeqModel

        return DSeqModel(config)
    from .d_temporal.model import DTemporalModel

    return DTemporalModel(config)


__all__ = ["Variant", "VariantConfig", "__version__", "build_model", "load_variant_config"]
