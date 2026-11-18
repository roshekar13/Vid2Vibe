"""D-Global: latent diffusion conditioned on one mean-pooled CLIP token."""

from .conditioner import GlobalCLIPConditioner
from .model import DGlobalModel

__all__ = ["DGlobalModel", "GlobalCLIPConditioner"]
