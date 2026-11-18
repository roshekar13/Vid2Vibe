"""D-Seq: latent diffusion conditioned on 60 ordered CLIP tokens at 2 FPS."""

from .conditioner import SequentialCLIPConditioner
from .model import DSeqModel

__all__ = ["DSeqModel", "SequentialCLIPConditioner"]
