"""Training for the three Vid2Vibe variants (shared config, deterministic, resumable)."""

from .config import TrainConfig, load_train_config
from .trainer import Trainer

__all__ = ["TrainConfig", "Trainer", "load_train_config"]
