"""Optimizer, learning-rate schedule, EMA, and a resumable deterministic sampler."""

from __future__ import annotations

import copy
from typing import Iterator

import torch
from torch import nn
from torch.utils.data import Sampler

from .config import TrainConfig


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    o = cfg.optimizer
    return torch.optim.AdamW(params, lr=o.lr, betas=tuple(o.betas), weight_decay=o.weight_decay, eps=o.eps)


def inverse_lr_multiplier(step: int, *, inv_gamma: float, power: float, warmup: float) -> float:
    """stable-audio-tools ``InverseLR`` closed form (final_lr = 0):

    ``(1 - warmup ** (step + 1)) * (1 + step / inv_gamma) ** -power``
    """
    return (1.0 - warmup ** (step + 1)) * (1.0 + step / inv_gamma) ** (-power)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainConfig) -> torch.optim.lr_scheduler.LambdaLR:
    s = cfg.scheduler
    if s.type == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: inverse_lr_multiplier(step, inv_gamma=s.inv_gamma, power=s.power, warmup=s.warmup)
    )


class EMA:
    """Exponential moving average of all parameters, with power-law warmup.

    ``decay(n) = min(beta, 1 - (1 + n) ** -power)`` for the n-th update, as in
    ema-pytorch, which stable-audio-tools uses with ``beta=0.9999, power=3/4``.
    Buffers are copied, not averaged.
    """

    def __init__(self, model: nn.Module, *, beta: float, power: float, update_after_step: int = 0) -> None:
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.beta, self.power, self.update_after_step = beta, power, update_after_step
        self.num_updates = 0

    def decay(self) -> float:
        return min(self.beta, max(0.0, 1.0 - (1.0 + self.num_updates) ** (-self.power)))

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        if step < self.update_after_step:
            self.model.load_state_dict(model.state_dict())
            return
        decay = self.decay()
        ema_params = dict(self.model.named_parameters())
        for name, param in model.named_parameters():
            ema_params[name].lerp_(param.detach().to(ema_params[name].dtype), 1.0 - decay)
        ema_buffers = dict(self.model.named_buffers())
        for name, buf in model.named_buffers():
            ema_buffers[name].copy_(buf)
        self.num_updates += 1

    def state_dict(self) -> dict:
        return {"model": self.model.state_dict(), "num_updates": self.num_updates}

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.num_updates = int(state["num_updates"])

    def to(self, device) -> "EMA":
        self.model.to(device)
        return self


class ResumableSampler(Sampler[int]):
    """Infinite stream of dataset indices: epoch ``e`` is ``randperm(N, seed + e)``.

    Position ``k`` of the stream depends only on ``(seed, N, k)``, so resuming at
    ``start = steps_done * effective_batch`` reproduces the uninterrupted order.
    """

    def __init__(self, num_items: int, *, seed: int, start: int = 0) -> None:
        if num_items < 1:
            raise ValueError("sampler needs at least one item")
        self.num_items, self.seed, self.start = num_items, seed, start

    def __iter__(self) -> Iterator[int]:
        position = self.start
        while True:
            epoch, offset = divmod(position, self.num_items)
            perm = torch.randperm(self.num_items, generator=torch.Generator().manual_seed(self.seed + epoch))
            for index in perm[offset:].tolist():
                yield index
                position += 1

    def __len__(self) -> int:  # pragma: no cover - infinite; DataLoader only needs it when asked
        return 2**62
