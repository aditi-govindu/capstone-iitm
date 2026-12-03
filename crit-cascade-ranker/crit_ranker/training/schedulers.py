"""Learning-rate schedules."""
from __future__ import annotations

import math

import torch
from torch.optim.lr_scheduler import LambdaLR


def warmup_cosine_schedule(optimizer: torch.optim.Optimizer, total_steps: int, warmup_fraction: float = 0.05,
                           min_lr_ratio: float = 0.0) -> LambdaLR:
    """Linear warm-up for ``warmup_fraction`` of the run, then cosine decay to ``min_lr_ratio``."""
    total_steps = max(1, int(total_steps))
    warmup = int(round(total_steps * warmup_fraction)) if warmup_fraction > 0 else 0

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total_steps - warmup))
        progress = min(1.0, max(0.0, progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)
