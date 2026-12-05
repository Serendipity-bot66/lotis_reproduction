"""Linear warmup then cosine decay.

Paper appendix F.2: base lr 5e-4, linear warmup over 2000 steps, then cosine.
The warmup length is in *steps*, not epochs, so it must be recomputed if the
batch size changes -- at the paper's effective batch of 64 it is ~2000 steps.
"""
from __future__ import annotations

import math


def warmup_cosine(step: int, total_steps: int, warmup_steps: int,
                  base_lr: float, min_lr_frac: float = 0.0) -> float:
    """LR multiplier-free helper: returns the absolute learning rate for `step`.

    `step` is 0-based; step 0 is the first optimizer update.
    """
    if total_steps <= 0:
        return base_lr
    floor = base_lr * min_lr_frac
    if warmup_steps > 0 and step < warmup_steps:
        # +1 so the very first step is not exactly zero, which would make the
        # first update a no-op and hide wiring bugs
        return base_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return floor
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return floor + (base_lr - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizers, lr: float) -> None:
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = lr
