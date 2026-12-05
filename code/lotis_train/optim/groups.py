"""Split parameters between Muon and CautiousAdamW.

Paper appendix F.2:

    MUON      2-D weight matrices, excluding the prediction head
    AdamW     everything else -- biases, norms, LayerScale, and the whole head

The head exclusion matters: the paper singles it out, presumably because the
recursive decoder is small, deep and sensitive, and an orthogonalised step there
does not have the same scale tolerance as in the encoder trunk.

Returns (name, param) pairs, not bare params, so callers can log or assert on
the assignment without re-deriving it.
"""
from __future__ import annotations

from typing import Iterable

import torch.nn as nn

# Parameters whose name starts with any of these never go to Muon.
ADAMW_PREFIXES = ("center_decoder",)


def is_muon_eligible(name: str, p) -> bool:
    if p.ndim < 2:
        return False
    for prefix in ADAMW_PREFIXES:
        if name == prefix or name.startswith(prefix + "."):
            return False
    return True


def split_params(model: nn.Module) -> tuple[list[tuple[str, nn.Parameter]],
                                            list[tuple[str, nn.Parameter]]]:
    """Return (muon_params, adamw_params)."""
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (muon if is_muon_eligible(name, p) else adamw).append((name, p))
    return muon, adamw


def describe(groups: Iterable[tuple[str, nn.Parameter]]) -> str:
    items = list(groups)
    n = sum(p.numel() for _, p in items)
    return f"{len(items)} tensors, {n/1e6:.2f} M params"
