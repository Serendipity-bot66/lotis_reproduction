"""Build a trainable LoTIS.

Diverges from the eval path (`localizer.py:232-251`) in exactly three ways, each
for a reason:

  1. `use_nested_tensor=True`. Training requires it -- `model.py:951-952` raises
     outright otherwise. The input must then be a real jagged NestedTensor, not
     the padded tensor eval uses: `use_nested_tensor=True` with a padded input
     dies at `model.py:766` indexging an empty offsets tensor. Verified
     empirically, see the probe in the run log.
  2. `compile=False`. The plan flags `torch.compile` + jagged nesting + non
     -reentrant checkpointing as a fragile combination; deferred until the run
     is known-good.
  3. LayerScale gammas forced to fp32. `layers/layer_scale.py:23` defaults the
     dtype to bfloat16 while the released `final_model.pth` stores all 90 gammas
     as float32 (measured). The eval path never notices because the weights are
     loaded rather than constructed.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig


def force_layerscale_fp32(model: nn.Module) -> int:
    """Match the released checkpoint's dtype. Returns how many were fixed."""
    fixed = 0
    for mod in model.modules():
        if type(mod).__name__ == "LayerScale" and hasattr(mod, "gamma"):
            if mod.gamma.dtype != torch.float32:
                mod.gamma.data = mod.gamma.data.float()
                fixed += 1
    return fixed


def build_model(cfg: ModelConfig, use_nested_tensor: bool = True,
                compile_: bool = False, dropout: float | None = None,
                device: str = "cuda") -> nn.Module:
    from lotis.model import LoTIS

    model = LoTIS(
        feature_dim=cfg.feature_dim,
        input_patches=tuple(cfg.input_patches),
        hidden_dim=cfg.hidden_dim,
        num_heads=cfg.num_heads,
        num_blocks=cfg.num_blocks,
        head_depth=cfg.head_depth,
        max_seq_len=cfg.max_seq_len,
        dropout=cfg.dropout if dropout is None else dropout,
        attention_dropout=cfg.attention_dropout if dropout is None else dropout,
        droppath=cfg.droppath if dropout is None else dropout,
        full_global_attention=True,
        rope_freq_seq=cfg.rope_freq_seq,
        rope_freq_spat=cfg.rope_freq_spat,
        heads=list(cfg.heads),
        use_nested_tensor=use_nested_tensor,
        compile=compile_,
        mini_batch_size=cfg.mini_batch_size,
        layernorm_type=cfg.layernorm_type,
    )
    n = force_layerscale_fp32(model)
    model = model.to(device)
    model._layerscale_fixed = n
    return model


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def strip_compile_prefix(state_dict: dict) -> dict:
    """Drop the `._orig_mod` prefix that `torch.compile` adds.

    The released checkpoint has it on 336 keys; our own checkpoints are saved
    without compile so they must be stripped too, otherwise the two are not
    loadable by the same code path.
    """
    return {k.replace("._orig_mod", ""): v for k, v in state_dict.items()}
