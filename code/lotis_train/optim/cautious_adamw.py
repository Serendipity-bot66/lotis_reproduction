"""AdamW with Cautious Weight Decay (arXiv 2510.12402) and an optional cautious mask.

Two different papers get conflated by the appendix line "cautious weight decay",
and version 1 of this file implemented the wrong one for the decay:

  CWD -- "Cautious Weight Decay" (arXiv 2510.12402). Decoupled decay, masked
      per coordinate by the agreement between the update and the parameter:

          x <- x - lr * (u + wd * I(u*x >= 0) * x)

      u is the optimizer update BEFORE decay. One line, optimizer-agnostic, no
      new hyper-parameters. This is what the appendix means.

  Cautious Optimizers (Liang et al., ICML 2024). A different mask, on a
      different quantity: the UPDATE is zeroed where it disagrees in sign with
      the GRADIENT, then rescaled by 1/mean(mask). Nothing to do with decay.

`wd_mode` selects the decay rule; `precond_mask` selects whether the ICML'24
mask is applied to the gradient-driven update at all. The appendix does not ask
for the latter, so it is off by default -- turning it on is a departure that has
to be argued for, not a default.

    wd_mode="cwd"        theta -= lr*wd*I(u*theta>=0)*theta        [default]
    wd_mode="decoupled"  theta *= 1 - lr*wd                        (plain AdamW)
    wd_mode="legacy"     version-1 behaviour: wd*theta folded into the update
                         and then run through the ICML'24 mask. Only for
                         reproducing runs made before 2026-10-26.

WHICH VECTOR THE MASK READS. The paper's generic rule is u = the update actually
applied, but its AdamW pseudocode writes the mask as I(m_t * x_t >= 0), i.e. on
the raw first moment. That is not a real ambiguity: the preconditioner
1/(sqrt(v_hat)+eps) is strictly positive, so it cannot change any sign and the
two masks are identical entrywise. This file masks the applied update, which is
what the generic rule says and what Muon's pseudocode does with O_t.
"""
from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer

WD_MODES = ("cwd", "decoupled", "legacy")
PRECOND_MASKS = ("none", "grad")


class CautiousAdamW(Optimizer):
    def __init__(self, params, lr: float = 5e-4, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, wd_mode: str = "cwd",
                 precond_mask: str = "none", mask_floor: float = 1e-3):
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"invalid betas {betas}")
        if wd_mode not in WD_MODES:
            raise ValueError(f"invalid wd_mode {wd_mode!r}")
        if precond_mask not in PRECOND_MASKS:
            raise ValueError(f"invalid precond_mask {precond_mask!r}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        wd_mode=wd_mode, precond_mask=precond_mask,
                        mask_floor=mask_floor)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            # Missing keys mean a checkpoint written before 2026-10-26, i.e. a
            # legacy run: honour what it was trained with rather than silently
            # switching it to CWD mid-flight.
            wd_mode = group.get("wd_mode", "legacy")
            precond_mask = group.get("precond_mask", "grad")

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                state["step"] += 1
                t = state["step"]

                exp_avg.mul_(b1).add_(g, alpha=1.0 - b1)
                exp_avg_sq.mul_(b2).addcmul_(g, g, value=1.0 - b2)

                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                # Adam update with bias correction folded in
                update = (exp_avg / bc1) / ((exp_avg_sq / bc2).sqrt_().add_(eps))

                if wd and wd_mode == "legacy" and group.get("mask_scope", "full") == "grad":
                    # version 1, mask_scope="grad": decay stays unmasked
                    p.mul_(1.0 - lr * wd)
                    update = _cautious(update, g, group["mask_floor"])
                elif wd and wd_mode == "legacy":
                    # version 1, mask_scope="full" (the default every old run
                    # used): decay enters the update and is masked with it
                    update = _cautious(update + wd * p, g, group["mask_floor"])
                else:
                    if precond_mask == "grad":
                        update = _cautious(update, g, group["mask_floor"])
                    if wd:
                        if wd_mode == "cwd":
                            mask = (update * p) >= 0
                            p.addcmul_(p, mask.to(p.dtype), value=-lr * wd)
                        else:                      # "decoupled"
                            p.mul_(1.0 - lr * wd)

                p.add_(update, alpha=-lr)
        return loss


def _cautious(update: torch.Tensor, grad: torch.Tensor, floor: float) -> torch.Tensor:
    """Zero out sign-disagreeing coordinates, rescale to preserve magnitude."""
    mask = (update * grad > 0).to(update.dtype)
    mask.div_(mask.mean().clamp_(min=floor))
    return update * mask
