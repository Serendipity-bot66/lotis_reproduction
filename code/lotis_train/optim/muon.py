"""Muon optimizer, self-contained.

Paper appendix F.2 specifies MUON for the 2-D weight matrices that are NOT in
the prediction head, with momentum 0.95 and Nesterov, sharing the 5e-4 base LR
with AdamW. The orthogonalised update is far larger than an AdamW step, so the
per-parameter rescaling below is not cosmetic -- it is the difference between a
usable and a divergent run, and the paper does not state which convention was
used.

Three conventions are implemented:

    "muon"  max(1, fan_out/fan_in) ** 0.5     -- what the official Muon repo does
    "sqrt"  (fan_out/fan_in) ** 0.5           -- unclamped variant
    "none"  1.0                               -- raw orthogonalised update

`scale_mode` is the single largest unresolved hyper-parameter in the whole
reproduction (plan risk 3). Stage 4 sweeps it; do not silently change it.

WEIGHT DECAY. Appendix F.2 says "cautious weight decay" (CWD, arXiv 2510.12402),
and the paper's Muon pseudocode is explicit about where the decay goes:

    X <- X - lr * (O + wd * I(O*X >= 0) * X)

with O the Newton-Schulz output (masked, NOT the raw gradient) and X the
parameter BEFORE decay. So the decay is decoupled -- it never enters the
Newton-Schulz input -- but each coordinate is shrunk only when the
orthogonalised update points the same way as the weight itself. Version 1 of
this file decayed unconditionally (`p *= 1 - lr*wd`), which is plain decoupled
decay; that is `wd_mode="decoupled"` here now, kept only to rerun old arms.
"""
from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz iteration approximating the orthogonal factor of G.

    Coefficients from the Muon reference implementation; they are chosen to
    maximise the slope at zero over the quintic family, which is what makes 5
    steps enough. Runs in bf16 -- the iterates are bounded, so there is no
    precision concern, and it is several times faster.
    """
    if G.ndim < 2:
        raise ValueError(f"Newton-Schulz needs a matrix or a batch of them, got ndim={G.ndim}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


def _scale(update: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return update
    ratio = update.size(-2) / update.size(-1)
    if mode == "muon":
        return update * max(1.0, ratio) ** 0.5
    if mode == "sqrt":
        return update * ratio ** 0.5
    raise ValueError(f"unknown scale_mode {mode!r}")


class Muon(Optimizer):
    """Momentum + Nesterov + Newton-Schulz orthogonalisation.

    Every parameter handed to Muon must be at least 2-D; the parameter split in
    `groups.py` is what guarantees that.
    """

    def __init__(self, params, lr: float = 5e-4, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5,
                 scale_mode: str = "muon", weight_decay: float = 0.0,
                 wd_mode: str = "cwd"):
        if lr < 0.0:
            raise ValueError(f"invalid lr {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"invalid momentum {momentum}")
        if scale_mode not in ("muon", "sqrt", "none"):
            raise ValueError(f"invalid scale_mode {scale_mode!r}")
        if wd_mode not in ("cwd", "decoupled"):
            raise ValueError(f"invalid wd_mode {wd_mode!r}")
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, scale_mode=scale_mode,
                        weight_decay=weight_decay, wd_mode=wd_mode)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            wd = group["weight_decay"]
            # Defaults reproduce checkpoints written before wd_mode existed:
            # they were trained with unconditional decoupled decay.
            wd_mode = group.get("wd_mode", "decoupled")
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim < 2:
                    raise ValueError(
                        f"Muon received a {g.ndim}-D parameter of shape {tuple(g.shape)}; "
                        "the parameter split is wrong"
                    )

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]

                buf.lerp_(g, 1.0 - momentum)
                # `.lerp` on a clone: never mutate the caller's grad in place
                update = g.lerp(buf, momentum) if group["nesterov"] else buf.clone()

                update = zeropower_via_newtonschulz5(update, steps=group["ns_steps"])
                update = _scale(update, group["scale_mode"])

                if wd:
                    if wd_mode == "cwd":
                        # I(O * X >= 0) per coordinate, X = the pre-decay
                        # parameter. `>=` (not `>`) is the paper's choice: a zero
                        # product decays too.
                        mask = (update * p) >= 0
                        p.addcmul_(p, mask.to(p.dtype), value=-lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)

                p.add_(update, alpha=-lr)
        return loss
