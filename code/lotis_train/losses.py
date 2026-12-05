"""The three LoTIS training losses, plus the recursive-iteration weighting.

Paper appendix F.2:

    L_pos    weight 10.0   coordinate regression, VISIBLE frames only
    L_vis    weight  1.0   binary cross-entropy, ALL valid frames
    L_dist   weight  6.0   distance regression, VISIBLE frames only
    w_k = 0.8 ** (K-1-k)   per recursive iteration k = 0..K-1

Three things here are load-bearing and none of them announce themselves when
wrong -- the run just converges to a worse place:

1. **The mask.** The model pads its per-trajectory output to the batch maximum
   with literal zeros (`prediction_head.py:238`). Padded coordinates therefore
   *already* equal a zero target, so a missing mask on L_pos costs nothing. But
   BCE(0, 0) = 0.693, so a missing mask on L_vis leaves a floor of
   `0.693 * n_padded / n_valid` that no amount of training removes. If the
   visibility loss plateaus at a stubbornly round-looking constant, suspect the
   mask before suspecting the model.

2. **The visibility head emits raw logits**, not probabilities
   (`prediction_head.py:240`), so it must meet `binary_cross_entropy_with_logits`
   and never a sigmoid. The eval path sigmoids them itself
   (`localizer.py:519-520`).

3. **Coordinates are (row, col)**, row first (`prediction_head.py:239` splits
   `[..., :2]`; `nav_eval/methods/lotis.py:181-182` reads px from index 1 and py
   from index 0). Swapping them trains fine and localises badly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class LossWeights:
    pos: float = 10.0
    vis: float = 1.0
    dist: float = 6.0
    # "l1" per the paper's appendix text; the released final_config.yaml names
    # the keys CENTER_MSE / DISTANCES_MSE, which is evidence for "mse". Kept
    # switchable and recorded per run -- see plan risk 5.
    pos_form: str = "l1"
    dist_form: str = "l1"
    # geometric iteration weighting: w_k = gamma ** (K-1-k)
    gamma: float = 0.8
    # how to normalise the weighted sum across iterations.
    #   "K"    divide by K          -- what the paper states
    #   "sum"  divide by sum(w_k)   -- makes it a true weighted mean
    # Only the GLOBAL scale differs between these; the relative emphasis of early
    # vs late iterations is identical, and the global scale is absorbable into
    # the learning rate. Recorded, not important.
    iter_norm: str = "K"
    eps: float = 1e-8


@dataclass
class Targets:
    """Padded targets, ordered exactly like the model's output pairs.

    coords  [P, S, 2]  (row, col) in [-1, 1]
    vis     [P, S]     1.0 visible / 0.0 not
    dist    [P, S]     Euclidean distance normalised to [0, 1]
    mask    [P, S]     1.0 for real frames, 0.0 for padding
    """
    coords: torch.Tensor
    vis: torch.Tensor
    dist: torch.Tensor
    mask: torch.Tensor
    meta: dict = field(default_factory=dict)

    @property
    def visible(self) -> torch.Tensor:
        """Frames that count for coordinate and distance regression."""
        return self.mask * (self.vis > 0.5).to(self.mask.dtype)


def build_targets(per_traj_labels: list[torch.Tensor],
                  traj_query_counts,
                  s_max: int,
                  device,
                  dtype=torch.float32) -> Targets:
    """Pack per-trajectory label arrays into the model's pair-ordered layout.

    `per_traj_labels[i]` is [S_i, 4] with columns (row, col, visible, distance)
    -- the layout `datagen/labels.py::compute_labels` produces.

    The model repeats each trajectory's features `traj_query_counts[i]` times
    (`model.py:972`), so the padded target must repeat identically or every
    pair after the first would be supervised against the wrong trajectory. That
    is a silent, plausible-looking mistake: the loss still falls, just to a
    worse value.
    """
    counts = torch.as_tensor(traj_query_counts).long().tolist()
    if len(counts) != len(per_traj_labels):
        raise ValueError(f"{len(counts)} query counts for {len(per_traj_labels)} trajectories")

    coords, vis, dist, mask = [], [], [], []
    for lab, n_q in zip(per_traj_labels, counts):
        lab = lab.to(device=device, dtype=dtype)
        s_i = lab.shape[0]
        if s_i > s_max:
            raise ValueError(f"trajectory has {s_i} frames but s_max={s_max}")

        c = torch.zeros(s_max, 2, device=device, dtype=dtype)
        v = torch.zeros(s_max, device=device, dtype=dtype)
        d = torch.zeros(s_max, device=device, dtype=dtype)
        m = torch.zeros(s_max, device=device, dtype=dtype)

        c[:s_i] = lab[:, :2]
        v[:s_i] = lab[:, 2]
        d[:s_i] = lab[:, 3]
        m[:s_i] = 1.0

        for _ in range(n_q):
            coords.append(c)
            vis.append(v)
            dist.append(d)
            mask.append(m)

    return Targets(
        coords=torch.stack(coords),
        vis=torch.stack(vis),
        dist=torch.stack(dist),
        mask=torch.stack(mask),
        meta={"n_pairs": len(coords), "s_max": s_max},
    )


def build_pair_targets(pair_labels: list[torch.Tensor], s_max: int, device,
                       dtype=torch.float32) -> Targets:
    """Pack per-PAIR label arrays ([S_i, 4]) into the model's pair-ordered layout.

    The sibling of `build_targets`, and the difference matters. `build_targets`
    takes one label array per TRAJECTORY and repeats it `traj_query_counts[i]`
    times -- correct only if every query of a trajectory sees the same labels,
    which is false: each query has its own camera, so the projection, the
    occlusion verdict and the distances all differ. Reusing it on real data
    would supervise every query after the first against another query's labels,
    and the loss would still fall, just to a worse place.
    """
    coords, vis, dist, mask = [], [], [], []
    for lab in pair_labels:
        lab = lab.to(device=device, dtype=dtype)
        s_i = lab.shape[0]
        if s_i > s_max:
            raise ValueError(f"pair has {s_i} frames but s_max={s_max}")
        c = torch.zeros(s_max, 2, device=device, dtype=dtype)
        v = torch.zeros(s_max, device=device, dtype=dtype)
        d = torch.zeros(s_max, device=device, dtype=dtype)
        m = torch.zeros(s_max, device=device, dtype=dtype)
        c[:s_i], v[:s_i], d[:s_i], m[:s_i] = lab[:, :2], lab[:, 2], lab[:, 3], 1.0
        coords.append(c)
        vis.append(v)
        dist.append(d)
        mask.append(m)

    return Targets(
        coords=torch.stack(coords),
        vis=torch.stack(vis),
        dist=torch.stack(dist),
        mask=torch.stack(mask),
        meta={"n_pairs": len(coords), "s_max": s_max},
    )


def _masked_mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Mean of x over w > 0, or 0 when nothing is selected.

    Returns 0 rather than NaN so a batch with no visible frames (possible when
    every query faces away from its trajectory) does not poison the step. The
    caller can detect it via the returned counts in `loss_stats`.
    """
    w = w.to(x.dtype)
    denom = w.sum()
    if denom.item() == 0:
        return x.sum() * 0.0
    return (x * w).sum() / denom


def coord_loss(pred: torch.Tensor, tgt: Targets, form: str = "l1") -> torch.Tensor:
    """pred [P, S, 2], supervised on visible frames only."""
    err = pred - tgt.coords
    if form == "l1":
        per = err.abs().mean(dim=-1)
    elif form == "mse":
        per = (err ** 2).mean(dim=-1)
    else:
        raise ValueError(f"unknown coord loss form {form!r}")
    return _masked_mean(per, tgt.visible)


def visibility_loss(pred_logits: torch.Tensor, tgt: Targets) -> torch.Tensor:
    """pred_logits [P, S, 1] RAW, supervised on all valid frames."""
    logits = pred_logits.squeeze(-1)
    per = F.binary_cross_entropy_with_logits(
        logits, tgt.vis.to(logits.dtype), reduction="none")
    return _masked_mean(per, tgt.mask)


def distance_loss(pred: torch.Tensor, tgt: Targets, form: str = "l1") -> torch.Tensor:
    """pred [P, S] in [0, 1], supervised on visible frames only."""
    err = pred - tgt.dist
    per = err.abs() if form == "l1" else err ** 2
    return _masked_mean(per, tgt.visible)


def iteration_weights(k_total: int, gamma: float, norm: str) -> torch.Tensor:
    """w_k = gamma ** (K-1-k), normalised. Later iterations get more weight."""
    w = torch.tensor([gamma ** (k_total - 1 - k) for k in range(k_total)], dtype=torch.float32)
    if norm == "K":
        w = w / k_total
    elif norm == "sum":
        w = w / w.sum()
    else:
        raise ValueError(f"unknown iter_norm {norm!r}")
    return w


def compute_loss(pred: dict, tgt: Targets, w: LossWeights) -> dict:
    """Total loss plus every component, per iteration and aggregated.

    `pred` is the model's raw return dict in TRAIN mode: each value is a LIST of
    K tensors (`model.py:694-696` only collapses to the last iteration when
    `self.training` is False).
    """
    # Upcast out of the bf16 autocast region before reducing. A masked mean in
    # bf16 loses most of its mantissa on the accumulation, and the visibility
    # BCE is sensitive to it near the decision boundary.
    coords = [t.float() for t in pred["center"]["coords"]]
    logits = [t.float() for t in pred["visibility"]["logits"]]
    dists = [t.float() for t in pred["distances"]["values"]]
    k_total = len(coords)
    if not (len(logits) == len(dists) == k_total):
        raise ValueError(f"iteration count mismatch: {k_total}/{len(logits)}/{len(dists)}")

    iw = iteration_weights(k_total, w.gamma, w.iter_norm).to(coords[0].device)

    per_iter = []
    total = coords[0].sum() * 0.0
    for k in range(k_total):
        l_pos = coord_loss(coords[k], tgt, w.pos_form)
        l_vis = visibility_loss(logits[k], tgt)
        l_dist = distance_loss(dists[k].squeeze(-1) if dists[k].dim() == 3 else dists[k],
                               tgt, w.dist_form)
        total_k = w.pos * l_pos + w.vis * l_vis + w.dist * l_dist
        per_iter.append({"l_pos": l_pos, "l_vis": l_vis, "l_dist": l_dist, "total": total_k})
        total = total + iw[k] * total_k

    with torch.no_grad():
        n_valid = float(tgt.mask.sum())
        n_visible = float(tgt.visible.sum())
    return {
        "total": total,
        "per_iter": per_iter,
        "weights": iw.detach(),
        "stats": {
            "n_frames_valid": n_valid,
            "n_frames_visible": n_visible,
            "visible_frac": (n_visible / n_valid) if n_valid else 0.0,
        },
    }
