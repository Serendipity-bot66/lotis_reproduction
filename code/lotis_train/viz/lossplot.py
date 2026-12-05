"""Loss-curve plotting for a training run.

Reads the run's `metrics.jsonl` (one record per logged step, written by
`train.py`) and renders a six-panel figure. Two callers:

  * the training loop, which redraws it every `--plot-every` steps so the run can
    be watched from a file browser without touching the tmux session;
  * a standalone CLI, for plotting a finished run.

Panels, and why each is there:

  total           the headline; should fall smoothly and roughly log-linearly.
  components      L_pos / L_vis / L_dist separately. L_vis should fall fastest
                  and flatten first, L_pos slowest. A visibility curve that
                  plateaus at a stubbornly round constant means the padding mask
                  is wrong, not the model.
  per iteration   the RAW loss at each recursive iteration k=0..K-1, where k=0
                  is the first pass from the learned empty pose and k=K-1 is the
                  deployed one. On a shared log axis a 1-2% gap is invisible --
                  which is exactly why this panel is paired with the next one.
  refinement      the same data divided by the DEPLOYED iteration, L_k / L_(K-1)
                  (`model.py:694` returns `coords[-1]`, so the last iteration is
                  what actually runs at inference). This is the panel that
                  answers "is the recursion doing anything", and the SIGN is the
                  finding: curves pinned at 1.0 mean inert, but curves sitting
                  BELOW 1.0 mean the later iterations have the higher loss --
                  the recursion is making the prediction worse, and the model is
                  deploying its own worst output. Not hypothetical: measured on
                  the full run at epoch 1, k=0 was the best of the four in 60.8%
                  of steps versus 13.5% for the deployed k=3, monotone in every
                  window (research log 047b).
  learning rate   the schedule, so the warm-up and the cosine tail can be
                  checked against the paper's by eye.
  grad norm       divergence tripwire -- on a LOG scale. The first step spikes
                  to ~1.5e5 from random init; on the linear axis this panel used
                  to share with the learning rate, that single point flattened
                  every remaining step into the x-axis, so the four-order-of-
                  magnitude descent it exists to show was invisible.

TWO THINGS THIS FILE GOT WRONG BEFORE (fixed 2026-10-13):

  * `iter_total[k]` in metrics.jsonl is the UNWEIGHTED loss of iteration k, not
    its weighted contribution. `total` is the weighted sum
    `sum_k w_k * iter_total[k]`. The panel was labelled "weighted loss", which
    was simply false, and it made the reader expect the weights to be visible in
    the curves when in fact the weights are nowhere in them.
  * learning rate and gradient norm shared one panel via `twinx()`. Two y-scales
    on one plot is the single most common charting mistake: the reader cannot
    tell which series a given height refers to, and here the pairing is what hid
    the gradient norm. They are now two panels.

COLOURS. Categorical slots below, validated (lightness band, chroma floor,
adjacent-pair CVD separation, normal-vision floor, contrast) rather than chosen
by eye. The previous palette FAILED on two hard gates: `#2E7D8F` (teal) against
`#4C9F70` (green) sat at normal-vision dE 13.1, below the 15 floor -- those are
the k=2/k=3 pair in the per-iteration panel and the L_vis/L_dist pair in
components, so the colours were part of why those panels read as mush -- and
`#2E7D8F` fell below the chroma floor, i.e. it read as grey. Slot order is fixed
and assigned by entity, so k=0 is the same colour in both iteration panels.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Categorical slots, in fixed order. Validated as a set in light mode.
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
        "#e87ba4", "#008300", "#6250d6", "#e34948"]

C_TOTAL = SLOT[0]
C_ITER = SLOT[:4]                       # k=0..3, assigned by entity
C_COMP = {"l_pos": SLOT[0], "l_vis": SLOT[1], "l_dist": SLOT[2]}
C_LR = SLOT[6]
C_GNORM = SLOT[1]

INK = "#3a3a38"                          # direct labels: text ink, never a series colour
REF = "#8a8a86"                          # reference lines (y=1.0)

NICE = {"l_pos": r"$L_{\mathrm{pos}}$", "l_vis": r"$L_{\mathrm{vis}}$",
        "l_dist": r"$L_{\mathrm{dist}}$"}


def load_jsonl(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # a half-written final line is normal while the run is live
                continue
    return rows


def _positive(vals) -> np.ndarray:
    """Non-positive -> NaN, so a log axis drops the point instead of warning."""
    a = np.asarray(vals, dtype=float)
    return np.where(a > 0, a, np.nan)


def _pad_right(ax, steps):
    """Reserve x-room inside the axes for direct labels.

    Inside, not outside: an outside label would need figure margin, which on a
    three-column grid has to come out of the neighbouring panel.
    """
    lo, hi = float(np.min(steps)), float(np.max(steps))
    span = max(hi - lo, 1.0)
    ax.set_xlim(lo, hi + 0.16 * span)
    return hi


def _right_labels(ax, entries, x_hi, data_lo, data_hi, log=True, sep_frac=0.06):
    """Direct labels at a curve's right end, nudged apart so they cannot collide.

    `entries` is [(value, text)]; `data_lo`/`data_hi` are the FULL range of every
    curve in the panel. Converging curves put their end labels on top of each
    other, and a label sitting on the wrong curve is worse than no label at all,
    so the values are spread in the axis's own visual space (log where the axis
    is log) and each gets a short leader stub back to where its curve actually
    ended -- the stub is what keeps a nudged label honest.

    The y-limits have to be pinned by hand, because annotations added after
    plotting do not take part in autoscaling -- and pinned against the full data
    range, not just the endpoints, or the panel crops to its own right edge.
    """
    ent = [(float(v), t) for v, t in entries if np.isfinite(v) and v > 0]
    if not ent or not np.isfinite(data_lo) or not np.isfinite(data_hi):
        return
    tf = (lambda v: float(np.log10(v))) if log else (lambda v: float(v))
    inv = (lambda v: float(10.0 ** v)) if log else (lambda v: float(v))

    vs = [tf(v) for v, _ in ent]
    rng = max(vs) - min(vs)
    if log:
        # decades, with a floor: three curves that end at almost the same value
        # have rng ~ 0, and a proportional spread would leave them on top of
        # each other -- which is the exact case this function exists for.
        need = max(sep_frac * rng * 1.4, 0.09)
    else:
        need = sep_frac * max(rng, 1e-12)

    ent.sort(key=lambda e: tf(e[0]))
    placed: list[float] = []
    for v, _ in ent:
        w = tf(v)
        if placed and w - placed[-1] < need:
            w = placed[-1] + need
        placed.append(w)

    span_lo = min(tf(data_lo), min(vs), min(placed))
    span_hi = max(tf(data_hi), max(vs), max(placed))
    pad = max(span_hi - span_lo, 1e-9) * 0.06
    ax.set_ylim(inv(span_lo - pad), inv(span_hi + pad))

    for (v, t), w in zip(ent, placed):
        if abs(w - tf(v)) > 1e-9:
            # drawn at the reserved x, i.e. just past the last data point, so it
            # never crosses the curve it is labelling
            ax.plot([x_hi, x_hi], [v, inv(w)], color=REF, lw=0.7,
                    solid_capstyle="butt", clip_on=False, zorder=1)
        ax.annotate(t, xy=(x_hi, inv(w)), xytext=(4, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=8, color=INK)


def plot(rows: list[dict], out_path: str, title: str = "") -> None:
    if not rows:
        return
    steps = np.array([r["step"] for r in rows], dtype=float)
    total = np.array([r["total"] for r in rows], dtype=float)
    n_iter = len(rows[0].get("iter_total", []))
    iters = [np.array([r["iter_total"][k] for r in rows], dtype=float)
             for k in range(n_iter)]

    fig, axes = plt.subplots(2, 3, figsize=(15.4, 7.4))
    (ax_tot, ax_comp, ax_iter), (ax_ref, ax_lr, ax_gn) = axes

    # ---- total -----------------------------------------------------------
    ax_tot.plot(steps, _positive(total), color=C_TOTAL, lw=2.0)
    ax_tot.set_yscale("log")
    ax_tot.set_ylabel("total loss")
    ax_tot.set_title("total", loc="left", fontsize=10)

    # ---- components ------------------------------------------------------
    comp_keys = [k for k in ("l_pos", "l_vis", "l_dist")
                 if k in rows[0].get("comp", {})]
    hi = _pad_right(ax_comp, steps)
    ends, seen = [], []
    for key in comp_keys:
        vals = _positive([r["comp"][key] for r in rows])
        ax_comp.plot(steps, vals, color=C_COMP[key], lw=1.8, label=NICE[key])
        ends.append((vals[-1], NICE[key]))
        seen.append(vals[np.isfinite(vals)])
    ax_comp.set_yscale("log")
    # The three terms converge by the end (that is what training does), so their
    # end labels land on top of each other and, worse, stop pointing at the right
    # curve. _right_labels spreads them and pins the y-limits to fit.
    allv = np.concatenate(seen) if seen else np.array([])
    _right_labels(ax_comp, ends, hi, allv.min(), allv.max(), log=True)
    ax_comp.set_ylabel("raw loss (unweighted)")
    ax_comp.set_title("components", loc="left", fontsize=10)
    ax_comp.legend(fontsize=8)

    # ---- raw per-iteration loss -----------------------------------------
    # No direct labels here: the curves are near-identical by construction when
    # the recursion is working, so end-labels would collide. The panel below
    # carries the discrimination; this one carries the magnitude. Lines are thin
    # for the same reason -- four curves inside ~15% of each other on a log axis
    # stack, and whichever is drawn last would otherwise hide the rest.
    for k in range(n_iter):
        ax_iter.plot(steps, _positive(iters[k]), color=C_ITER[k % len(C_ITER)],
                     lw=1.1, label=f"k={k}")
    ax_iter.set_yscale("log")
    ax_iter.set_ylabel("raw loss (unweighted)")
    ax_iter.set_title("per recursive iteration", loc="left", fontsize=10)
    ax_iter.legend(fontsize=8, ncol=2)

    # ---- refinement ratio ------------------------------------------------
    # The panel that answers the per-iteration panel's question. A flat line at
    # 1.0 is the inert-recursion signature the docstring warns about.
    _pad_right(ax_ref, steps)
    if n_iter >= 2:
        last = iters[-1]
        plotted = []
        for k in range(n_iter - 1):
            ratio = np.where(last > 0, iters[k] / np.where(last > 0, last, 1.0), np.nan)
            ax_ref.plot(steps, ratio, color=C_ITER[k % len(C_ITER)], lw=1.8,
                        label=f"k={k}")
            plotted.append(ratio[np.isfinite(ratio)])
        ax_ref.axhline(1.0, color=REF, lw=1.0, ls="--")
        # No direct labels: these curves converge on 1.0 BY CONSTRUCTION, so end
        # labels are guaranteed to stack. The legend carries identity; the colour
        # mapping is the same one the per-iteration panel above uses.
        #
        # Headroom at the top is deliberate: without it the legend lands on the
        # k=0 spikes, which run above 1.1 through the first epoch. 1.0 is the
        # line that matters here, not the top of the range, so pushing it down
        # costs nothing.
        allr = np.concatenate(plotted) if plotted else np.array([1.0])
        r_lo, r_hi = float(allr.min()), float(allr.max())
        rng = max(r_hi - r_lo, 0.10)
        ax_ref.set_ylim(r_lo - 0.12 * rng, r_hi + 0.55 * rng)
        ax_ref.legend(fontsize=8, loc="upper left")
    ax_ref.set_ylabel(r"$L_k \,/\, L_{K-1}$    (1.0 = no refinement)", fontsize=9)
    ax_ref.set_title("recursive refinement   ·   below 1.0 = later iteration is worse",
                     loc="left", fontsize=10)

    # ---- learning rate (its own panel now, not a twin axis) --------------
    ax_lr.plot(steps, [r.get("lr", np.nan) for r in rows], color=C_LR, lw=1.8)
    ax_lr.set_ylabel("learning rate")
    ax_lr.set_title("learning rate", loc="left", fontsize=10)

    # ---- grad norm, log --------------------------------------------------
    ax_gn.plot(steps, _positive([r.get("grad_norm", np.nan) for r in rows]),
               color=C_GNORM, lw=1.4)
    ax_gn.set_yscale("log")
    ax_gn.set_ylabel("grad norm")
    ax_gn.set_title("gradient norm (log)", loc="left", fontsize=10)

    for ax in (ax_tot, ax_comp, ax_iter, ax_ref, ax_lr, ax_gn):
        ax.set_xlabel("step")
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96) if title else None)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir containing metrics.jsonl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = load_jsonl(os.path.join(a.run, "metrics.jsonl"))
    out = a.out or os.path.join(a.run, "loss.png")
    plot(rows, out, title=os.path.basename(a.run.rstrip("/")))
    print(f"{len(rows)} steps -> {out}")


if __name__ == "__main__":
    main()
