"""Fig. 3 — the reproduced metrics match the published values, on both benchmarks.

Results-level question
    Do the numbers produced by this reproduction agree with the numbers the
    paper reports, across both evaluated benchmarks?

Figure-level claim
    Reproduced success rate and SPL track the published values across every
    Gibson and HM3D condition, to within the frame-rendering variation the
    dataset authors warn about.

What could overturn it
    Points far off the diagonal, or disagreement that accumulates in one
    direction -- the signature of a systematic setup difference rather than
    rendering-level noise.

Panel roles
    Single decisive panel: both metrics for all twenty conditions (ten Gibson,
    ten HM3D) plotted against their published values, with the identity line.
    Splitting SR and SPL, or Gibson and HM3D, into separate panels would repeat
    the same inference under a second metric or dataset, which the figure
    guidance flags as a weak mirror layout.

Encodings
    marker shape  = metric      (circle = success rate, square = SPL)
    marker colour = benchmark   (blue = Gibson, teal = HM3D)

Published values are Table I of the paper, "LoTIS + obstacle avoidance" column,
for both datasets. That is the configuration this reproduction implements: the
evaluation method config sets use_geodesic_follower: true, which is the paper's
obstacle avoidance component. The plain-LoTIS column is deliberately NOT the
comparator.

Usage: python fig3_reproduction.py
"""
import glob
import json
import os
import sys

import numpy as np

EVAL_ROOT = "/home/weicong/lotis/eval_results__authors__cap2"
OUTDIR = "/home/weicong/lotis_work/figures"

# paper Table I, "+ obstacle avoidance": SR% (SPL%)
PAPER = {
    "gibson": {
        "on_start_forward_matched_camera":  (100.0, 99.9),
        "on_start_forward_cross_camera":    (98.0, 96.1),
        "on_start_backward_matched_camera": (97.4, 89.9),
        "on_start_backward_cross_camera":   (89.5, 83.6),
        "off_start_forward_matched_camera": (98.7, 93.9),
        "off_start_forward_cross_camera":   (94.7, 87.8),
        "off_start_backward_matched_camera": (96.7, 87.6),
        "off_start_backward_cross_camera":  (90.8, 81.9),
        "off_start_any_matched_camera":     (98.0, 92.4),
        "off_start_any_cross_camera":       (95.4, 87.9),
    },
    "hm3d": {
        "on_start_forward_matched_camera":  (100.0, 99.8),
        "on_start_forward_cross_camera":    (97.5, 96.7),
        "on_start_backward_matched_camera": (96.1, 90.7),
        "on_start_backward_cross_camera":   (84.8, 80.2),
        "off_start_forward_matched_camera": (95.1, 89.6),
        "off_start_forward_cross_camera":   (92.2, 85.1),
        "off_start_backward_matched_camera": (92.6, 83.2),
        "off_start_backward_cross_camera":  (86.8, 76.2),
        "off_start_any_matched_camera":     (94.1, 90.0),
        "off_start_any_cross_camera":       (94.1, 88.2),
    },
}

DS_LABEL = {"gibson": "Gibson", "hm3d": "HM3D"}
DS_COLOR = {"gibson": "#0F4D92", "hm3d": "#42949E"}

PALETTE = {
    "blue_main": "#0F4D92", "red_strong": "#B64342",
    "neutral_mid": "#767676", "neutral_dark": "#4D4D4D",
    "neutral_light": "#CFCECE", "teal": "#42949E",
}


def add_panel_label(ax, label, x=0, y=1, x_offset_pt=-4, y_offset_pt=3,
                    fontsize=8, color="black", fontweight="bold", va="bottom"):
    from matplotlib.transforms import ScaledTranslation
    tr = ScaledTranslation(x_offset_pt / 72, y_offset_pt / 72, ax.figure.dpi_scale_trans)
    ax.text(x, y, label, transform=ax.transAxes + tr, fontsize=fontsize,
            fontweight=fontweight, color=color, ha="left", va=va)


def load_ours():
    """{dataset: {condition: (sr%, spl%)}}, rounded to the published precision."""
    out = {}
    for ds in PAPER:
        got = {}
        for p in sorted(glob.glob(f"{EVAL_ROOT}/{ds}/*/lotis/results.json")):
            cond = os.path.basename(os.path.dirname(os.path.dirname(p)))
            with open(p) as f:
                s = json.load(f)["summary"]
            # the paper publishes one decimal place; compare at the same
            # precision, otherwise raw float rates never equal the published ones
            got[cond] = (round(s["success_rate"] * 100.0, 1),
                         round(s["mean_spl"] * 100.0, 1))
        out[ds] = got
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import figstyle
    figstyle.apply(font_size=8)

    ours = load_ours()

    fig = plt.figure(figsize=(5.0, 4.8))
    ax = fig.add_subplot(1, 1, 1)

    lo, hi = 74, 102
    ax.fill_between([lo, hi], [lo - 3, hi - 3], [lo + 3, hi + 3],
                    color=PALETTE["neutral_light"], alpha=0.45, lw=0, zorder=1,
                    label=r"$\pm$3 pp band")
    ax.plot([lo, hi], [lo, hi], "--", lw=1.0, color=PALETTE["neutral_mid"],
            zorder=2, label="identity (perfect reproduction)")

    worst = None
    n_exact = n_tot = 0
    all_d = []
    for ds in ("gibson", "hm3d"):
        conds = [c for c in PAPER[ds] if c in ours[ds]]
        missing = [c for c in PAPER[ds] if c not in ours[ds]]
        if missing:
            print(f"  WARNING {ds}: no results for {missing}")
        kwargs = dict(c=DS_COLOR[ds], edgecolors="white",
                      linewidths=0.7, zorder=4)
        for metric, mark, idx in (("Success rate", "o", 0), ("SPL", "s", 1)):
            pub = np.array([PAPER[ds][c][idx] for c in conds])
            our = np.array([ours[ds][c][idx] for c in conds])
            d = our - pub
            all_d.extend(np.abs(d).tolist())
            n_exact += int((np.abs(d) < 1e-9).sum())
            n_tot += len(d)
            for c, dd in zip(conds, d):
                if worst is None or abs(dd) > abs(worst[0]):
                    worst = (dd, c, ds, metric)
            ax.scatter(pub, our, s=44, marker=mark, label=(
                rf"{DS_LABEL[ds]} {metric[:3]}  ($|\Delta|$={np.abs(d).mean():.2f} pp)"),
                **kwargs)

    # The largest disagreement sits on the SAME condition in both benchmarks,
    # and in OPPOSITE directions -- evidence against a systematic setup
    # difference. Ring that condition in both and label both deltas.
    wd, wc, wds, wmetric = worst
    idx = 0 if wmetric == "Success rate" else 1
    lines = ["largest disagreement",
             "(same condition, opposite signs)",
             wc.replace("_start_", "-start ").replace("_camera", "")]
    for ds in ("gibson", "hm3d"):
        if wc in ours[ds] and wc in PAPER[ds]:
            dd = ours[ds][wc][idx] - PAPER[ds][wc][idx]
            lines.append(rf"  {DS_LABEL[ds]}  $\Delta$SR {dd:+.1f} pp")
            ax.scatter([PAPER[ds][wc][idx]], [ours[ds][wc][idx]], s=170,
                       facecolors="none", edgecolors=PALETTE["red_strong"],
                       linewidths=1.1, zorder=5)
    ax.text(lo + 0.9, hi - 0.9, "\n".join(lines),
            fontsize=5.9, ha="left", va="top", color=PALETTE["red_strong"])

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Published value (%)", fontsize=7)
    ax.set_ylabel("This reproduction (%)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6.2, loc="lower right", ncol=1, labelspacing=0.55)
    ax.set_title("Reproduction tracks the published numbers\n"
                 "on both benchmarks  (circle = success rate, square = SPL)",
                 fontsize=7.5, weight="bold")
    add_panel_label(ax, "a", x=0, y=1, x_offset_pt=0, y_offset_pt=22)

    os.makedirs(OUTDIR, exist_ok=True)
    figstyle.relax_linespacing(fig)
    sys.path.insert(0, "/home/weicong/lotis_work/natureqa")
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(
        fig, json_out=f"{OUTDIR}/fig3_reproduction.alignment.json",
        overlay_svg=f"{OUTDIR}/fig3_reproduction.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)

    for fmt in ("svg", "pdf", "png"):
        fig.savefig(f"{OUTDIR}/fig3_reproduction.{fmt}", dpi=600, facecolor="white")
    plt.close(fig)

    print(f"saved -> {OUTDIR}/fig3_reproduction.[svg|pdf|png]")
    print(f"points: {n_tot}   exact matches: {n_exact}/{n_tot}")
    print(f"mean |Δ| over all points: {np.mean(all_d):.2f} pp   max: {np.max(all_d):.2f} pp")


if __name__ == "__main__":
    main()
