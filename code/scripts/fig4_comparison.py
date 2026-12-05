"""Fig. 4 — reproduction vs published, condition by condition (dumbbell).

Results-level question
    How does each individual condition compare, published against reproduced?

Figure-level claim
    For every condition on both benchmarks the reproduced success rate sits on
    top of the published one, and the residual gaps are small and bidirectional.

Role, and why it is not a duplicate of Fig. 3
    Fig. 3 answers "do the two sets of numbers agree?" as a fidelity check --
    both metrics of both benchmarks on one identity plot. This figure answers
    the results-presentation question a reader of the table asks: which
    conditions, and how big is the gap in each.

    A dumbbell rather than grouped bars: two bars per row need two lengths to be
    compared by eye, whereas the connector makes the gap itself the mark. It
    also halves the ink and keeps twenty condition labels readable.

Published values are Table I of the paper, "LoTIS + obstacle avoidance".
Success rate only; SPL is carried by the accompanying table.

Usage: python fig4_comparison.py
"""
import glob
import json
import os
import sys

EVAL_ROOT = "/home/weicong/lotis/eval_results__authors__cap2"
OUTDIR = "/home/weicong/lotis_work/figures"

PAPER = {
    "gibson": {
        "on_start_forward_matched_camera":   100.0,
        "on_start_forward_cross_camera":     98.0,
        "on_start_backward_matched_camera":  97.4,
        "on_start_backward_cross_camera":    89.5,
        "off_start_forward_matched_camera":  98.7,
        "off_start_forward_cross_camera":    94.7,
        "off_start_backward_matched_camera": 96.7,
        "off_start_backward_cross_camera":   90.8,
        "off_start_any_matched_camera":      98.0,
        "off_start_any_cross_camera":        95.4,
    },
    "hm3d": {
        "on_start_forward_matched_camera":   100.0,
        "on_start_forward_cross_camera":     97.5,
        "on_start_backward_matched_camera":  96.1,
        "on_start_backward_cross_camera":    84.8,
        "off_start_forward_matched_camera":  95.1,
        "off_start_forward_cross_camera":    92.2,
        "off_start_backward_matched_camera": 92.6,
        "off_start_backward_cross_camera":   86.8,
        "off_start_any_matched_camera":      94.1,
        "off_start_any_cross_camera":        94.1,
    },
}

ROWS = [
    ("on_start_forward_matched_camera",   "Fwd, on-traj, matched"),
    ("on_start_forward_cross_camera",     "Fwd, on-traj, cross"),
    ("on_start_backward_matched_camera",  "Bwd, on-traj, matched"),
    ("on_start_backward_cross_camera",    "Bwd, on-traj, cross"),
    ("off_start_forward_matched_camera",  "Fwd, off-traj, matched"),
    ("off_start_forward_cross_camera",    "Fwd, off-traj, cross"),
    ("off_start_backward_matched_camera", "Bwd, off-traj, matched"),
    ("off_start_backward_cross_camera",   "Bwd, off-traj, cross"),
    ("off_start_any_matched_camera",      "Any, off-traj, matched"),
    ("off_start_any_cross_camera",        "Any, off-traj, cross"),
]

C_INK = "#272727"
C_GREY = "#8C8C8C"
C_PUB = "#BFBFBF"          # published marker (light)
C_UP = "#0F4D92"           # ours higher than published
C_DOWN = "#B64342"         # ours lower than published
C_EQ = "#2E7D8F"           # exact match


def add_panel_label(ax, label, x=0, y=1, x_offset_pt=-4, y_offset_pt=3,
                    fontsize=8, color="black", fontweight="bold", va="bottom"):
    from matplotlib.transforms import ScaledTranslation
    tr = ScaledTranslation(x_offset_pt / 72, y_offset_pt / 72, ax.figure.dpi_scale_trans)
    ax.text(x, y, label, transform=ax.transAxes + tr, fontsize=fontsize,
            fontweight=fontweight, color=color, ha="left", va=va)


def load_ours(ds):
    got = {}
    for p in sorted(glob.glob(f"{EVAL_ROOT}/{ds}/*/lotis/results.json")):
        cond = os.path.basename(os.path.dirname(os.path.dirname(p)))
        s = json.load(open(p))["summary"]
        got[cond] = round(s["success_rate"] * 100.0, 1)
    return got


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import figstyle
    figstyle.apply(font_size=8)

    ours = {ds: load_ours(ds) for ds in PAPER}

    labels, pub, our, dsflag = [], [], [], []
    for ds in ("gibson", "hm3d"):
        for cond, lbl in ROWS:
            if cond in ours[ds]:
                labels.append(lbl)
                pub.append(PAPER[ds][cond])
                our.append(ours[ds][cond])
                dsflag.append(ds)
    n = len(labels)
    # leave a one-row gap between the two benchmark blocks so the group headers
    # sit in clear space instead of on top of a data row
    y = np.concatenate([np.arange(10)[::-1] + 11, np.arange(10)[::-1]])

    fig = plt.figure(figsize=(7.2, 4.9))
    ax = fig.add_subplot(1, 1, 1)
    fig.subplots_adjust(left=0.245, right=0.865, top=0.905, bottom=0.155)

    for yi, p, o in zip(y, pub, our):
        d = o - p
        col = C_EQ if abs(d) < 1e-9 else (C_UP if d > 0 else C_DOWN)
        # connector = the gap itself
        ax.plot([p, o], [yi, yi], "-", lw=1.6, color=col, alpha=0.55,
                solid_capstyle="round", zorder=2)
        # published: hollow marker
        ax.plot([p], [yi], "o", ms=4.6, mfc="white", mec=C_PUB, mew=0.9, zorder=3)
        # ours: filled marker
        ax.plot([o], [yi], "o", ms=4.6, mfc=col, mec="white", mew=0.7, zorder=4)
        txt = r"$\Delta$ 0.0" if abs(d) < 1e-9 else rf"$\Delta$ {d:+.1f}"
        ax.text(102.0, yi, txt, fontsize=6.4, va="center", ha="left",
                color=col if abs(d) > 1e-9 else C_INK)

    n_gibson = sum(1 for d in dsflag if d == "gibson")
    ax.axhline(y[n_gibson] + 1.0, color=C_GREY, lw=0.7, ls=(0, (5, 3)), zorder=1)
    # headers live right of the last gridline (xticks stop at 100), so no
    # stroked gridline can cross them
    ax.text(101.6, y[0] + 1.35, "Gibson", fontsize=8, color=C_INK, va="center")
    ax.text(101.6, y[n_gibson] + 1.35, "HM3D", fontsize=8, color=C_INK, va="center")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(74, 110)
    ax.set_ylim(-0.7, n + 1.6)
    ax.set_xticks([75, 80, 85, 90, 95, 100])
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Success rate (\\%)", fontsize=8)
    ax.grid(axis="x", alpha=0.28, lw=0.45, color=C_GREY)
    ax.set_axisbelow(True)

    # legend built from proxy artists so the encodings are self-describing
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", ls="none", ms=4.6, mfc="white", mec=C_PUB,
               mew=0.9, label="published"),
        Line2D([], [], marker="o", ls="none", ms=4.6, mfc=C_INK, mec="white",
               mew=0.7, label="this reproduction"),
        Line2D([], [], color=C_UP, lw=1.6, alpha=0.55, label="reproduced higher"),
        Line2D([], [], color=C_DOWN, lw=1.6, alpha=0.55, label="reproduced lower"),
        Line2D([], [], color=C_EQ, lw=1.6, alpha=0.55, label="exact match"),
    ]
    fig.legend(handles=handles, fontsize=7, loc="lower center",
           bbox_to_anchor=(0.5, 0.012), ncol=5, handletextpad=0.5,
           columnspacing=1.6)
    ax.set_title("Reproduced vs published success rate, all twenty conditions",
                 fontsize=8.5, weight="bold", pad=12)
    add_panel_label(ax, "a", x=0, y=1, x_offset_pt=0, y_offset_pt=14)

    os.makedirs(OUTDIR, exist_ok=True)
    figstyle.relax_linespacing(fig)
    sys.path.insert(0, "/home/weicong/lotis_work/natureqa")
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(
        fig, json_out=f"{OUTDIR}/fig4_comparison.alignment.json",
        overlay_svg=f"{OUTDIR}/fig4_comparison.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)

    for fmt in ("svg", "pdf", "png"):
        fig.savefig(f"{OUTDIR}/fig4_comparison.{fmt}", dpi=600)
    plt.close(fig)

    d = np.array(our) - np.array(pub)
    print(f"saved -> {OUTDIR}/fig4_comparison.[svg|pdf|png]")
    print(f"rows: {n}  exact: {int((np.abs(d) < 1e-9).sum())}  "
          f"mean |d|: {np.abs(d).mean():.2f} pp  max: {np.abs(d).max():.2f} pp")


if __name__ == "__main__":
    main()
