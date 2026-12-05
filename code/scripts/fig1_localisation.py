"""Fig. 1 — LoTIS recovers reference-trajectory pose locations in image space.

Results-level question
    Given a reference RGB trajectory and a query view, does LoTIS recover where
    each trajectory pose appears in the image, with a usable visibility signal?

Figure-level claim
    LoTIS localises the reference trajectory in the query image: predicted poses
    land on the scene region the trajectory actually occupies, and the visibility
    / distance channels carry structure rather than being constant.

What could overturn it
    Predictions scattered off the trajectory's scene region, or a visibility
    channel that is flat (uninformative) along the sequence.

Panel roles (distinct inferential jobs, checked with the necessity test)
    a  setup                 the reference trajectory the robot was handed
    b  primary evidence      predicted image-space poses overlaid on the query view (hero)
    c  orthogonal validation visibility + relative distance along the sequence

A separate un-annotated query-view panel was removed: panel b shows the same
image WITH the prediction, so it added no independent inference.

Usage: python fig1_localisation.py
Reads the episode cache produced by fig2_navigation.py collect.
"""
import os
import pickle
import sys

import numpy as np

CACHE = "/home/weicong/lotis_work/nature_fig_data.pkl"
OUTDIR = "/home/weicong/lotis_work/figures"

PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "red_strong": "#B64342", "neutral_light": "#CFCECE",
    "neutral_mid": "#767676", "neutral_dark": "#4D4D4D",
    "gold": "#FFD700", "teal": "#42949E",
}


def add_panel_label(ax, label, x=0, y=1, x_offset_pt=-4, y_offset_pt=3,
                    fontsize=8, color="black", fontweight="bold", va="bottom"):
    from matplotlib.transforms import ScaledTranslation
    tr = ScaledTranslation(x_offset_pt / 72, y_offset_pt / 72, ax.figure.dpi_scale_trans)
    ax.text(x, y, label, transform=ax.transAxes + tr, fontsize=fontsize,
            fontweight=fontweight, color=color, ha="left", va=va)


def letterbox(img, aspect, pad=255):
    h, w = img.shape[:2]
    if w / h > aspect:
        nw, nh = w, int(round(w / aspect))
    else:
        nh, nw = h, int(round(h * aspect))
    out = np.full((nh, nw, 3), pad, np.uint8)
    y0, x0 = (nh - h) // 2, (nw - w) // 2
    out[y0:y0 + h, x0:x0 + w] = img
    return out, x0, y0


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import figstyle
    figstyle.apply(font_size=8)

    with open(CACHE, "rb") as f:
        e = pickle.load(f)["episodes"][0]

    fig = plt.figure(figsize=(7.2, 4.0))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 2.15], hspace=0.46, wspace=0.55)

    # ---------------- a : reference trajectory (setup) ----------------
    axa = fig.add_subplot(gs[0, :])
    axa.set_aspect("auto"); axa.set_xticks([]); axa.set_yticks([])
    for s in axa.spines.values():
        s.set_visible(False)
    fig.canvas.draw()

    def cell_aspect(ax):
        bb = ax.get_position()
        return (bb.width * fig.get_figwidth()) / (bb.height * fig.get_figheight())

    frames = e["traj_frames"]
    idx = np.linspace(0, len(frames) - 1, 6).astype(int)
    tiles = [frames[i] for i in idx]
    th = min(t.shape[0] for t in tiles)
    gap = 6
    tiles = [t[:th] for t in tiles]
    # stitch first, letterbox once -- per-tile padding would push the frame
    # numbers into a white band instead of onto the images
    raw = np.full((th, gap * (len(tiles) - 1) + sum(t.shape[1] for t in tiles), 3),
                  255, np.uint8)
    x = 0
    for t in tiles:
        raw[:, x:x + t.shape[1]] = t
        x += t.shape[1] + gap
    strip, sx, sy = letterbox(raw, cell_aspect(axa))
    axa.imshow(strip, aspect="auto")
    seg = raw.shape[1] / len(idx)
    for k, i in enumerate(idx):
        tag = f"{i}" + ("  goal" if i == e["goal_idx"] else "")
        axa.text(sx + k * seg + seg / 2, sy + th - 9, tag, fontsize=6, color="white",
                 ha="center", va="bottom", zorder=5,
                 bbox=dict(boxstyle="round,pad=0.16",
                           fc=PALETTE["red_strong"] if i == e["goal_idx"]
                           else PALETTE["neutral_dark"], ec="none", alpha=0.8))
    axa.set_title("Reference trajectory handed to the robot (RGB sequence)",
                  fontsize=7)
    add_panel_label(axa, "a", x=0, y=1, x_offset_pt=0, y_offset_pt=20)

    # ---------------- b : prediction overlay (hero) ----------------
    axb = fig.add_subplot(gs[1, :4])
    axb.set_aspect("auto"); axb.set_xticks([]); axb.set_yticks([])
    for s in axb.spines.values():
        s.set_visible(False)
    qv_in = e["query_view"]
    qv, x0, y0 = letterbox(qv_in, cell_aspect(axb))
    axb.imshow(qv, aspect="auto")
    ho, wo = qv_in.shape[:2]
    vi = np.where(e["pred_vis"] > 0.5)[0]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "lotis", [PALETTE["blue_secondary"], PALETTE["teal"], PALETTE["gold"]])
    if vi.size:
        c = e["pred_coords"][vi]
        px = (c[:, 1] + 1) / 2 * wo + x0
        py = (c[:, 0] + 1) / 2 * ho + y0
        d = e["pred_dist"][vi]
        dn = (d - d.min()) / (d.max() - d.min()) if d.max() > d.min() else np.zeros_like(d)
        axb.scatter(px, py, c=[cmap(v / max(1, e["n_traj"] - 1)) for v in vi],
                    s=110 * (1 - 0.6 * dn), edgecolors="white", linewidths=0.9, zorder=3)
        cons = vi[1:] == vi[:-1] + 1
        for a_, b_ in zip(np.where(cons)[0], np.where(cons)[0] + 1):
            axb.plot([px[a_], px[b_]], [py[a_], py[b_]], c="white", lw=1.2, alpha=0.9, zorder=2)
        if e["goal_idx"] in vi:
            g = int(np.where(vi == e["goal_idx"])[0][0])
            axb.scatter([px[g]], [py[g]], marker="*", s=420, c=PALETTE["red_strong"],
                        edgecolors="white", linewidths=1.1, zorder=4)
            axb.annotate("goal", (px[g], py[g]), xytext=(7, -10), textcoords="offset points",
                         color="white", fontsize=6.5, weight="bold", zorder=5,
                         bbox=dict(boxstyle="round,pad=0.16", fc=PALETTE["red_strong"],
                                   ec="none", alpha=0.92))
    axb.set_title("LoTIS prediction overlaid on the query view\n"
                  r"colour = trajectory order; size $\propto$ 1/distance; visibility $>$ 0.5",
                  fontsize=7)
    add_panel_label(axb, "b", x=0, y=1, x_offset_pt=0, y_offset_pt=20)

    # ---------------- c : visibility / distance profile ----------------
    axc = fig.add_subplot(gs[1, 4:])
    n = e["n_traj"]
    axc.plot(range(n), e["pred_vis"], "-o", ms=2.0, lw=1.2, color=PALETTE["blue_main"])
    axc.axhline(0.5, ls="--", lw=0.9, color=PALETTE["neutral_mid"])
    axc.axvline(e["goal_idx"], ls=":", lw=1.2, color=PALETTE["red_strong"])
    axc.set_ylim(-0.05, 1.08)
    axc.set_xlabel("Trajectory frame", fontsize=7)
    axc.set_ylabel("Visibility", fontsize=7, color=PALETTE["blue_main"])
    axc.tick_params(labelsize=6)
    ax2 = axc.twinx()
    ax2.plot(range(n), e["pred_dist"], "-", lw=1.1, color=PALETTE["teal"])
    dmin, dmax = float(e["pred_dist"].min()), float(e["pred_dist"].max())
    ax2.set_yticks([round(dmin + f * (dmax - dmin), 2) for f in (0.0, 0.5, 1.0)])
    ax2.tick_params(labelsize=6, colors=PALETTE["teal"])
    ax2.set_ylabel("Normalized distance", fontsize=7, color=PALETTE["teal"], labelpad=3)
    ax2.spines["top"].set_visible(False)
    axc.set_title("Visibility and distance along the sequence\n"
                  "dashed = 0.5 threshold; dotted = goal frame", fontsize=7)
    add_panel_label(axc, "c", x=0, y=1, x_offset_pt=0, y_offset_pt=20)

    fig.suptitle("LoTIS recovers the reference trajectory's location in image space",
                 fontsize=8.5, weight="bold", y=0.985)

    os.makedirs(OUTDIR, exist_ok=True)
    figstyle.relax_linespacing(fig)
    sys.path.insert(0, "/home/weicong/lotis_work/natureqa")
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(
        fig, json_out=f"{OUTDIR}/fig1_localisation.alignment.json",
        overlay_svg=f"{OUTDIR}/fig1_localisation.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)

    for fmt in ("svg", "pdf", "png"):
        fig.savefig(f"{OUTDIR}/fig1_localisation.{fmt}", dpi=600, facecolor="white")
    plt.close(fig)
    print(f"saved -> {OUTDIR}/fig1_localisation.[svg|pdf|png]")


if __name__ == "__main__":
    main()
