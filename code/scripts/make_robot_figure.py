"""Rebuild the real-robot montage (Fig. 6) with the manuscript's fonts.

The twelve frame images are the ones embedded in the original figure; they are
kept under code/assets/robot_runs/ so the montage can be rebuilt without the
source videos. Frame rectangles and label positions are measured from the
original 300 dpi export (2148 x 1365 px on a 515.52 x 327.6 pt page), so the
layout matches the published figure.

The only change from the original is the type: matplotlib's default DejaVu
Sans (embedded as Type 3) is replaced by newtx typeset through LaTeX, the same
font used in fig1--fig5. This also avoids Type 3 fonts in the submission PDF.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle  # noqa: E402

ROOT = HERE.parents[1]
FRAMES = ROOT / "code" / "assets" / "robot_runs"
OUT_PDF = ROOT / "paper" / "figures" / "robot_runs.pdf"
OUT_PNG = ROOT / "paper" / "figures" / "robot_runs.png"

# page geometry of the original export
PAGE_W, PAGE_H = 515.52, 327.6          # pt
W, H = 2148.0, 1365.0                   # px at 300 dpi

COLS = ["reference", "forward", "backward", "offtrajectory"]
TITLES = [
    "(a) handheld reference",
    "(b) forward, on-trajectory",
    "(c) backward, on-trajectory",
    "(d) forward, off-trajectory",
]
ROWS = ["start", "middle", "end"]

# measured image rectangles: (left, top, width, height) in pixels
LEFT = [96, 608, 1121, 1634]
TOP = [138, 554, 971]
IMG_W, IMG_H = 504, 379


def main():
    figstyle.apply(8)
    fig = plt.figure(figsize=(PAGE_W / 72.0, PAGE_H / 72.0))

    for r, top in enumerate(TOP):
        for c, left in enumerate(LEFT):
            ax = fig.add_axes([
                left / W,
                1.0 - (top + IMG_H) / H,
                IMG_W / W,
                IMG_H / H,
            ])
            path = FRAMES / f"img-{r * 4 + c:03d}.png"
            ax.imshow(Image.open(path), aspect="auto", interpolation="lanczos")
            ax.set_axis_off()

    for c, title in enumerate(TITLES):
        x = (LEFT[c] + IMG_W / 2.0) / W
        fig.text(x, 1.0 - 127.0 / H, title, ha="center", va="bottom")

    for r, label in enumerate(ROWS):
        y = 1.0 - (TOP[r] + IMG_H / 2.0) / H
        fig.text(0.018, y, label, rotation=90, ha="center", va="center")

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    print(f"wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
