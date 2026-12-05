"""Shared figure style: real LaTeX typesetting via matplotlib's usetex.

The rendering host has a full TeX Live toolchain (pdflatex + dvipng + gs), so
figures are typeset by LaTeX itself rather than by matplotlib's mathtext. That
gives the same fonts, ligatures and spacing as the manuscript.

Font choice
    Default is NewTX (Times-like), which matches most journal templates. To
    switch to LaTeX's own Computer Modern, set FONT = "cm" below.

Caveat worth knowing
    With usetex, glyphs are produced by LaTeX, so text in the SVG export is no
    longer a live <text> node -- it cannot be re-typed in Illustrator. The PDF
    is the submission-grade artefact; SVG is kept for layout reference.
"""
import matplotlib

FONT = "newtx"          # "newtx" (Times-like) | "cm" (Computer Modern)

PREAMBLE = {
    "newtx": r"\usepackage{newtxtext,newtxmath}",
    "cm": "",
}[FONT]


def apply(font_size=8):
    """Apply the publication rcParams. Call once, after selecting the backend."""
    matplotlib.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": PREAMBLE,
        "font.family": "serif",
        "font.size": font_size,
        "axes.labelsize": font_size,
        "axes.titlesize": font_size,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "legend.fontsize": font_size - 1,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#4D4D4D",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.color": "#4D4D4D",
        "ytick.color": "#4D4D4D",
        "axes.labelcolor": "#272727",
        "text.color": "#272727",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",     # irrelevant under usetex, kept for the record
        "pdf.fonttype": 42,
    })


# a restrained, print-safe palette: one neutral family, one signal family,
# one accent
PALETTE = {
    "ink": "#272727",
    "ink_soft": "#4D4D4D",
    "grey": "#8C8C8C",
    "grey_light": "#D6D6D6",
    "signal": "#0F4D92",        # the method under test
    "signal_soft": "#9DB8D9",
    "accent": "#B64342",        # discrepancy / goal
    "teal": "#2E7D8F",
    "gold": "#C9A227",
}


def relax_linespacing(fig, value=1.85):
    """Widen every multi-line text block's line spacing.

    LaTeX line boxes are tighter than matplotlib's default 1.2 spacing, so the
    bounding boxes of adjacent lines in a two-line title can overlap even though
    the glyphs do not touch. The rendered-collision audit reads those boxes, so
    the fix belongs here rather than in each title call.
    """
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        try:
            if "\n" in (t.get_text() or ""):
                t.set_linespacing(value)
        except Exception:
            pass
