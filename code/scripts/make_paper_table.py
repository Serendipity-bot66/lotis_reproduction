"""Emit a Table-I-style LaTeX table: published vs reproduced, grouped columns.

Column groups mirror the paper's Table I exactly:
    To End (Forward)     -> On-Trajectory, Off-Trajectory -> Matched, Cross
    To Start (Backward)  -> On-Trajectory, Off-Trajectory -> Matched, Cross
    Any Point            -> Off-Trajectory                -> Matched, Cross

Rows are grouped by dataset, each with three rows:
    Published (paper Table I, LoTIS + obstacle avoidance)
    Reproduced
    Delta (shaded by sign)

Writes both the standalone-compilable document (for preview) and the bare
table fragment (for pasting into a manuscript).

Usage: python make_paper_table.py
"""
import glob
import json
import os

OUTDIR = "/home/weicong/lotis_work/figures"
EVAL_ROOT = "/home/weicong/lotis/eval_results__authors__cap2"

# paper Table I, "LoTIS + obstacle avoidance": SR% (SPL%)
PUB = {
    "gibson": {
        "on_start_forward_matched_camera":   (100.0, 99.9),
        "on_start_forward_cross_camera":     (98.0, 96.1),
        "on_start_backward_matched_camera":  (97.4, 89.9),
        "on_start_backward_cross_camera":    (89.5, 83.6),
        "off_start_forward_matched_camera":  (98.7, 93.9),
        "off_start_forward_cross_camera":    (94.7, 87.8),
        "off_start_backward_matched_camera": (96.7, 87.6),
        "off_start_backward_cross_camera":   (90.8, 81.9),
        "off_start_any_matched_camera":      (98.0, 92.4),
        "off_start_any_cross_camera":        (95.4, 87.9),
    },
    "hm3d": {
        "on_start_forward_matched_camera":   (100.0, 99.8),
        "on_start_forward_cross_camera":     (97.5, 96.7),
        "on_start_backward_matched_camera":  (96.1, 90.7),
        "on_start_backward_cross_camera":    (84.8, 80.2),
        "off_start_forward_matched_camera":  (95.1, 89.6),
        "off_start_forward_cross_camera":    (92.2, 85.1),
        "off_start_backward_matched_camera": (92.6, 83.2),
        "off_start_backward_cross_camera":   (86.8, 76.2),
        "off_start_any_matched_camera":      (94.1, 90.0),
        "off_start_any_cross_camera":        (94.1, 88.2),
    },
}

# left-to-right order of the ten data columns, matching the paper
COLS = [
    "on_start_forward_matched_camera",
    "on_start_forward_cross_camera",
    "off_start_forward_matched_camera",
    "off_start_forward_cross_camera",
    "on_start_backward_matched_camera",
    "on_start_backward_cross_camera",
    "off_start_backward_matched_camera",
    "off_start_backward_cross_camera",
    "off_start_any_matched_camera",
    "off_start_any_cross_camera",
]


def load_ours(ds):
    got = {}
    for p in sorted(glob.glob(f"{EVAL_ROOT}/{ds}/*/lotis/results.json")):
        cond = os.path.basename(os.path.dirname(os.path.dirname(p)))
        with open(p) as f:
            s = json.load(f)["summary"]
        got[cond] = (round(s["success_rate"] * 100, 1),
                     round(s["mean_spl"] * 100, 1))
    return got


def cell(sr, spl):
    return f"{sr:.1f} ({spl:.1f})"


def build_table():
    ours = {ds: load_ours(ds) for ds in PUB}

    L = []
    L.append(r"\begin{tabular}{l l cccc cccc cc}")
    L.append(r"\toprule")
    L.append(r" & & \multicolumn{4}{c}{To End (Forward)}"
             r" & \multicolumn{4}{c}{To Start (Backward)}"
             r" & \multicolumn{2}{c}{Any Point} \\")
    L.append(r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-12}")
    L.append(r" & & \multicolumn{2}{c}{On-Trajectory} & \multicolumn{2}{c}{Off-Trajectory}"
             r" & \multicolumn{2}{c}{On-Trajectory} & \multicolumn{2}{c}{Off-Trajectory}"
             r" & \multicolumn{2}{c}{Off-Trajectory} \\")
    L.append(r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}"
             r"\cmidrule(lr){9-10}\cmidrule(lr){11-12}")
    L.append(r" & & Matched & Cross & Matched & Cross & Matched & Cross"
             r" & Matched & Cross & Matched & Cross \\")
    L.append(r"\midrule")

    summary = {}
    for ds, label in (("gibson", "Gibson"), ("hm3d", "HM3D")):
        pub, our = PUB[ds], ours[ds]
        d_sr = [round(our[c][0] - pub[c][0], 1) for c in COLS]
        d_sp = [round(our[c][1] - pub[c][1], 1) for c in COLS]

        # reproduced row: tinted across the board so the eye can find it
        rep_cells = [r"\cellcolor{reprow}" + cell(*our[c]) for c in COLS]
        # delta row: each cell shaded by the sign of its SR deviation
        delta_cells = []
        for a, b in zip(d_sr, d_sp):
            tint = ("poscell" if a > 1e-9 else
                    "negcell" if a < -1e-9 else "zerocell")
            delta_cells.append(rf"\cellcolor{{{tint}}}${a:+.1f}$\,/\,${b:+.1f}$")

        rows = [
            (r"\textsc{Published}", [cell(*pub[c]) for c in COLS]),
            (r"\textsc{Reproduced}", rep_cells),
            (r"$\Delta$ (pp)", delta_cells),
        ]
        for i, (name, cells) in enumerate(rows):
            mr = rf"\multirow{{3}}{{*}}{{{label}}}" if i == 0 else ""
            L.append(f"{mr} & {name} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule")
        summary[ds] = (d_sr, d_sp)

    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L), summary


def main():
    tab, summary = build_table()

    doc = rf"""\documentclass[10pt]{{article}}
\usepackage[margin=1.6cm,landscape]{{geometry}}
\usepackage{{booktabs, multirow, amsmath, xcolor, colortbl}}
\usepackage{{newtxtext,newtxmath}}
\definecolor{{reprow}}{{HTML}}{{EDF2F9}}
\definecolor{{poscell}}{{HTML}}{{D8E9F5}}
\definecolor{{negcell}}{{HTML}}{{F7DEDC}}
\definecolor{{zerocell}}{{HTML}}{{F0F0F0}}
\pagestyle{{empty}}
\begin{{document}}
\begin{{table}}[h]
\centering
\caption{{\textbf{{TABLE I-style reproduction comparison.}} Published values are
Table~I of the original paper (LoTIS with obstacle avoidance); reproduced values
are from this work, 1520 Gibson and 2040 HM3D episodes. Each cell is
success rate (\%) with SPL (\%) in parentheses. The $\Delta$ row gives
reproduction minus published, as SR\,/\,SPL, shaded by sign.
Success is arrival within 0.5\,m of the goal within 1000 simulation steps.}}
\label{{tab:reproduction}}
\footnotesize
\setlength{{\tabcolsep}}{{3.4pt}}
\renewcommand{{\arraystretch}}{{1.10}}
{tab}
\end{{table}}
\end{{document}}
"""
    os.makedirs(OUTDIR, exist_ok=True)
    with open(f"{OUTDIR}/reproduction_table_preview.tex", "w") as f:
        f.write(doc)
    with open(f"{OUTDIR}/reproduction_table.tex", "w") as f:
        f.write("% LoTIS reproduction vs published -- paper Table I layout\n")
        f.write("% Requires: booktabs, multirow, amsmath, xcolor, colortbl\n")
        f.write("% Wrap in \\begin{table*}[t] ... \\end{table*} with a \\caption\n")
        f.write(tab + "\n")

    print("wrote reproduction_table.tex and reproduction_table_preview.tex")
    for ds in ("gibson", "hm3d"):
        d_sr, d_sp = summary[ds]
        n_exact = sum(1 for v in d_sr if abs(v) < 1e-9)
        print(f"  {ds:7s} exact SR {n_exact}/10   mean|dSR| {sum(map(abs,d_sr))/10:.2f} pp"
              f"   mean|dSPL| {sum(map(abs,d_sp))/10:.2f} pp")


if __name__ == "__main__":
    main()
