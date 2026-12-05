"""Generate the reproduction comparison table (Markdown + LaTeX) for both benchmarks.

Published values are Table I of the LoTIS paper, "LoTIS + obstacle avoidance"
column -- the configuration this reproduction implements (the evaluation method
config sets use_geodesic_follower: true).
"""
import glob
import json
import os

EVAL_ROOT = "/home/weicong/lotis/eval_results__authors__cap2"
OUT_MD = "/home/weicong/lotis_work/figures/comparison_table.md"
OUT_TEX = "/home/weicong/lotis_work/figures/comparison_table.tex"

PAPER = {
    "gibson": {   # SR% (SPL%)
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

# readable condition labels, grouped the way the paper's Table I is laid out
COND_ROW = [
    ("on_start_forward_matched_camera",   "Forward, on-traj"),
    ("on_start_forward_cross_camera",     "Forward, on-traj"),
    ("on_start_backward_matched_camera",  "Backward, on-traj"),
    ("on_start_backward_cross_camera",    "Backward, on-traj"),
    ("off_start_forward_matched_camera",  "Forward, off-traj"),
    ("off_start_forward_cross_camera",    "Forward, off-traj"),
    ("off_start_backward_matched_camera", "Backward, off-traj"),
    ("off_start_backward_cross_camera",   "Backward, off-traj"),
    ("off_start_any_matched_camera",      "Any point, off-traj"),
    ("off_start_any_cross_camera",        "Any point, off-traj"),
]


def load_ours(ds):
    got = {}
    for p in sorted(glob.glob(f"{EVAL_ROOT}/{ds}/*/lotis/results.json")):
        cond = os.path.basename(os.path.dirname(os.path.dirname(p)))
        s = json.load(open(p))["summary"]
        got[cond] = (round(s["success_rate"] * 100.0, 1),
                     round(s["mean_spl"] * 100.0, 1),
                     len(json.load(open(p))["trajectories"]))
    return got


def stats(paper, ours):
    dsr, dsp, ex = [], [], 0
    for c in paper:
        if c not in ours:
            continue
        d1 = ours[c][0] - paper[c][0]
        d2 = ours[c][1] - paper[c][1]
        dsr.append(abs(d1)); dsp.append(abs(d2))
        if abs(d1) < 1e-9:
            ex += 1
    return (ex, len(dsr), sum(dsr) / len(dsr), max(dsr), sum(dsp) / len(dsp), max(dsp))


def main():
    ours = {ds: load_ours(ds) for ds in PAPER}
    md = ["# LoTIS 复现结果与论文对照", ""]
    md.append("对照对象：论文 Table I 的 **LoTIS + obstacle avoidance** 栏")
    md.append("（依据：评测配置 `use_geodesic_follower: true` 即论文所述避障组件）")
    md.append("")

    for ds in ("gibson", "hm3d"):
        paper, our = PAPER[ds], ours[ds]
        md.append(f"## {ds.upper()}  ({len(our)} 条件 × {sum(v[2] for v in our.values())} 次运行)")
        md.append("")
        md.append("| 条件 | 相机 | 论文 SR | 复现 SR | ΔSR | 论文 SPL | 复现 SPL | ΔSPL |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for cond, label in COND_ROW:
            if cond not in paper or cond not in our:
                continue
            cam = "matched" if cond.endswith("matched_camera") else "cross"
            p_sr, p_sp = paper[cond]
            o_sr, o_sp, _ = our[cond]
            d1, d2 = o_sr - p_sr, o_sp - p_sp
            star = " **✓**" if abs(d1) < 1e-9 else ""
            md.append(f"| {label} | {cam} | {p_sr:.1f} | {o_sr:.1f} | {d1:+.1f}{star} "
                      f"| {p_sp:.1f} | {o_sp:.1f} | {d2:+.1f} |")
        ex, n, msr, xsr, msp, xsp = stats(paper, our)
        md.append("")
        md.append(f"- **SR 完全一致 {ex}/{n}**；平均绝对偏差 **{msr:.2f} pp**，最大 {xsr:.2f} pp")
        md.append(f"- **SPL 平均绝对偏差 {msp:.2f} pp**，最大 {xsp:.2f} pp")
        md.append("")

    exG, nG, msrG, _, mspG, _ = stats(PAPER["gibson"], ours["gibson"])
    exH, nH, msrH, _, mspH, _ = stats(PAPER["hm3d"], ours["hm3d"])
    md += [
        "## 汇总", "",
        "| | Gibson | HM3D | 合计 |", "|---|---:|---:|---:|",
        f"| 条件数 | {nG} | {nH} | {nG + nH} |",
        f"| episodes | 1520 | 2040 | 3560 |",
        f"| **SR 完全一致** | **{exG}/{nG}** | **{exH}/{nH}** | **{exG + exH}/{nG + nH}** |",
        f"| SR 平均绝对偏差 | {msrG:.2f} pp | {msrH:.2f} pp | {(msrG * nG + msrH * nH) / (nG + nH):.2f} pp |",
        f"| SPL 平均绝对偏差 | {mspG:.2f} pp | {mspH:.2f} pp | {(mspG * nG + mspH * nH) / (nG + nH):.2f} pp |",
        "",
        "**未复现部分**：真机实验（Table II）、消融实验（Table A1）、基线对比（ViNT / FAINT / NoMaD，"
        "`nav_eval` 仅提供 `lotis` 一个方法）。",
        "",
    ]
    md_txt = "\n".join(md) + "\n"
    with open(OUT_MD, "w") as f:
        f.write(md_txt)

    # ---- LaTeX (booktabs) -------------------------------------------------
    tex = [
        r"% LoTIS reproduction vs published results (paper Table I, + obstacle avoidance)",
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Reproduction of LoTIS on the Gibson and HM3D navigation benchmarks. "
        r"Published values are Table~I of the original paper (LoTIS with obstacle avoidance). "
        r"$\Delta$ is reproduction minus published. Success is arrival within 0.5\,m of the goal "
        r"within 1000 simulation steps.}",
        r"\label{tab:reproduction}", r"\small",
        r"\begin{tabular}{llcccccc}", r"\toprule",
        r"& & \multicolumn{3}{c}{Success rate (\%)} & \multicolumn{3}{c}{SPL (\%)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Dataset & Condition & Published & Ours & $\Delta$ & Published & Ours & $\Delta$ \\",
        r"\midrule",
    ]
    for ds in ("gibson", "hm3d"):
        paper, our = PAPER[ds], ours[ds]
        for i, (cond, label) in enumerate(COND_ROW):
            if cond not in paper or cond not in our:
                continue
            cam = "matched" if cond.endswith("matched_camera") else "cross"
            p_sr, p_sp = paper[cond]
            o_sr, o_sp, _ = our[cond]
            dsname = r"\multirow{10}{*}{Gibson}" if (ds == "gibson" and i == 0) else \
                     (r"\multirow{10}{*}{HM3D}" if (ds == "hm3d" and i == 0) else "")
            tex.append(f"{dsname} & {label}, {cam} & {p_sr:.1f} & {o_sr:.1f} & "
                       f"{o_sr - p_sr:+.1f} & {p_sp:.1f} & {o_sp:.1f} & {o_sp - p_sp:+.1f} \\\\")
        tex.append(r"\midrule")
    tex += [
        r"\multicolumn{2}{l}{Mean $|\Delta|$ (SR)} & \multicolumn{3}{c}{"
        f"{(msrG * nG + msrH * nH) / (nG + nH):.2f} pp}} & \\multicolumn{{3}}{{c}}{{"
        f"{(mspG * nG + mspH * nH) / (nG + nH):.2f} pp}} \\\\",
        r"\multicolumn{2}{l}{Exact SR matches} & \multicolumn{3}{c}{"
        f"{exG + exH}/{nG + nH}}} & \\multicolumn{{3}}{{c}}{{--}} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table*}", "",
    ]
    with open(OUT_TEX, "w") as f:
        f.write("\n".join(tex))

    print(md_txt)
    print(f"\n-> {OUT_MD}\n-> {OUT_TEX}")


if __name__ == "__main__":
    main()
