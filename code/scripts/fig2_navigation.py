"""Fig. 2 — the image-space guidance drives near-geodesic navigation.

Results-level question
    Does LoTIS's image-space localisation actually produce navigation that
    tracks the shortest path, and where does that break down?

Figure-level claim
    Across every evaluated condition the executed path closely follows the
    geodesic, and the residual failures concentrate in the hardest condition.

What could overturn it
    Executed paths systematically longer than the geodesic, or failures spread
    uniformly rather than concentrated where the task is hardest.

Panel roles (necessity-tested; roles are distinct, not repeated metrics)
    a  representative example   an easy-condition rollout that succeeds
    b  representative example   a hard-condition rollout that still succeeds
    c  boundary / failure case  a hard-condition rollout that times out
    d  primary quantitative     all 1520 runs: executed path length vs geodesic

Panels a-c differ in the inference they carry (typical behaviour vs the
boundary of the claim), not merely in which condition they show.

Usage:
    python fig2_navigation.py collect     # reads results.json + computes geodesics
    python fig2_navigation.py plot
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

EVAL_ROOT = "/home/weicong/lotis/eval_results__authors__cap2/gibson"
SCENES = "/media/hdd1/weicong/habitat-data"
EVALDS = "/home/weicong/lotis-eval/extracted/gibson"
CACHE = "/home/weicong/lotis_work/fig2_data.pkl"
OUTDIR = "/home/weicong/lotis_work/figures"

START_QT = {"on": "on_traj", "off": "off_traj"}
DIR_TM = {"forward": "forward", "backward": "backward", "any": "goal_point"}
CAM_AUG = {"matched": False, "cross": True}


def case_name(start, direction, camera):
    return f"{start}_start_{direction}_{camera}_camera"


# ---------------------------------------------------------------- collect ----
def collect():
    import habitat_sim
    from nav_eval.config import load_config
    from nav_eval.habitat import discover_scenes, HabitatRuntime
    from nav_eval.dataset import NavigationDataset

    # ---- 1. aggregate every run from results.json -------------------------
    runs = []
    for p in sorted(glob.glob(f"{EVAL_ROOT}/*/lotis/results.json")):
        cond = os.path.basename(os.path.dirname(os.path.dirname(p)))
        with open(p) as f:
            d = json.load(f)
        for t in d["trajectories"]:
            runs.append(dict(
                condition=cond, scene=t["scene_id"], traj=t["trajectory_id"],
                query=t["query_id"], success=bool(t["success"]),
                timeout=bool(t["timeout"]), spl=float(t["spl"]),
                path_len=float(t["path_length"]),
                geo=float(t["geodesic_distance"]),
                steps=int(t["num_steps"])))
    print(f"aggregated {len(runs)} runs from {len(set(r['condition'] for r in runs))} conditions")

    # ---- 2. pick representative episodes ---------------------------------
    hard = case_name("on", "backward", "cross")
    easy = case_name("on", "forward", "matched")

    def first(cond, pred):
        for r in runs:
            if r["condition"] == cond and pred(r):
                return r
        return None

    picks = [
        ("a", "easy condition, succeeds", first(easy, lambda r: r["success"])),
        ("b", "hard condition, still succeeds",
         first(hard, lambda r: r["success"] and r["spl"] > 0.9)),
        ("c", "hard condition, times out",
         first(hard, lambda r: r["timeout"] or not r["success"])),
    ]

    # ---- 3. for each pick: geodesic path + reference poses ----------------
    cfg = load_config("nav_eval/configs/datasets/gibson.yaml")
    for sd in cfg.simulator.scene_datasets:
        sd.data_path = SCENES
    by_id = {s["scene_id"]: s for s in discover_scenes(cfg.simulator.scene_datasets)}

    detail = []
    for tag, desc, r in picks:
        if r is None:
            print(f"  [{tag}] no matching run found -- skipped")
            continue
        start, direction, camera = r["condition"].split("_start_")[0], None, None
        parts = r["condition"].split("_")
        start = parts[0]
        direction = parts[2]
        camera = parts[3]

        ds = NavigationDataset(dataset_path=EVALDS, max_queries_per_trajectory=2,
                               use_augmented=CAM_AUG[camera], query_type=START_QT[start],
                               tracking_mode=DIR_TM[direction])
        ep = None
        for e in ds:
            if (e["scene_id"] == r["scene"] and e["trajectory_id"] == r["traj"]
                    and e["query_id"] == r["query"]):
                ep = e
                break
        if ep is None:
            print(f"  [{tag}] episode not found in dataset -- skipped")
            continue

        rt = HabitatRuntime(cfg.simulator)
        info = by_id[ep["scene_id"]]
        rt.initialize(info["scene_path"], info["scene_dataset_config"], info["needs_lighting"])
        rt.load_navmesh()
        tm = DIR_TM[direction]
        if tm == "backward":
            goal = ep["poses"][0]
        elif tm == "goal_point":
            goal = ep["poses"][ep["goal_point_id"]]
        else:
            goal = ep["poses"][-1]
        start_pos = np.asarray(ep["query_pose"]["position"], np.float32)
        geo_pts, _ = rt.compute_path(start_pos, goal)
        rt.close()

        with open(f"{EVAL_ROOT}/{r['condition']}/lotis/results.json") as f:
            d = json.load(f)
        agent = None
        for t in d["trajectories"]:
            if (t["scene_id"] == r["scene"] and t["trajectory_id"] == r["traj"]
                    and t["query_id"] == r["query"]):
                agent = np.array(t["execution_path"], dtype=np.float32)
                break

        print(f"  [{tag}] {r['condition']} {r['scene']}/{r['traj']}/{r['query']} "
              f"success={r['success']} timeout={r['timeout']} "
              f"path={r['path_len']:.2f} geo={r['geo']:.2f} SPL={r['spl']:.3f}")
        detail.append(dict(tag=tag, desc=desc, run=r, poses=ep["poses"],
                           geo_pts=(np.array(geo_pts) if geo_pts is not None else None),
                           agent=agent, start=start_pos, goal=np.asarray(goal, np.float32)))

    with open(CACHE, "wb") as f:
        pickle.dump({"runs": runs, "detail": detail}, f)
    print(f"\ncached -> {CACHE}")


# ------------------------------------------------------------------ plot ----
PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "red_strong": "#B64342", "neutral_light": "#CFCECE",
    "neutral_mid": "#767676", "neutral_dark": "#4D4D4D",
    "gold": "#FFD700", "teal": "#42949E", "green_3": "#8BCF8B",
}


def add_panel_label(ax, label, x=0, y=1, x_offset_pt=-4, y_offset_pt=3,
                    fontsize=8, color="black", fontweight="bold", va="bottom"):
    from matplotlib.transforms import ScaledTranslation
    tr = ScaledTranslation(x_offset_pt / 72, y_offset_pt / 72, ax.figure.dpi_scale_trans)
    ax.text(x, y, label, transform=ax.transAxes + tr, fontsize=fontsize,
            fontweight=fontweight, color=color, ha="left", va=va)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import figstyle
    figstyle.apply(font_size=8)

    with open(CACHE, "rb") as f:
        data = pickle.load(f)
    runs, detail = data["runs"], data["detail"]

    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.35], hspace=0.62, wspace=0.34)

    # ---- a-c : representative rollouts -----------------------------------
    ax0 = None
    for k, d in enumerate(detail):
        ax = fig.add_subplot(gs[0, k])
        if k == 0:
            ax0 = ax
        p = d["poses"]
        ax.plot(p[:, 0], p[:, 2], "-", lw=0.8, color=PALETTE["neutral_light"],
                label="Reference trajectory", zorder=1)
        if d["geo_pts"] is not None and len(d["geo_pts"]) > 1:
            g = d["geo_pts"]
            ax.plot(g[:, 0], g[:, 2], "--", lw=1.0, color=PALETTE["neutral_mid"],
                    label="Geodesic", zorder=2)
        a = d["agent"]
        ax.plot(a[:, 0], a[:, 2], "-", lw=1.5, color=PALETTE["blue_main"],
                label="LoTIS", zorder=3)
        ax.scatter([d["start"][0]], [d["start"][2]], marker="^", s=26,
                   c=PALETTE["neutral_dark"], zorder=4, linewidths=0)
        ax.scatter([d["goal"][0]], [d["goal"][2]], marker="*", s=80,
                   c=PALETTE["red_strong"], zorder=4, linewidths=0)
        r = d["run"]
        ok = r["success"]
        ax.set_title(f"{'ABC'[k]}  {r['condition'].replace('_start_', '-start ').replace('_camera', '')}\n"
                     f"{'SUCCESS' if ok else 'TIMEOUT'}"
                     f"{'' if ok else ' - never reached goal'}   SPL {r['spl']:.2f}",
                     fontsize=6.3,
                     color=PALETTE["neutral_dark"] if ok else PALETTE["red_strong"])
        ax.set_aspect("equal", adjustable="datalim")
        ax.tick_params(labelsize=6)
        ax.set_xlabel("x (m)", fontsize=6, labelpad=1)
        ax.set_ylabel("z (m)", fontsize=6, labelpad=1)
        add_panel_label(ax, "abc"[k], x=0, y=1, x_offset_pt=0, y_offset_pt=22)

    # ---- d : all runs ------------------------------------------------------
    ax = fig.add_subplot(gs[1, :])
    geo = np.array([r["geo"] for r in runs])
    plen = np.array([r["path_len"] for r in runs])
    ok = np.array([r["success"] for r in runs])
    lim = [0, max(geo.max(), plen[ok].max() if ok.any() else plen.max()) * 1.1]
    ax.plot(lim, lim, "--", lw=0.9, color=PALETTE["neutral_mid"], label="y = x (ideal)", zorder=1)
    ax.scatter(geo[ok], plen[ok], s=5, c=PALETTE["blue_main"], alpha=0.30,
               linewidths=0, zorder=2, label=f"Succeeded (n = {int(ok.sum())})")
    ax.scatter(geo[~ok], plen[~ok], s=13, c=PALETTE["red_strong"], alpha=0.75,
               linewidths=0, zorder=3, label=f"Timed out (n = {int((~ok).sum())})")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Geodesic distance (m)", fontsize=7)
    ax.set_ylabel("Executed path length (m)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6.2, loc="lower right", markerscale=3)
    ratio = plen[ok] / geo[ok]
    ax.set_title(f"Every evaluated run ({len(runs)} total across 10 conditions)   |   "
                 f"succeeded {int(ok.sum())}/{len(runs)}   |   "
                 f"mean path / geodesic on successes = {ratio.mean():.3f}",
                 fontsize=7)
    add_panel_label(ax, "d", x=0, y=1, x_offset_pt=0, y_offset_pt=20)

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.5, 0.545), ncol=3,
               fontsize=6.4, frameon=False)

    fig.suptitle("LoTIS guidance drives near-geodesic paths; failures concentrate in the hardest condition",
                 fontsize=8.5, weight="bold", y=0.985)

    os.makedirs(OUTDIR, exist_ok=True)
    figstyle.relax_linespacing(fig)
    sys.path.insert(0, "/home/weicong/lotis_work/natureqa")
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(
        fig, json_out=f"{OUTDIR}/fig2_navigation.alignment.json",
        overlay_svg=f"{OUTDIR}/fig2_navigation.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)

    for fmt in ("svg", "pdf", "png"):
        fig.savefig(f"{OUTDIR}/fig2_navigation.{fmt}", dpi=600, facecolor="white")
    plt.close(fig)
    print(f"saved -> {OUTDIR}/fig2_navigation.[svg|pdf|png]")


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        plot()
