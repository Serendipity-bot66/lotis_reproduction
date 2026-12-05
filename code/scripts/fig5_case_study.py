"""Fig. 5 — one episode, in full.

A case study rather than an aggregate: what the robot sees, what LoTIS predicts
from each view, and how those predictions steer it along the trajectory.

Panels
    a  reference trajectory handed to the robot
    b  top-down: executed path vs geodesic vs reference, start / goal marked
    c  the robot's own view at eight points along the run, with the LoTIS
       prediction for that view overlaid

Pick a case with --case and an episode index with --ep. Defaults to a success in
the hardest Gibson condition (backward traversal with a mismatched camera).

Usage: python fig5_case_study.py [--case on_start_backward_cross_camera] [--ep 0]
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

SCENES = "/media/hdd1/weicong/habitat-data"
EVALDS = "/home/weicong/lotis-eval/extracted/gibson"
OUTDIR = "/home/weicong/lotis_work/figures"
CACHE = "/home/weicong/lotis_work/fig5_cache.pkl"

START_QT = {"on": "on_traj", "off": "off_traj"}
DIR_TM = {"forward": "forward", "backward": "backward", "any": "goal_point"}
CAM_AUG = {"matched": False, "cross": True}

C = {
    "ink": "#272727", "grey": "#8C8C8C", "grey_light": "#D6D6D6",
    "signal": "#0F4D92", "accent": "#B64342", "teal": "#2E7D8F",
    "gold": "#C9A227",
}


def add_panel_label(ax, label, x=0, y=1, x_offset_pt=-4, y_offset_pt=3,
                    fontsize=8, color="black", fontweight="bold", va="bottom"):
    from matplotlib.transforms import ScaledTranslation
    tr = ScaledTranslation(x_offset_pt / 72, y_offset_pt / 72, ax.figure.dpi_scale_trans)
    ax.text(x, y, label, transform=ax.transAxes + tr, fontsize=fontsize,
            fontweight=fontweight, color=color, ha="left", va=va)


# ------------------------------------------------------------------ collect --
def collect(case, ep_idx, n_shots=8, max_steps=1000):
    import habitat_sim
    from PIL import Image
    from nav_eval.config import load_config, load_method_config
    from nav_eval.habitat import discover_scenes, HabitatRuntime
    from nav_eval.dataset import NavigationDataset
    from nav_eval.registry import get_method
    from nav_eval import methods as _m  # noqa: F401

    parts = case.split("_")
    start, direction, camera = parts[0], parts[2], parts[3]

    cfg = load_config("nav_eval/configs/datasets/gibson.yaml")
    for sd in cfg.simulator.scene_datasets:
        sd.data_path = SCENES
    cfg.evaluation.dataset_path = EVALDS
    cfg.evaluation.query_type = START_QT[start]
    cfg.evaluation.tracking_mode = DIR_TM[direction]
    cfg.evaluation.use_augmented = CAM_AUG[camera]
    cfg.evaluation.change_camera = CAM_AUG[camera]
    cfg.evaluation.change_height = CAM_AUG[camera]
    cfg.evaluation.max_steps = max_steps
    cfg.evaluation.log_dir = f"/tmp/f5/{case}"

    by_id = {s["scene_id"]: s for s in discover_scenes(cfg.simulator.scene_datasets)}
    ds = NavigationDataset(dataset_path=EVALDS, max_queries_per_trajectory=2,
                           use_augmented=CAM_AUG[camera], query_type=START_QT[start],
                           tracking_mode=DIR_TM[direction])
    ep = list(ds)[ep_idx]
    print(f"  episode: {ep['scene_id']}/{ep['trajectory_id']}/{ep['query_id']}")

    rt = HabitatRuntime(cfg.simulator)
    info = by_id[ep["scene_id"]]
    rt.initialize(info["scene_path"], info["scene_dataset_config"], info["needs_lighting"])
    rt.load_navmesh()

    cp = ep["metadata"]["camera_params"]
    rt.update_camera_params(0, cp["fov"], cp["height"], cp["aspect_ratio"])
    rels = ep.get("aug_rel_rotations") or [None] * len(ep["rotations"])
    traj = []
    for p, r, rel in zip(ep["poses"], ep["rotations"], rels):
        st = habitat_sim.AgentState()
        st.position = np.asarray(p, np.float32)
        st.rotation = r
        rt.sim.agents[0].set_state(st)
        rt.reset_camera_rotation(0)
        if rel is not None:
            rt.update_rel_camera_rotation(
                0, habitat_sim.utils.common.quat_from_coeffs(np.asarray(rel, np.float32)))
        traj.append(rt.get_observations([0], [habitat_sim.SensorType.COLOR])[0]["color_sensor"][:, :, :3])

    tm = DIR_TM[direction]
    if tm == "backward":
        goal_pos, goal_idx = ep["poses"][0], 0
    elif tm == "goal_point":
        goal_pos, goal_idx = ep["poses"][ep["goal_point_id"]], ep["goal_point_id"]
    else:
        goal_pos, goal_idx = ep["poses"][-1], len(traj) - 1

    qcp = (ep["query_pose"]["camera_params"] if cfg.evaluation.change_camera
           else ep["metadata"]["camera_params"])
    sh = (ep["query_pose"]["camera_params"]["height"] if cfg.evaluation.change_height
          else ep["metadata"]["camera_params"]["height"])
    rt.update_camera_params(0, qcp["fov"], sh, qcp["aspect_ratio"])

    start_pos = np.asarray(ep["query_pose"]["position"], np.float32)
    st = habitat_sim.AgentState()
    st.position = start_pos
    st.rotation = habitat_sim.utils.common.quat_from_coeffs(ep["query_pose"]["rotation"])
    rt.sim.agents[0].set_state(st)

    geo_pts, geo_dist = rt.compute_path(start_pos, goal_pos)
    if geo_pts is None:
        geo_dist = float(np.linalg.norm(goal_pos - start_pos))

    method = get_method("lotis")(load_method_config(cfg))
    method.setup()
    method.set_simulator(rt)
    method.reset_episode({"scene_id": ep["scene_id"], "trajectory_id": ep["trajectory_id"],
                          "query_id": ep["query_id"], "rgb_images": traj,
                          "tracking_mode": ep["tracking_mode"], "goal_point_id": ep["goal_point_id"]})

    fx = (512 / 2.0) / np.tan(np.deg2rad(qcp["fov"]) / 2.0)
    K = np.array([[fx, 0, 256], [0, fx, 256], [0, 0, 1]], dtype=np.float32)
    dt = 1.0 / cfg.simulator.control_hz

    path = [rt.sim.agents[0].state.position.copy()]
    # Record EVERY step at half resolution. The figure subsamples evenly across
    # the episode as it actually ran (a fixed schedule against max_steps would
    # capture two frames when the episode ends at step 246 of 1000); the video
    # uses the whole sequence.
    shots, shot_overlay = [], []
    success, step = False, 0
    for step in range(max_steps):
        o = rt.get_observations([0], [habitat_sim.SensorType.COLOR])[0]
        rgb = o["color_sensor"][:, :, :3]
        a = method.act({"rgb": rgb, "rgb_pil": Image.fromarray(rgb), "intrinsics": K,
                        "position": rt.sim.agents[0].state.position.copy(),
                        "rotation": rt.sim.agents[0].state.rotation, "step": step})
        shots.append(np.ascontiguousarray(rgb[::2, ::2]))
        r = method._last_result
        shot_overlay.append((np.asarray(r.coords).copy(),
                             np.asarray(r.visibility).copy()))
        rt.step_velocity(float(np.clip(a.linear_velocity, -0.5, 0.5)),
                         float(np.clip(a.angular_velocity, -1.2, 1.2)), dt)
        pos = rt.sim.agents[0].state.position
        path.append(pos.copy())
        if np.linalg.norm(pos - goal_pos) < cfg.evaluation.success_distance_threshold:
            success = True
            break
    method.cleanup()
    rt.close()

    path = np.array(path)
    pl = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    spl = min(geo_dist / pl, 1.0) if (success and pl > 0) else 0.0

    data = dict(case=case, ep_idx=ep_idx, scene=ep["scene_id"], traj=ep["trajectory_id"],
                query=ep["query_id"], n_traj=len(traj), traj_frames=np.array(traj),
                goal_idx=goal_idx, poses=np.array(ep["poses"]),
                path=path, geo_pts=(np.array(geo_pts) if geo_pts is not None else None),
                geo_dist=geo_dist, path_len=pl, spl=spl, success=success,
                steps=step + 1, shots=np.array(shots),
                shot_overlay=shot_overlay, start=start_pos,
                goal=np.asarray(goal_pos, np.float32))
    with open(CACHE, "wb") as f:
        pickle.dump(data, f)
    print(f"  {'SUCCESS' if success else 'FAILED'}  steps={step+1}  path={pl:.2f} m  "
          f"geodesic={geo_dist:.2f} m  SPL={spl:.3f}")


# --------------------------------------------------------------------- plot --
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import figstyle
    figstyle.apply(font_size=8)

    with open(CACHE, "rb") as f:
        d = pickle.load(f)

    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(4, 4, height_ratios=[0.9, 1.55, 1.0, 1.0],
                          hspace=0.42, wspace=0.22)

    # ---- a : reference trajectory ----
    axa = fig.add_subplot(gs[0, :])
    axa.set_aspect("auto"); axa.set_xticks([]); axa.set_yticks([])
    for s in axa.spines.values():
        s.set_visible(False)
    fig.canvas.draw()
    bb = axa.get_position()
    cell_asp = (bb.width * fig.get_figwidth()) / (bb.height * fig.get_figheight())

    frames = d["traj_frames"]
    idx = np.linspace(0, len(frames) - 1, 6).astype(int)
    tiles = [frames[i][:512] for i in idx]
    gap = 6
    raw = np.full((512, gap * 5 + sum(t.shape[1] for t in tiles), 3), 255, np.uint8)
    x = 0
    for t in tiles:
        raw[:, x:x + t.shape[1]] = t
        x += t.shape[1] + gap
    h, w = raw.shape[:2]
    if w / h > cell_asp:
        nw, nh = w, int(round(w / cell_asp))
    else:
        nh, nw = h, int(round(h * cell_asp))
    strip = np.full((nh, nw, 3), 255, np.uint8)
    y0, x0 = (nh - h) // 2, (nw - w) // 2
    strip[y0:y0 + h, x0:x0 + w] = raw
    axa.imshow(strip, aspect="auto")
    seg = w / len(idx)
    for k, i in enumerate(idx):
        goal = (i == d["goal_idx"])
        axa.text(x0 + k * seg + seg / 2, y0 + h - 9, f"{i}" + ("  goal" if goal else ""),
                 fontsize=6, color="white", ha="center", va="bottom", zorder=5,
                 bbox=dict(boxstyle="round,pad=0.16",
                           fc=C["accent"] if goal else C["ink"], ec="none", alpha=0.8))
    axa.set_title("Reference trajectory handed to the robot  (RGB sequence, "
                  "frame index; red = goal frame)", fontsize=7.5)
    add_panel_label(axa, "a", x=0, y=1, x_offset_pt=0, y_offset_pt=16)

    # ---- b : top-down ----
    axb = fig.add_subplot(gs[1, :2])
    p = d["poses"]
    axb.plot(p[:, 0], p[:, 2], "-", lw=1.0, color=C["grey_light"],
             label="reference trajectory", zorder=1)
    if d["geo_pts"] is not None and len(d["geo_pts"]) > 1:
        g = d["geo_pts"]
        axb.plot(g[:, 0], g[:, 2], "--", lw=1.1, color=C["grey"],
                 label="geodesic", zorder=2)
    pa = d["path"]
    axb.plot(pa[:, 0], pa[:, 2], "-", lw=1.6, color=C["signal"],
             label="executed path", zorder=3)
    axb.plot([d["start"][0]], [d["start"][2]], "o", ms=5.5, mfc="white",
             mec=C["ink"], mew=1.0, zorder=4, label="start")
    axb.plot([d["goal"][0]], [d["goal"][2]], "*", ms=11, mfc=C["accent"],
             mec="white", mew=0.6, zorder=4, label="goal")
    axb.set_aspect("equal", adjustable="datalim")
    axb.set_xlabel("x (m)", fontsize=7.5, labelpad=1)
    axb.set_ylabel("z (m)", fontsize=7.5, labelpad=1)
    axb.tick_params(labelsize=7)
    axb.legend(fontsize=6.2, loc="best", handletextpad=0.4)
    axb.set_title("Top-down: executed path vs geodesic", fontsize=7.5)
    add_panel_label(axb, "b", x=0, y=1, x_offset_pt=0, y_offset_pt=16)

    # ---- b (right): run summary ----
    axs = fig.add_subplot(gs[1, 2:])
    axs.axis("off")
    ok = d["success"]
    rows = [("Scene", d["scene"]),
            ("Condition", d["case"].replace("_start_", "-start ").replace("_camera", "")),
            ("Outcome", "SUCCESS" if ok else "TIMEOUT"),
            ("Steps", f"{d['steps']}"),
            ("Path length", f"{d['path_len']:.2f} m"),
            ("Geodesic", f"{d['geo_dist']:.2f} m"),
            ("SPL", f"{d['spl']:.3f}")]
    for i, (k, v) in enumerate(rows):
        y = 0.95 - i * 0.135
        axs.text(0.02, y, k, fontsize=7.5, va="top", transform=axs.transAxes,
                 color=C["grey"])
        axs.text(0.42, y, v, fontsize=7.5, va="top", transform=axs.transAxes,
                 weight="bold",
                 color=(C["signal"] if (k == "Outcome" and ok)
                        else (C["accent"] if k == "Outcome" else C["ink"])))

    # ---- c : the robot's view along the run, with LoTIS overlaid ----
    n_shot = len(d["shots"])
    pick = np.linspace(0, n_shot - 1, 8).astype(int)
    for k, si in enumerate(pick):
        im = d["shots"][si]
        coords, vis = d["shot_overlay"][si]
        stp = int(si)
        r, c = divmod(k, 4)
        ax = fig.add_subplot(gs[2 + r, c])
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        hh, ww = im.shape[:2]
        vi = np.where(vis > 0.5)[0]
        if vi.size:
            cc = coords[vi]
            px = (cc[:, 1] + 1) / 2 * ww
            py = (cc[:, 0] + 1) / 2 * hh
            ax.scatter(px, py, s=13, c=C["gold"], edgecolors="white",
                       linewidths=0.35, zorder=3)
            if d["goal_idx"] in vi:
                gidx = int(np.where(vi == d["goal_idx"])[0][0])
                ax.scatter([px[gidx]], [py[gidx]], marker="*", s=95,
                           c=C["accent"], edgecolors="white", linewidths=0.5, zorder=4)
        ni = len(coords)
        ax.set_title(f"step {stp}   ({len(vi)}/{ni} visible)", fontsize=6.2, pad=2)
        if k == 0:
            add_panel_label(ax, "c", x=0, y=1, x_offset_pt=0, y_offset_pt=17)
            ax.scatter([], [], s=13, c=C["gold"], edgecolors="white", linewidths=0.35,
                       label="LoTIS prediction")
            ax.legend(fontsize=5.6, loc="lower right", handletextpad=0.3)

    fig.suptitle("One episode in full: what the robot sees and what LoTIS predicts",
                 fontsize=9, weight="bold", y=0.985)
    # the 'c' block starts below panel b; give its label vertical clearance from
    # panel b's x tick labels
    fig.subplots_adjust(top=0.93)

    os.makedirs(OUTDIR, exist_ok=True)
    figstyle.relax_linespacing(fig)
    sys.path.insert(0, "/home/weicong/lotis_work/natureqa")
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(
        fig, json_out=f"{OUTDIR}/fig5_case_study.alignment.json",
        overlay_svg=f"{OUTDIR}/fig5_case_study.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)

    for fmt in ("svg", "pdf", "png"):
        fig.savefig(f"{OUTDIR}/fig5_case_study.{fmt}", dpi=600)
    plt.close(fig)
    print(f"saved -> {OUTDIR}/fig5_case_study.[svg|pdf|png]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="on_start_backward_cross_camera")
    ap.add_argument("--ep", type=int, default=0)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if not a.plot_only:
        collect(a.case, a.ep)
    plot()
