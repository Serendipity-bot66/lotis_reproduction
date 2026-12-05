"""Replicate EvaluationRunner's navigation loop, capturing camera frames for visualization.

Usage: python nav_viz.py <start> <direction> <camera> <episode_index>
e.g.   python nav_viz.py off forward cross 3

All plot labels are English (no CJK font dependency).
"""
import sys
import numpy as np
import habitat_sim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from nav_eval.config import load_config, load_method_config
from nav_eval.habitat import discover_scenes, HabitatRuntime
from nav_eval.dataset import NavigationDataset
from nav_eval.registry import get_method
from nav_eval import methods as _methods  # noqa: F401  registers the 'lotis' method

SCENES = "/media/hdd1/weicong/habitat-data"
EVALDS = "/home/weicong/lotis-eval/extracted/gibson"
OUT = "/home/weicong/lotis_work/navviz"

START_QT = {"on": "on_traj", "off": "off_traj"}
DIR_TM = {"forward": "forward", "backward": "backward", "any": "goal_point"}
CAM_AUG = {"matched": False, "cross": True}


def run_case(start, direction, camera, ep_idx, n_frames=10, max_steps=1000):
    name = f"{start}_start_{direction}_{camera}_camera"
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
    cfg.evaluation.log_dir = f"/tmp/navviz/{name}"

    infos = discover_scenes(cfg.simulator.scene_datasets)
    by_id = {s["scene_id"]: s for s in infos}
    ds = NavigationDataset(dataset_path=EVALDS, max_queries_per_trajectory=2,
                           use_augmented=CAM_AUG[camera], query_type=START_QT[start],
                           tracking_mode=DIR_TM[direction])
    ep = list(ds)[ep_idx]
    print(f"[{name}] ep#{ep_idx}: {ep['scene_id']}/{ep['trajectory_id']}/{ep['query_id']}")

    rt = HabitatRuntime(cfg.simulator)
    info = by_id[ep["scene_id"]]
    rt.initialize(info["scene_path"], info["scene_dataset_config"], info["needs_lighting"])
    rt.load_navmesh()

    # Reference trajectory frames (rendered with the trajectory's own camera)
    cp = ep["metadata"]["camera_params"]
    rt.update_camera_params(0, cp["fov"], cp["height"], cp["aspect_ratio"])
    rels = ep.get("aug_rel_rotations") or [None] * len(ep["rotations"])
    traj_frames = []
    for p, r, rel in zip(ep["poses"], ep["rotations"], rels):
        st = habitat_sim.AgentState()
        st.position = np.asarray(p, np.float32)
        st.rotation = r
        rt.sim.agents[0].set_state(st)
        rt.reset_camera_rotation(0)
        if rel is not None:
            rt.update_rel_camera_rotation(
                0, habitat_sim.utils.common.quat_from_coeffs(np.asarray(rel, np.float32)))
        traj_frames.append(
            rt.get_observations([0], [habitat_sim.SensorType.COLOR])[0]["color_sensor"][:, :, :3])

    tm = DIR_TM[direction]
    if tm == "backward":
        goal_position = ep["poses"][0]
    elif tm == "goal_point":
        goal_position = ep["poses"][ep["goal_point_id"]]
    else:
        goal_position = ep["poses"][-1]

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

    geo_pts, geo_dist = rt.compute_path(start_pos, goal_position)
    if geo_pts is None:
        geo_dist = float(np.linalg.norm(goal_position - start_pos))

    method = get_method("lotis")(load_method_config(cfg))
    method.setup()
    method.set_simulator(rt)
    method.reset_episode({
        "scene_id": ep["scene_id"], "trajectory_id": ep["trajectory_id"],
        "query_id": ep["query_id"], "rgb_images": traj_frames,
        "tracking_mode": ep["tracking_mode"], "goal_point_id": ep["goal_point_id"]})

    fx = (512 / 2.0) / np.tan(np.deg2rad(qcp["fov"]) / 2.0)
    K = np.array([[fx, 0, 256], [0, fx, 256], [0, 0, 1]], dtype=np.float32)
    dt = 1.0 / cfg.simulator.control_hz

    path = [rt.sim.agents[0].state.position.copy()]
    shots, shot_steps = [], []
    capture_at = set(np.linspace(0, max_steps - 1, n_frames).astype(int))
    success = False
    step = 0
    for step in range(max_steps):
        o = rt.get_observations([0], [habitat_sim.SensorType.COLOR])[0]
        rgb = o["color_sensor"][:, :, :3]
        if step in capture_at:
            shots.append(rgb.copy())
            shot_steps.append(step)
        obs = {"rgb": rgb, "rgb_pil": Image.fromarray(rgb), "intrinsics": K,
               "position": rt.sim.agents[0].state.position.copy(),
               "rotation": rt.sim.agents[0].state.rotation, "step": step}
        a = method.act(obs)
        rt.step_velocity(float(np.clip(a.linear_velocity, -0.5, 0.5)),
                         float(np.clip(a.angular_velocity, -1.2, 1.2)), dt)
        pos = rt.sim.agents[0].state.position
        path.append(pos.copy())
        if np.linalg.norm(pos - goal_position) < cfg.evaluation.success_distance_threshold:
            success = True
            break

    method.cleanup()
    rt.close()

    path = np.array(path)
    pl = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    spl = min((geo_dist / pl), 1.0) if (success and pl > 0) else 0.0
    final_dist = float(np.linalg.norm(path[-1] - goal_position))

    # ---------------- plotting ----------------
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(3, 5, height_ratios=[2.4, 1.0, 1.0], hspace=0.22, wspace=0.10)

    ax = fig.add_subplot(gs[0, :3])
    if geo_pts is not None and len(geo_pts) > 1:
        g = np.array(geo_pts)
        ax.plot(g[:, 0], g[:, 2], "--", c="tab:green", lw=2.2,
                label=f"Geodesic path ({geo_dist:.2f} m)")
    t = np.array(ep["poses"])
    ax.plot(t[:, 0], t[:, 2], "-", c="tab:blue", lw=1.6, alpha=0.55,
            label="Reference trajectory")
    ax.plot(path[:, 0], path[:, 2], "-o", c="tab:red", ms=3, lw=2.2,
            label=f"Agent path ({pl:.2f} m)")
    ax.scatter([start_pos[0]], [start_pos[2]], marker="^", s=210, c="black",
               zorder=5, label="Start")
    ax.scatter([goal_position[0]], [goal_position[2]], marker="*", s=540, c="gold",
               edgecolors="black", lw=1.5, zorder=5, label="Goal")
    ax.scatter([path[-1, 0]], [path[-1, 2]], marker="X", s=160, c="magenta",
               zorder=5, label="End")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10, loc="best")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title("Top-down view: agent path vs geodesic vs reference trajectory",
                 fontsize=12)

    ax = fig.add_subplot(gs[0, 3:])
    ax.axis("off")
    ax.text(0.0, 1.0, name, fontsize=14, weight="bold", va="top",
            transform=ax.transAxes)
    rows = [("Scene / query", f"{ep['scene_id']} / {ep['query_id']}"),
            ("Result", "SUCCESS" if success else "FAILED"),
            ("Steps", f"{step + 1} / {max_steps}"),
            ("Path length", f"{pl:.2f} m"),
            ("Geodesic dist", f"{geo_dist:.2f} m"),
            ("SPL", f"{spl:.3f}"),
            ("Final dist to goal", f"{final_dist:.3f} m"),
            ("Ref. traj frames", f"{len(traj_frames)}")]
    for i, (k, v) in enumerate(rows):
        y = 0.86 - i * 0.098
        ax.text(0.02, y, k, fontsize=11.5, va="top", transform=ax.transAxes, alpha=0.6)
        col = ("green" if success else "red") if k == "Result" else "black"
        ax.text(0.47, y, v, fontsize=11.5, va="top", transform=ax.transAxes,
                weight="bold", color=col)

    ncol = 5
    for k, (im, s) in enumerate(zip(shots, shot_steps)):
        r, c = divmod(k, ncol)
        if r > 1:
            break
        a2 = fig.add_subplot(gs[1 + r, c])
        a2.imshow(im)
        a2.axis("off")
        a2.set_title(f"step {s}", fontsize=9)

    fig.suptitle(f"{name}   |   {ep['scene_id']}/{ep['trajectory_id']}/{ep['query_id']}",
                 fontsize=14, y=0.965)
    p = f"{OUT}/{name}_ep{ep_idx}.png"
    fig.savefig(p, dpi=92, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> {p}")
    print(f"  {'SUCCESS' if success else 'FAILED'} | steps={step + 1} | "
          f"path={pl:.2f}m | geo={geo_dist:.2f}m | SPL={spl:.3f}")
    return success


if __name__ == "__main__":
    run_case(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
