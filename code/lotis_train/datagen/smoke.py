"""Stage 1 -- data-generation smoke test.

Generates a handful of (trajectory, query, labels) triples in one scene, runs the
camera-convention scan, and writes a QA overlay PNG per query so the projection
can be eyeballed against the real geometry.

Usage:
    python -m lotis_train.datagen.smoke --scene hm3d --traj 5 --query 5
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

SCENES_ROOT = "/media/hdd1/weicong/habitat-data"
OUT_DIR = "/home/weicong/lotis_work/datagen_qa"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from lotis_train.datagen import cameras as cam_mod  # noqa: E402
from lotis_train.datagen import labels as lab_mod  # noqa: E402
from lotis_train.datagen import sampler as smp_mod  # noqa: E402


def render_pose(rt, position, rotation_xyzw, sensor_types):
    """Set the agent pose and render. Returns obs dict keyed by sensor uuid."""
    import habitat_sim
    from habitat_sim.sensor import SensorType

    st = habitat_sim.AgentState()
    st.position = np.asarray(position, np.float32)
    st.rotation = habitat_sim.utils.common.quat_from_coeffs(np.asarray(rotation_xyzw, np.float32))
    rt.sim.agents[0].set_state(st)
    rt.reset_camera_rotation(0)
    obs = rt.get_observations([0], sensor_types)[0]

    # world pose of the colour sensor -- what the projection must be relative to.
    # Rotation comes back as a MATRIX via numpy-quaternion, so there is no
    # component-ordering assumption anywhere in the pipeline.
    import quaternion as npq
    sstate = rt.sim.agents[0].get_state().sensor_states["color_sensor"]
    s_pos = np.asarray(sstate.position, np.float64)
    s_R = np.asarray(npq.as_rotation_matrix(sstate.rotation), np.float64)
    return obs, s_pos, s_R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hm3d", choices=["hm3d", "gibson"])
    ap.add_argument("--scene", default=None, help="scene id; default = first discovered")
    ap.add_argument("--traj", type=int, default=5)
    ap.add_argument("--query", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--on-traj", action="store_true",
                    help="put the query camera ON a trajectory pose: the trajectory "
                         "then lies ahead of it, so almost every point should be "
                         "visible and the convention scan gets a strong signal")
    ap.add_argument("--fix-camera", action="store_true",
                    help="pin fov=90 height=1.0 aspect=1.0 (square) to isolate the "
                         "FOV-axis convention from the projection itself")
    a = ap.parse_args()

    import habitat_sim
    from habitat_sim.sensor import SensorType
    from nav_eval.config import load_config
    from nav_eval.habitat import discover_scenes, HabitatRuntime

    rng = np.random.default_rng(a.seed)
    os.makedirs(OUT_DIR, exist_ok=True)

    cfg = load_config(f"nav_eval/configs/datasets/{a.dataset}.yaml")
    for sd in cfg.simulator.scene_datasets:
        sd.data_path = SCENES_ROOT
    scenes = discover_scenes(cfg.simulator.scene_datasets)
    if not scenes:
        raise SystemExit("no scenes discovered -- check --dataset and the scene root")
    info = next((s for s in scenes if a.scene and a.scene in s["scene_id"]), scenes[0])
    print(f"scene: {info['scene_id']}\n")

    author_q = smp_mod.load_author_rotations()
    print(f"author rotation pool: {len(author_q)} quaternions (resampled, not fitted)\n")

    rt = HabitatRuntime(cfg.simulator)
    if not rt.initialize(info["scene_path"], info["scene_dataset_config"], info["needs_lighting"]):
        raise SystemExit("scene failed to load")
    if not rt.load_navmesh():
        raise SystemExit("navmesh failed")

    pf = rt.sim.pathfinder
    total_pts = total_vis = 0
    scan_acc: dict[str, float] = {}
    scans = 0

    for t in range(a.traj):
        poses = smp_mod.sample_trajectory(pf, rng)
        if poses is None:
            print(f"traj {t}: sampling failed, skipped")
            continue
        rots = smp_mod.trajectory_rotations(poses, rng, author_q)
        # The paper projects trajectory CAMERA CENTRES, i.e. the navmesh pose
        # raised by the trajectory's own camera height -- not the floor points.
        tcp = cam_mod.sample_camera(rng)
        centres = poses + np.array([0.0, tcp.height, 0.0])
        print(f"traj {t}: {len(poses)} frames, {np.linalg.norm(np.diff(poses,axis=0),axis=1).sum():.1f} m, "
              f"cam h={tcp.height:.2f} m")

        # trajectory frames are only needed here as the *points to localise*;
        # full generation would render them too (see the plan, Stage 2)
        for q in range(a.query):
            if a.on_traj:
                k = 0   # start of the trajectory: the whole path lies ahead
                qpos, qrot = poses[k], rots[k]
            else:
                qpos, qrot = smp_mod.sample_query_pose(pf, poses, rng, author_q)
            if qpos is None:
                continue
            cp = (cam_mod.CameraParams(fov=90.0, height=1.0, aspect_ratio=1.0)
                  if a.fix_camera else cam_mod.sample_camera(rng))
            H, W = cam_mod.resolution_for(cp.aspect_ratio)
            rt.update_camera_params(0, cp.fov, cp.height, cp.aspect_ratio)

            obs, s_pos, s_R = render_pose(rt, qpos, qrot, [SensorType.COLOR, SensorType.DEPTH])
            rgb = obs["color_sensor"][:, :, :3]
            depth_raw = np.asarray(obs["depth_sensor"], np.float64)
            depth = depth_raw.reshape(rgb.shape[0], rgb.shape[1])
            K = cam_mod.intrinsics(cp.fov, rgb.shape[1], rgb.shape[0])

            # Convention scan uses the FLOOR poses: they lie on a rendered
            # surface, so projected depth and rendered depth are comparable.
            # (Trajectory camera centres float in mid-air -- see labels.py.)
            scan = lab_mod.scan_convention(poses, s_pos, s_R, K, depth)
            for name, vis, ag, n in scan:
                scan_acc[name] = scan_acc.get(name, 0.0) + ag
            scans += 1
            best_name, best_vis, best_agree, best_n = scan[0]

            if q == 0 and t == 0:
                print(f"\n  raw depth shape={depth_raw.shape} -> {depth.shape}")
                print(f"  depth: min={depth.min():.2f} max={depth.max():.2f} "
                      f"median={np.median(depth):.2f}  (zeros={100*(depth<=0).mean():.1f}%)")
                print(f"  rgb={rgb.shape}  K[0,0]={K[0,0]:.1f}  cx={K[0,2]:.0f} cy={K[1,2]:.0f}")
                d0 = np.linalg.norm(centres - s_pos[None, :], axis=1)
                print(f"  sensor->traj-centre distance: min={d0.min():.2f} max={d0.max():.2f} m")
                print(f"    {'conv':9s} {'agree':>7s} {'vis':>7s}  in_frame")
                for nm, vis, ag, nn in scan[:4]:
                    print(f"    {nm:9s} {ag:7.3f} {vis:7.3f}  {nn:3d}/{len(poses)}")
                # per-point view for the winner: projected depth vs rendered depth
                uv, zz = lab_mod.project(poses, s_pos, s_R, K, lab_mod._CANDIDATES[scan[0][0]])
                inf, _ = lab_mod.surface_agreement(uv, depth, zz, 0.15)
                idx = np.where(inf)[0][:6]
                print("    win-convention per-point (z_proj vs depth_at_pixel):")
                for i in idx:
                    ui = int(np.clip(round(uv[i,0]),0,rgb.shape[1]-1)); vi = int(np.clip(round(uv[i,1]),0,rgb.shape[0]-1))
                    print(f"      pt{i:2d}  z={zz[i]:5.2f}  depth={depth[vi,ui]:5.2f}  diff={zz[i]-depth[vi,ui]:+5.2f}")
                print()

            lab = lab_mod.compute_labels(centres, s_pos, s_R, K, depth,
                                         lab_mod._CANDIDATES[best_name])
            n_vis = int((lab[:, 2] > 0.5).sum())
            total_pts += len(poses)
            total_vis += n_vis

            if q < 2:
                _write_qa(rgb, lab, f"t{t}_q{q}_{best_name}_vis{n_vis}.png", best_name)

    print("\n=== convention scan (mean depth-agreement score) ===")
    for name, tot in sorted(scan_acc.items(), key=lambda kv: -kv[1]):
        print(f"  {name:10s} {tot/max(scans,1):6.3f}")
    print(f"\nscans: {scans}   trajectory points: {total_pts}   visible: {total_vis} "
          f"({100.0*total_vis/max(total_pts,1):.1f}%)")
    print(f"QA overlays -> {OUT_DIR}")
    rt.close()


def _write_qa(rgb: np.ndarray, lab: np.ndarray, name: str, conv: str) -> None:
    """Render the query view with predicted points drawn on it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H, W = rgb.shape[:2]
    fig, ax = plt.subplots(figsize=(7, 7 * H / W))
    ax.imshow(rgb)
    vis = lab[:, 2] > 0.5
    for mask, col, lbl in ((~vis, "#B64342", "not visible"), (vis, "#2E7D8F", "visible")):
        if mask.any():
            px = (lab[mask, 1] + 1) / 2 * (W - 1)
            py = (lab[mask, 0] + 1) / 2 * (H - 1)
            ax.scatter(px, py, s=55, c=col, edgecolors="white", linewidths=0.8,
                       label=f"{lbl} ({mask.sum()})", zorder=3)
    order = np.argsort(lab[:, 3])
    ax.plot((lab[order, 1] + 1) / 2 * (W - 1), (lab[order, 0] + 1) / 2 * (H - 1),
            "-", c="white", lw=1.0, alpha=0.7, zorder=2)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"{name}\nconvention={conv}", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
