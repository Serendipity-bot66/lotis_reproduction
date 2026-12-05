"""Training data -- real (query view, reference trajectory) samples with features.

Renders with habitat, runs images through DINOv3 with the released
preprocessing, and stores the RAW projection quantities: pixel `uv`, view-axis
depth `z`, the occlusion verdict, Euclidean distance in metres, and each query
image's size.

Raw rather than finished labels, deliberately -- `validate.py` re-derives the
labels under candidate conventions to check them against the released
checkpoint, and anything not stored here cannot be tested there. It is also why
`d_px` and `d_min` are both kept: they are the two occlusion rules Stage 3 had
to choose between.

QUERY MODE. `--query-mode vicinity` is the paper's simulated half. `cross` is
its real-world half moved into Habitat: the query becomes a frame of ANOTHER
trajectory in the same scene, carrying that frame's heading and camera with it.
Keep the two corpora in separate output directories -- they are different
training distributions, and mixing them silently would confound the comparison.

SHAPE. One trajectory carries `--query-per-traj` query views (`TRAJ_MULTIPLIER`
in the authors' config), and every query has its own labels -- the trajectory is
the same, the camera is not. So labels are indexed by PAIR p = trajectory*Q + j
and `pair_offsets` gives each pair's block. The model encodes query rows
independently (`model.py:886-926` never reads `seq_lens`), so this is a pure
batching choice, not a modelling one.

Output is sharded: `--shard-size` trajectories per file. A single 2000-trajectory
file would be ~14 GB read into RAM whole by `np.load`.

    PYTHONPATH=. python -m lotis_train.datagen.generate \
        --dataset hm3d --scenes 300 --traj-per-scene 7 --query-per-traj 8 \
        --out-dir ~/lotis_data/feats/shard
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import cameras as cam_mod
from . import features as feat_mod
from . import labels as lab_mod
from . import sampler as smp_mod

SCENES_ROOT = "/media/hdd1/weicong/habitat-data"
DEFAULT_OUT_DIR = "/home/weicong/lotis_data/feats"

# Retry budget for trajectory PLANNING, as a multiple of --traj-per-scene. A
# scene that cannot yield the requested number of trajectories reports it rather
# than quietly shortening the corpus; see the planning loop in main().
PLAN_ATTEMPTS = 3

TRAJ_KEYS = ("traj_features",)
PAIR_KEYS = ("query_features", "query_rgb224", "uv", "z", "visible", "in_frame",
             "d_px", "d_min", "dist_m")
SCALAR_KEYS = ("seq_lens", "img_wh")


def render_at(rt, position, rotation_xyzw, sensor_types):
    """Place the agent, render, and return (observations, sensor world pose).

    The sensor pose comes back as a position plus a rotation MATRIX, so no
    quaternion component-ordering assumption enters the pipeline (see
    `labels.py`, which works in matrices for the same reason).
    """
    import habitat_sim
    import quaternion as npq

    st = habitat_sim.AgentState()
    st.position = np.asarray(position, np.float32)
    st.rotation = habitat_sim.utils.common.quat_from_coeffs(
        np.asarray(rotation_xyzw, np.float32))
    rt.sim.agents[0].set_state(st)
    rt.reset_camera_rotation(0)
    obs = rt.get_observations([0], sensor_types)[0]

    sstate = rt.sim.agents[0].get_state().sensor_states["color_sensor"]
    s_pos = np.asarray(sstate.position, np.float64)
    s_R = np.asarray(npq.as_rotation_matrix(sstate.rotation), np.float64)
    return obs, s_pos, s_R


def query_labels(rt, qpos, qrot, centres, conv, cp):
    """Render one query view and project the trajectory into it.

    Returns the query's feature, its 224x224 input square, its size, and the
    raw per-frame quantities.
    """
    from habitat_sim.sensor import SensorType

    rt.update_camera_params(0, cp.fov, cp.height, cp.aspect_ratio)
    obs, s_pos, s_R = render_at(rt, qpos, qrot, [SensorType.COLOR, SensorType.DEPTH])

    rgb = obs["color_sensor"][:, :, :3]
    H, W = rgb.shape[:2]
    depth = np.asarray(obs["depth_sensor"], np.float64).reshape(H, W)
    K = cam_mod.intrinsics(cp.fov, W, H)

    uv, z = lab_mod.project(centres, s_pos, s_R, K, conv)
    # Default rule from Stage 3 ("px"); the alternative is stored alongside so
    # the choice stays re-testable without re-rendering.
    in_frame, visible = lab_mod.occlusion_mask(uv, depth, z, window="px")
    dist_m = np.linalg.norm(centres - s_pos[None, :], axis=-1)

    ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
    vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
    d_px = depth[vi, ui]
    d_min = np.full(len(uv), np.inf)
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            d_min = np.minimum(d_min, depth[np.clip(vi + dv, 0, H - 1),
                                            np.clip(ui + du, 0, W - 1)])

    return {
        "feature": None, "rgb224": feat_mod.preprocess_rgb(rgb), "wh": (W, H),
        "uv": uv.astype(np.float32), "z": z.astype(np.float32),
        "visible": visible.astype(np.uint8), "in_frame": in_frame.astype(np.uint8),
        "d_px": d_px.astype(np.float32), "d_min": d_min.astype(np.float32),
        "dist_m": dist_m.astype(np.float32),
    }, rgb


def one_trajectory(rt, pf, plan, sources, rng, author_q, conv, extractor, device,
                   scene_id, n_q, query_mode="vicinity",
                   cross_max_angle=smp_mod.CROSS_MAX_ANGLE):
    """One reference trajectory plus `n_q` query views. None if sampling fails.

    `plan` is a `sampler.plan_trajectory` result. `sources` are the scene's OTHER
    plans -- that is where cross-trajectory queries come from.
    """
    from habitat_sim.sensor import SensorType

    poses, rots = plan["poses"], plan["rots"]
    tcp = plan["cam"]
    centres = poses + np.array([0.0, tcp.height, 0.0], np.float64)

    rt.update_camera_params(0, tcp.fov, tcp.height, tcp.aspect_ratio)
    traj_imgs = [render_at(rt, p, r, [SensorType.COLOR])[0]["color_sensor"][:, :, :3]
                 for p, r in zip(poses, rots)]

    queries, q_imgs = [], []
    n_fallback = 0
    for _ in range(n_q):
        qpos = qrot = qcam = None
        if query_mode == "cross":
            qpos, qrot, qcam = smp_mod.sample_cross_traj_pose(
                sources, poses, rng, cross_max_angle)
        if qpos is None:
            # Either vicinity mode, or a scene where no source frame came near
            # the reference. Falling back keeps every scene usable; the rate is
            # reported so a corpus that is mostly fallback cannot pass unnoticed.
            qpos, qrot = smp_mod.sample_query_pose(pf, poses, rng, author_q)
            qcam = cam_mod.sample_camera(rng)
            n_fallback += 1
        if qpos is None:
            continue
        q, rgb = query_labels(rt, qpos, qrot, centres, conv, qcam)
        queries.append(q)
        q_imgs.append(rgb)
    if not queries:
        return None

    # One extractor call per trajectory: the trajectory frames are shared by all
    # its queries, and re-encoding them per query would multiply the DINOv3 cost
    # by n_q for no gain.
    feats = feat_mod.extract(list(traj_imgs) + q_imgs, extractor, device)
    s_i = len(poses)
    for j, q in enumerate(queries):
        q["feature"] = feats[s_i + j].astype(np.float16)

    return {"traj_features": feats[:s_i].astype(np.float16), "seq_len": s_i,
            "queries": queries, "scene": scene_id, "n_fallback": n_fallback,
            "cam": {"traj": tcp.as_dict()}}


def write_shard(path: str, buf: dict, meta: dict) -> None:
    """Flatten the buffer into the on-disk layout and save it.

    Three offset arrays, each doing one job:
      traj_offsets   where trajectory i's frames start in `traj_features`
      query_offsets  where trajectory i's queries start in `query_features`
      pair_offsets   where pair p's label block starts in `uv`/`z`/...

    A pair is (trajectory, query); its label block is a copy of its
    trajectory's frames, projected into that query's camera. With Q=1 all three
    collapse to the same thing, which is what makes the Q=1 case still readable.
    """
    seq_lens = np.asarray(buf["seq_lens"], np.int32)
    counts = np.asarray(buf["counts"], np.int32)        # [N], queries per trajectory
    P = int(counts.sum())
    if P != len(buf["query_features"]):
        raise ValueError(f"{P} query slots promised by counts but "
                         f"{len(buf['query_features'])} present")

    traj_offsets = np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.int64)
    query_offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    pair_offsets = [0]
    for i, s_i in enumerate(seq_lens):
        for _ in range(int(counts[i])):
            pair_offsets.append(pair_offsets[-1] + int(s_i))
    pair_offsets = np.asarray(pair_offsets, np.int64)

    np.savez(
        path,
        traj_features=np.concatenate(buf["traj_features"]),
        traj_offsets=traj_offsets,
        seq_lens=seq_lens,
        query_features=np.stack(buf["query_features"]),
        query_rgb224=np.stack(buf["query_rgb224"]),
        query_offsets=query_offsets,
        traj_query_counts=counts,
        pair_offsets=pair_offsets,
        uv=np.concatenate(buf["uv"]),
        z=np.concatenate(buf["z"]),
        visible=np.concatenate(buf["visible"]),
        in_frame=np.concatenate(buf["in_frame"]),
        d_px=np.concatenate(buf["d_px"]),
        d_min=np.concatenate(buf["d_min"]),
        dist_m=np.concatenate(buf["dist_m"]),
        img_wh=np.asarray(buf["img_wh"], np.int32),
        meta=np.asarray(json.dumps(meta)),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hm3d",
                    choices=["hm3d", "gibson", "hssd", "ai2thor"])
    ap.add_argument("--scenes", type=int, default=300, help="how many scenes to draw from")
    ap.add_argument("--scene-offset", type=int, default=0,
                    help="skip this many scenes before taking --scenes of them. "
                         "Scene ids are index-prefixed and discovery order is "
                         "stable, so the training run's `--scenes 300` used "
                         "exactly 00000..00299; a held-out set is the same "
                         "command with --scene-offset 300. Without this there "
                         "is no way to generate data the model has not seen, "
                         "and any 'ours vs the authors' number taken on "
                         "training scenes is meaningless for our checkpoint.")
    ap.add_argument("--traj-per-scene", type=int, default=7)
    ap.add_argument("--query-per-traj", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=150,
                    help="trajectories per output file (~1.2 GB at Q=8)")
    ap.add_argument("--shard-base", type=int, default=0,
                    help="first shard number. Every invocation otherwise starts "
                         "at shard_0000 and overwrites, so a corpus drawn from "
                         "several datasets has to generate into separate "
                         "directories and be renumbered afterwards. A base lets "
                         "them write into ONE directory instead; leaving it at 0 "
                         "reproduces the old behaviour exactly")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--query-mode", default="vicinity",
                    choices=["vicinity", "cross"],
                    help="vicinity = the paper's SIMULATION rule (a random pose "
                         "near the trajectory, heading aimed at it); cross = its "
                         "REAL-WORLD rule transplanted into Habitat (the query is "
                         "a frame of ANOTHER trajectory in the same scene, taking "
                         "that frame's heading and camera). cross is an extension "
                         "beyond the paper's simulated half, not a reproduction "
                         "of it -- see the module docstring")
    ap.add_argument("--cross-max-angle", type=float,
                    default=smp_mod.CROSS_MAX_ANGLE,
                    help="cross mode: how many degrees off the source frame's "
                         "heading the reference may sit, horizontally")
    ap.add_argument("--qa", type=int, default=0,
                    help="write this many QA overlays of the generated geometry")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from nav_eval.config import load_config
    from nav_eval.habitat import discover_scenes, HabitatRuntime

    # `~` is a shell convention, not a filesystem one: Python would happily
    # create a directory literally named "~" and write the shard inside it.
    a.out_dir = os.path.abspath(os.path.expanduser(a.out_dir))
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    conv = lab_mod.convention_matrix()
    print(f"[gen] convention={lab_mod.DEFAULT_CONVENTION} seed={a.seed} "
          f"Q={a.query_per_traj} shard_size={a.shard_size} "
          f"query_mode={a.query_mode}", flush=True)

    cfg = load_config(f"nav_eval/configs/datasets/{a.dataset}.yaml")
    for sd in cfg.simulator.scene_datasets:
        sd.data_path = SCENES_ROOT
    scenes = discover_scenes(cfg.simulator.scene_datasets)
    if not scenes:
        raise SystemExit("no scenes discovered -- check --dataset and the scene root")
    n_all = len(scenes)
    scenes = scenes[a.scene_offset:a.scene_offset + a.scenes]
    if not scenes:
        raise SystemExit(f"--scene-offset {a.scene_offset} leaves no scenes "
                         f"(only {n_all} discovered)")
    # Print the window, not just the count: which scenes went in is the one
    # thing that decides whether this shard is training data or a holdout, and
    # it is unrecoverable from the shard afterwards if stated only as a count.
    print(f"[gen] scenes {a.scene_offset}..{a.scene_offset + len(scenes) - 1} "
          f"of {n_all}; first = {scenes[0]['scene_id']}", flush=True)

    author_q = smp_mod.load_author_rotations()
    extractor = feat_mod.build_extractor(a.device)
    print(f"[gen] DINOv3 ViT-B/16 loaded; {len(author_q)} rotation quaternions", flush=True)

    qa_dir = os.path.join(a.out_dir, "qa")
    if a.qa:
        os.makedirs(qa_dir, exist_ok=True)

    buf: dict[str, list] = {k: [] for k in TRAJ_KEYS + PAIR_KEYS + SCALAR_KEYS}
    buf["counts"] = []
    cams: list = []
    n_traj = n_skip = n_shard = n_fallback = 0
    n_want = n_short = 0
    # Scenes that never got as far as planning. Counted SEPARATELY from n_short
    # because they are a different failure with a different fix: n_short is the
    # sampler missing its window (retry harder), this is the asset not loading
    # (exclude the scene). Measured on HSSD: 1 of the first 8 scenes failed with
    # a truncated object .glb, which is ~12% of scenes if it holds.
    n_scene_blocked = 0
    vis_all: list[float] = []
    t0 = time.time()

    def flush() -> None:
        nonlocal buf, cams, n_shard
        if not buf["seq_lens"]:
            return
        path = os.path.join(a.out_dir, f"shard_{a.shard_base + n_shard:04d}.npz")
        meta = {"dataset": a.dataset, "seed": a.seed,
                "query_mode": a.query_mode,
                "cross_max_angle": a.cross_max_angle,
                "convention": lab_mod.DEFAULT_CONVENTION,
                "occlusion_window": "px", "dist_norm": "visible",
                "n_traj": len(buf["seq_lens"]),
                "n_pairs": len(buf["query_features"]),
                "n_frames": int(sum(buf["seq_lens"])),
                "query_per_traj": a.query_per_traj,
                "feature_dim": feat_mod.FEATURE_DIM, "patch_grid": feat_mod.PATCH_GRID,
                "cameras": cams,
                "note": "labels are RAW and indexed by PAIR; see pair_offsets"}
        write_shard(path, buf, meta)
        size = os.path.getsize(path) / 1e9
        print(f"[gen] wrote {path}  ({len(buf['seq_lens'])} traj, "
              f"{len(buf['query_features'])} pairs, {size:.2f} GB)", flush=True)
        n_shard += 1
        buf = {k: [] for k in TRAJ_KEYS + PAIR_KEYS + SCALAR_KEYS}
        buf["counts"] = []
        cams = []

    for si, info in enumerate(scenes):
        ts = time.time()
        rt = HabitatRuntime(cfg.simulator)
        if not rt.initialize(info["scene_path"], info["scene_dataset_config"],
                             info["needs_lighting"]):
            # COUNT IT. This scene is about to owe traj_per_scene trajectories it
            # will never produce, and because it returns before `n_want += wanted`
            # it would drop out of BOTH sides of the final ratio -- the report
            # would print 100.0% of request while the corpus was short by 50
            # trajectories per blocked scene. Observed for real: HSSD 102344094
            # fails on a truncated object .glb (29,572 B on disk, 458,536 B
            # declared), 1 of the first 8 scenes probed.
            print(f"[gen] scene failed to load: {info['scene_id']}", flush=True)
            n_scene_blocked += 1
            n_want += a.traj_per_scene
            n_short += a.traj_per_scene
            continue
        if not rt.load_navmesh():
            print(f"[gen] navmesh failed: {info['scene_id']}", flush=True)
            rt.close()
            n_scene_blocked += 1
            n_want += a.traj_per_scene
            n_short += a.traj_per_scene
            continue

        pf = rt.sim.pathfinder

        # Plan every trajectory in the scene BEFORE rendering any of them: a
        # cross-trajectory query is drawn from the other trajectories, so they
        # have to exist first -- and planning renders nothing, so it is cheap.
        #
        # RETRY RATHER THAN CALL EXACTLY traj_per_scene TIMES. `sample_trajectory`
        # returns None after 40 random start/goal pairs fail to yield a 4-40 m
        # path on one floor (sampler.py:131-144), and a None used to be dropped
        # WITHOUT counting as a skip -- so a scene that could only yield 35 of 50
        # requested trajectories shortened the corpus in silence. That matters
        # more here than anywhere else: the corpus SIZE is the capacity claim
        # this run exists to establish, and a 30% shortfall would leave it
        # looking complete while being 30% off. `plan_trajectory` renders
        # nothing, so extra attempts cost navmesh queries and no GPU time.
        wanted = a.traj_per_scene
        plans = []
        for _ in range(wanted * PLAN_ATTEMPTS):
            if len(plans) >= wanted:
                break
            p = smp_mod.plan_trajectory(pf, rng, author_q)
            if p is not None:
                plans.append(p)
        n_want += wanted
        if len(plans) < wanted:
            n_short += wanted - len(plans)
            print(f"[gen] scene {info['scene_id'][:28]}: only {len(plans)}/{wanted} "
                  f"trajectories after {wanted * PLAN_ATTEMPTS} attempts", flush=True)

        for i, plan in enumerate(plans):
            try:
                s = one_trajectory(rt, pf, plan, plans[:i] + plans[i + 1:], rng,
                                   author_q, conv, extractor, a.device,
                                   info["scene_id"], a.query_per_traj, a.query_mode,
                                   a.cross_max_angle)
            except Exception as e:             # one bad pose must not end the run
                n_skip += 1
                print(f"[gen] sample skipped: {type(e).__name__}: {e}", flush=True)
                continue
            if s is None:
                n_skip += 1
                continue

            buf["traj_features"].append(s["traj_features"])
            buf["seq_lens"].append(s["seq_len"])
            for q in s["queries"]:
                buf["query_features"].append(q["feature"])
                buf["query_rgb224"].append(q["rgb224"])
                buf["img_wh"].append(q["wh"])
                for k in ("uv", "z", "visible", "in_frame", "d_px", "d_min", "dist_m"):
                    buf[k].append(q[k])
                vis_all.append(float(q["visible"].mean()))
            buf["counts"].append(len(s["queries"]))
            cams.append({"scene": s["scene"], "traj": s["cam"]["traj"],
                         "n_queries": len(s["queries"]),
                         "fallback": s["n_fallback"]})
            n_fallback += s["n_fallback"]
            n_traj += 1

            if a.qa and n_traj <= a.qa:
                _write_qa(s, os.path.join(qa_dir, f"gen_{n_traj:03d}.png"))

            if n_traj % 25 == 0:
                print(f"[gen] {n_traj} traj, {n_skip} skipped, {time.time()-t0:.0f}s, "
                      f"vis={np.mean(vis_all[-200:]):.2f}", flush=True)
            if len(buf["seq_lens"]) >= a.shard_size:
                flush()

        # NOT flushed per scene: at 7 trajectories a scene that would emit a
        # 300-file shard set of 7-trajectory files and defeat --shard-size
        # entirely. A trajectory is self-contained, so straddling is harmless.
        rt.close()
        print(f"[gen] scene {si+1}/{len(scenes)} {info['scene_id'][:28]} "
              f"done in {time.time()-ts:.0f}s  (total {n_traj} traj, "
              f"{time.time()-t0:.0f}s)", flush=True)

    flush()
    if not n_traj:
        raise SystemExit("no samples generated -- nothing written")
    print(f"\n[gen] {n_traj} trajectories, {n_skip} skipped, {n_shard} shards, "
          f"{time.time()-t0:.0f}s total")
    if n_scene_blocked:
        print(f"[gen] {n_scene_blocked} of {len(scenes)} scenes never produced "
              f"anything (failed to load or to build a navmesh) -- check the "
              f".glb assets; scripts/check_glb_integrity.py names the truncated "
              f"ones")
    # The one line that ties the corpus to the capacity claim. Without it a
    # shortfall is only visible by comparing this total against
    # scenes x traj_per_scene by hand, days later, on a run that took 7 hours.
    # n_want now includes scenes that never loaded, so a blocked scene shows up
    # here as a shortfall instead of dropping out of the ratio.
    print(f"[gen] wanted {n_want} planned trajectories, got {n_traj} "
          f"({n_traj / max(1, n_want) * 100:.1f}% of request, "
          f"{n_short} short: {n_scene_blocked} scenes blocked, "
          f"{n_short - a.traj_per_scene * n_scene_blocked} sampled short)")
    if n_short > 0.02 * max(1, n_want):
        print(f"[gen] WARNING: {n_short} trajectories short of the request -- "
              f"the corpus is smaller than the capacity target. Raise the scene "
              f"count or lower --traj-per-scene to match what the scenes yield.")
    n_pairs = len(vis_all)
    print(f"[gen] overall per-query visible fraction {float(np.mean(vis_all)):.3f}  "
          f"empty pairs {sum(v == 0.0 for v in vis_all)}/{n_pairs}")
    if a.query_mode == "cross":
        # A corpus that is mostly fallback is a vicinity corpus wearing a cross
        # label, and would silently invalidate any comparison against one.
        print(f"[gen] query_mode=cross: {n_fallback}/{n_pairs} queries fell back to "
              f"the vicinity rule ({n_fallback / max(1, n_pairs) * 100:.1f}%)")


def _write_qa(s: dict, path: str) -> None:
    """Draw the first query's geometry on the 224 square the backbone sees.

    The stored pixel coords are in the ORIGINAL render rectangle, so plot the
    raw pixels and every point lands in the wrong place on any non-square
    aspect. Both the label normalisation and the backbone's resize squash the
    full rectangle onto the full square, so the two cancel: a plain linear
    rescale is exactly the model's own frame.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = s["queries"][0]
    rgb = q["rgb224"]
    gh, gw = rgb.shape[:2]
    W, H = q["wh"]
    x = q["uv"][:, 0] / (W - 1) * (gw - 1)
    y = q["uv"][:, 1] / (H - 1) * (gh - 1)
    vis = q["visible"].astype(bool)
    inf = q["in_frame"].astype(bool)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(rgb)
    for mask, col, lbl in ((inf & ~vis, "#B64342", "occluded"),
                           (~inf, "#9E9E9E", "out of frame"),
                           (vis, "#2E7D8F", "visible")):
        if mask.any():
            ax.scatter(x[mask], y[mask], s=45, c=col, edgecolors="white",
                       linewidths=0.7, label=f"{lbl} ({mask.sum()})")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"{s['scene'][:28]}  S={s['seq_len']} Q={len(s['queries'])}\n"
                 f"query 0 visible {int(vis.sum())}/{len(vis)}", fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
