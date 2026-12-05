"""Real-data shard generation: LILocBench -> the same shard format as the simulator.

The output is deliberately BYTE-FOR-BYTE THE SAME LAYOUT as
`datagen.generate`. `write_shard` is imported rather than reimplemented, so the
format is not duplicated and cannot drift, and `ShardSet` -- which has no notion
of where a shard came from -- reads both. That means real shards and simulated
shards can be mixed into one training run without touching a single line
downstream.

THE ONE THING THAT DIFFERS FROM THE SIMULATOR IS THE CONVENTION MATRIX.
`labels._CANDIDATES` is the simulator's table: it starts at `opengl`, because
Habitat's sensor frame is OpenGL-style and has to be flipped. LILocBench hands
over a ROS optical frame directly (x right, y down, z forward), which is already
the basis the projection wants, so the correct answer here is the identity -- and
`identity` is not in that table. R2 measured it rather than arguing it: identity
scores 0.959 on in-frame fraction, `opengl` scores 0.033, and every other
candidate scores 0.000.

`labels.py` is NOT modified to add it. That module is the simulator path and was
validated against the authors' checkpoint in Stage 3; the convention is already a
parameter of every function that needs it, so the real branch simply passes its
own. Changing a validated baseline to accommodate a new branch is how a
baseline stops meaning anything.

ALL ORDERED PAIRS, NOT ONE. The paper's real-world rule is a reference
trajectory and a query image drawn "from different trajectories within the same
environment" -- so the unit of data is a PAIR OF TRAVERSALS, and every ordered
pair of the sequences on disk is a legitimate sample of that rule. This used to
run one hard-coded pair (`dynamics_0` -> `lt_changes_0`), which is 1 of the 20
that five sequences admit. Twenty is not twenty times the data -- the reference
walk is shared by the four pairs that use it -- but it is the difference between
exercising the rule and exemplifying it.

    PYTHONPATH=. python -m lotis_train.datagen.real.generate_real \
        --traj 50 --query-per-traj 8 --out-dir ~/lotis_data/feats_real
    # or one pair, as before:
    PYTHONPATH=. python -m lotis_train.datagen.real.generate_real \
        --ref-seq dynamics_0 --query-seq lt_changes_0

SHARD NUMBERING. Shards are named from `--shard-base` (default 9000) so that a
corpus root can hold simulated shards (0, 1, 2, ...) and real ones side by side
without a collision, and so that a shard's origin is legible from its name alone.
`ShardSet` globs `root/shard_*.npz` and does not care about the numbering.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .. import features as feat_mod
from .. import labels as lab_mod
from ..generate import write_shard
from . import frames as fr
from . import liloc
from . import sample as smp

# The real branch's own convention. See the module docstring.
CONVENTION = "identity"
A_REAL = np.eye(3)

TRAJ_KEYS = ("traj_features",)
PAIR_KEYS = ("query_features", "query_rgb224", "uv", "z", "visible", "in_frame",
             "d_px", "d_min", "dist_m")
SCALAR_KEYS = ("seq_lens", "img_wh")

DEFAULT_OUT_DIR = "/home/weicong/lotis_data/feats_real"
DEFAULT_SHARD_BASE = 9000

# How many consecutive samples a pair may fail to produce before it is abandoned.
# `pick_cross_query` returns None when two traversals share no usable geometry,
# and the sampler returns None when a traversal has no stretch long enough. Both
# are per-pair conditions, so without this a pair that can never yield would spin
# forever instead of being reported.
PAIR_STALL_LIMIT = 60


def query_labels_real(rig: liloc.Rig, cam: str, q_idx: int,
                      ref_centres: np.ndarray) -> tuple[dict, np.ndarray]:
    """Render one real query view and project the reference trajectory into it.

    Mirror of `generate.query_labels`, with the three substitutions the real
    pipeline needs: the image is undistorted, the depth is reprojected into the
    colour frame, and the convention is the identity.
    """
    c = rig.cam[cam]
    ts_c = rig.stamps(cam, "color")[q_idx]
    ts_d_all = rig.stamps(cam, "depth")
    ts_d = float(ts_d_all[liloc.nearest_index(ts_d_all, np.asarray([ts_c]))[0]])

    rgb = fr.open_color(rig, cam, ts_c)                    # undistorted
    depth = fr.query_depth(rig, cam, ts_c, ts_d)           # in COLOUR-frame z
    H, W = depth.shape
    K = c["K_color"]

    T = rig.poses(cam)[q_idx]
    qpos, qR = T[:3, 3], T[:3, :3]

    uv, z = lab_mod.project(ref_centres, qpos, qR, K, A_REAL)
    in_frame, visible = lab_mod.occlusion_mask(uv, depth, z, window="px")
    dist_m = np.linalg.norm(ref_centres - qpos[None, :], axis=-1)

    ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
    vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
    d_px = depth[vi, ui]
    d_min = np.full(len(uv), np.inf)
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            d_min = np.minimum(d_min, depth[np.clip(vi + dv, 0, H - 1),
                                            np.clip(ui + du, 0, W - 1)])

    return {
        "feature": None, "rgb224": feat_mod.preprocess_rgb(rgb),
        # (W, H) -- WIDTH first, matching generate.query_labels and validate.py.
        "wh": (W, H),
        "uv": uv.astype(np.float32), "z": z.astype(np.float32),
        "visible": visible.astype(np.uint8), "in_frame": in_frame.astype(np.uint8),
        "d_px": d_px.astype(np.float32), "d_min": d_min.astype(np.float32),
        "dist_m": dist_m.astype(np.float32),
    }, rgb


def one_trajectory_real(ref: liloc.Rig, qry: liloc.Rig, cam: str,
                        ref_idx: np.ndarray, rng: np.random.Generator,
                        extractor, device, n_q: int):
    """One reference trajectory from `ref` and `n_q` query views from `qry`.

    Returns None if this pair of traversals cannot supply a query -- better to
    skip a sample than to substitute a same-traversal one, which would quietly
    turn a cross-traversal corpus into a degenerate one.
    """
    ts_ref = ref.stamps(cam, "color")
    ref_centres = ref.centres(cam)[ref_idx]
    ref_imgs = [fr.open_color(ref, cam, ts_ref[i]) for i in ref_idx]

    q_centres = qry.centres(cam)
    q_poses = qry.poses(cam)

    queries, q_imgs = [], []
    for _ in range(n_q):
        j = smp.pick_cross_query(q_centres, q_poses, ref_centres, rng)
        if j is None:
            continue
        q, rgb = query_labels_real(qry, cam, j, ref_centres)
        queries.append(q)
        q_imgs.append(rgb)
    if not queries:
        return None

    # One extractor call for the whole sample: the trajectory frames are shared
    # by all its queries.
    feats = feat_mod.extract(list(ref_imgs) + q_imgs, extractor, device)
    s_i = len(ref_idx)
    for j, q in enumerate(queries):
        q["feature"] = feats[s_i + j].astype(np.float16)

    return {"traj_features": feats[:s_i].astype(np.float16), "seq_len": s_i,
            "queries": queries, "scene": ref.name, "n_fallback": 0,
            "cam": {"traj": {"camera": cam, "source": "lilocbench",
                             "K": ref.cam[cam]["K_color"].tolist()}}}


def _write_qa(s: dict, path: str) -> None:
    """The same overlay as the simulator's, on the real image."""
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
    ax.set_title(f"{s['scene']}  S={s['seq_len']} Q={len(s['queries'])}\n"
                 f"query 0 visible {int(vis.sum())}/{len(vis)}", fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# which sequences, and which pairs of them
# ---------------------------------------------------------------------------

def sequence_names(root: str, cam: str) -> list[str]:
    """Sequences that have BOTH ground truth and images for `cam`.

    `liloc.discover` only checks for `gt_poses.txt`. The images arrive in a
    separate per-sequence archive, so a sequence can legitimately have poses and
    no pictures -- `lt_changes_dynamics_0`, `static_0` and `mapping` did exactly
    that for a while. Pairing against one would fail at the first frame read,
    so the filter is here rather than in an exception handler.
    """
    out = []
    for d in liloc.discover(root):
        if os.path.isdir(os.path.join(d, cam, "color", "images")):
            out.append(os.path.basename(d))
    return sorted(out)


def ordered_pairs(seqs: list[str]) -> list[tuple[str, str]]:
    """Every (reference, query) pair of DISTINCT traversals. n*(n-1) of them."""
    return [(a, b) for a in seqs for b in seqs if a != b]


class RigPool:
    """Rigs built on first use and kept. Building one parses the whole GT file,
    so a 20-pair run would otherwise re-read each sequence eight times."""

    def __init__(self, root: str):
        self.root = root
        self._r: dict[str, liloc.Rig] = {}

    def get(self, name: str) -> liloc.Rig:
        if name not in self._r:
            self._r[name] = liloc.Rig(os.path.join(self.root, name))
        return self._r[name]


def resolve_pairs(a, root: str, cam: str) -> list[tuple[str, str]]:
    """Turn the CLI into an explicit list of (ref, query) sequence names."""
    have = sequence_names(root, cam)
    if not have:
        raise SystemExit(f"no sequence under {root} has both gt_poses.txt and "
                         f"{cam}/color/images -- nothing to pair")

    if bool(a.ref_seq) != bool(a.query_seq):
        raise SystemExit("give both --ref-seq and --query-seq, or neither "
                         "(neither = every ordered pair of the sequences present)")
    if a.ref_seq and a.query_seq:
        if a.ref_seq == a.query_seq:
            raise SystemExit("--ref-seq and --query-seq must differ: pairing a "
                             "traversal with itself is not the paper's rule")
        missing = [s for s in (a.ref_seq, a.query_seq) if s not in have]
        if missing:
            raise SystemExit(f"sequence(s) {missing} unusable; available: {have}")
        return [(a.ref_seq, a.query_seq)]

    if a.seqs.strip().lower() == "auto":
        seqs = have
    else:
        seqs = [s.strip() for s in a.seqs.split(",") if s.strip()]
        missing = [s for s in seqs if s not in have]
        if missing:
            raise SystemExit(f"--seqs names {missing}, which have no images; "
                             f"available: {have}")
    pairs = ordered_pairs(seqs)
    if not pairs:
        raise SystemExit(f"need at least two sequences to form a pair; got {seqs}")
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=liloc.DEFAULT_ROOT)
    ap.add_argument("--ref-seq", default=None,
                    help="traversal the REFERENCE trajectory comes from; with "
                         "--query-seq, runs that single pair")
    ap.add_argument("--query-seq", default=None,
                    help="a DIFFERENT traversal; the query frames come from here")
    ap.add_argument("--seqs", default="auto",
                    help="comma-separated sequences to pair up, or 'auto' for "
                         "every sequence that has images. Ignored when "
                         "--ref-seq/--query-seq are given")
    ap.add_argument("--cam", default=liloc.FRONT, choices=list(liloc.CAMERAS))
    ap.add_argument("--traj", type=int, default=50,
                    help="reference trajectories PER PAIR (a 5-sequence set has "
                         "20 pairs, so --traj 50 is 1000 trajectory slots)")
    ap.add_argument("--query-per-traj", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=150,
                    help="trajectories per output file, as in the simulator")
    ap.add_argument("--shard-base", type=int, default=DEFAULT_SHARD_BASE,
                    help="first shard number; the default leaves 0..8999 to the "
                         "simulator so both can share one corpus root")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--qa", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    a.out_dir = os.path.abspath(os.path.expanduser(a.out_dir))
    a.root = os.path.abspath(os.path.expanduser(a.root))
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "npy"), exist_ok=True)
    rng = np.random.default_rng(a.seed)

    pairs = resolve_pairs(a, a.root, a.cam)
    print(f"[real] root={a.root}", flush=True)
    print(f"[real] {len(pairs)} ordered pair(s), {a.traj} trajectories each "
          f"= {len(pairs) * a.traj} trajectory slots", flush=True)
    for r, q in pairs:
        print(f"[real]    {r} -> {q}", flush=True)
    print(f"[real] convention={CONVENTION} (A = I); query_mode=cross-traversal",
          flush=True)

    pool = RigPool(a.root)
    for r, q in pairs:                            # fail before rendering, not during
        pool.get(r), pool.get(q)

    off = np.abs(pool.get(pairs[0][1]).gt_offset(a.cam))
    print(f"[real] query association offset ({pairs[0][1]}): median "
          f"{np.median(off)*1e3:.2f} ms, max {off.max()*1e3:.2f} ms", flush=True)

    extractor = feat_mod.build_extractor(a.device)
    print("[real] DINOv3 ViT-B/16 loaded", flush=True)

    qa_dir = os.path.join(a.out_dir, "qa")
    if a.qa:
        os.makedirs(qa_dir, exist_ok=True)

    buf: dict[str, list] = {k: [] for k in TRAJ_KEYS + PAIR_KEYS + SCALAR_KEYS}
    buf["counts"] = []
    cams: list = []
    shard_pairs: list[list[str]] = []
    n_traj = n_skip = n_shard = 0
    vis_all: list[float] = []
    per_pair: dict[str, dict] = {}
    t0 = time.time()

    def flush() -> None:
        nonlocal buf, cams, shard_pairs, n_shard
        if not buf["seq_lens"]:
            return
        path = os.path.join(a.out_dir, f"shard_{a.shard_base + n_shard:04d}.npz")
        meta = {"dataset": "lilocbench", "seed": a.seed, "query_mode": "cross",
                "convention": CONVENTION, "occlusion_window": "px",
                "dist_norm": "visible", "camera": a.cam,
                # Every pair that contributed at least one trajectory to THIS
                # shard, in order. A shard straddles pairs whenever --shard-size
                # is not a multiple of --traj, which is the normal case.
                "pairs": shard_pairs,
                "n_traj": len(buf["seq_lens"]),
                "n_pairs": len(buf["query_features"]),
                "n_frames": int(sum(buf["seq_lens"])),
                "query_per_traj": a.query_per_traj,
                "feature_dim": feat_mod.FEATURE_DIM,
                "patch_grid": feat_mod.PATCH_GRID,
                "cameras": cams,
                "depth": "reprojected depth->colour, z-buffer, mm, sentinel 0 -> inf",
                "colour": "undistorted (plumb_bob) before feature extraction",
                "note": "labels are RAW and indexed by PAIR; see pair_offsets"}
        write_shard(path, buf, meta)
        print(f"[real] wrote {os.path.basename(path)}  "
              f"({len(buf['seq_lens'])} traj, {len(buf['query_features'])} pairs, "
              f"{os.path.getsize(path)/1e6:.1f} MB)", flush=True)
        n_shard += 1
        buf = {k: [] for k in TRAJ_KEYS + PAIR_KEYS + SCALAR_KEYS}
        buf["counts"] = []
        cams = []
        shard_pairs = []

    for pi, (ref_name, qry_name) in enumerate(pairs):
        ref, qry = pool.get(ref_name), pool.get(qry_name)
        made = stall = 0
        tp = time.time()

        # Per PAIR, not per run: a pair that cannot yield must not consume the
        # budget of the twelve that follow it.
        while made < a.traj:
            idx = smp.sample_trajectory_frames(ref.centres(a.cam), rng)
            if idx is None:
                # This traversal has no stretch in the 4-40 m window. Structural,
                # so abandoning the pair is right -- but it is the REFERENCE that
                # is short, and the same reference serves the other three pairs.
                print(f"[real] {ref_name} has no usable stretch left; "
                      f"ending this pair at {made}", flush=True)
                break
            try:
                s = one_trajectory_real(ref, qry, a.cam, idx, rng, extractor,
                                        a.device, a.query_per_traj)
            except Exception as e:             # one bad frame must not end the run
                n_skip += 1
                stall += 1
                print(f"[real] sample skipped: {type(e).__name__}: {e}", flush=True)
                if stall > 20:
                    print(f"[real] {ref_name} -> {qry_name} failed 20 times; "
                          f"moving on", flush=True)
                    break
                continue
            if s is None:
                n_skip += 1
                stall += 1
                if stall >= PAIR_STALL_LIMIT:
                    print(f"[real] {ref_name} -> {qry_name}: no cross-traversal "
                          f"query found in {stall} tries ({made} made); "
                          f"abandoning this pair", flush=True)
                    break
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
            cams.append({"scene": s["scene"], "ref_seq": ref_name,
                         "query_seq": qry_name, "traj": s["cam"]["traj"],
                         "n_queries": len(s["queries"]), "fallback": 0})
            # Appended HERE, with the trajectory it describes: `flush` clears
            # this list, so recording it after the pair's loop would attribute
            # a shard's trajectories to whatever pairs came after it.
            shard_pairs.append([ref_name, qry_name])
            n_traj += 1
            made += 1
            stall = 0

            if a.qa and n_traj <= a.qa:
                _write_qa(s, os.path.join(qa_dir, f"real_{n_traj:03d}.png"))
            if made % 10 == 0 or made == a.traj:
                print(f"[real]   {ref_name}->{qry_name} {made}/{a.traj}  "
                      f"S={s['seq_len']} Q={len(s['queries'])}  "
                      f"vis={np.mean(vis_all[-8:]):.3f}  {time.time()-t0:.0f}s",
                      flush=True)
            if len(buf["seq_lens"]) >= a.shard_size:
                flush()

        per_pair[f"{ref_name}->{qry_name}"] = {
            "traj": made, "seconds": round(time.time() - tp, 1)}
        print(f"[real] pair {pi+1}/{len(pairs)} {ref_name} -> {qry_name}: "
              f"{made}/{a.traj} traj in {time.time()-tp:.0f}s "
              f"(total {n_traj}, {time.time()-t0:.0f}s)", flush=True)

    flush()
    if not n_traj:
        raise SystemExit("no samples generated -- nothing written")

    n_empty = sum(1 for v in per_pair.values() if not v["traj"])
    summary = {"dataset": "lilocbench", "seed": a.seed, "query_mode": "cross",
               "camera": a.cam, "convention": CONVENTION,
               "root": a.root, "out_dir": a.out_dir,
               "n_pairs_requested": len(pairs), "n_pairs_yielded": len(pairs) - n_empty,
               "traj_per_pair": a.traj, "query_per_traj": a.query_per_traj,
               "shard_base": a.shard_base, "n_shards": n_shard,
               "n_traj": n_traj, "n_skipped": n_skip,
               "per_pair": per_pair}
    with open(os.path.join(a.out_dir, "real_run.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[real] {n_traj} trajectories over {n_shard} shards "
          f"(shard_{a.shard_base:04d}..shard_{a.shard_base+n_shard-1:04d}), "
          f"{n_skip} skipped, {time.time()-t0:.0f}s")
    print(f"[real] {len(pairs)-n_empty}/{len(pairs)} pairs yielded data"
          + (f"; empty: {[k for k,v in per_pair.items() if not v['traj']]}"
             if n_empty else ""))
    print(f"[real] per-query visible fraction {float(np.mean(vis_all)):.3f}  "
          f"empty pairs {sum(v == 0.0 for v in vis_all)}/{len(vis_all)}")
    print(f"[real] simulator corpus for comparison: ~0.33 visible")
    print(f"[real] wrote {os.path.join(a.out_dir, 'real_run.json')}")


if __name__ == "__main__":
    main()
