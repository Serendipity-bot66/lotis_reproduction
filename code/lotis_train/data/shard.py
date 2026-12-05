"""The real training corpus: sharded feature files, memory-mapped.

WHY `.npy` AND NOT `.npz`. `np.load` on an `.npz` reads the whole archive into
RAM; there is no way to mmap into a zip. The corpus is ~18 GB, so a random
training sampler over `.npz` shards would either hold the lot resident or
re-read a 1.2 GB archive every time it reached for a different shard. Storing
one `.npy` per array lets `mmap_mode="r"` page in exactly the frames a batch
touches, and the loader's resident set stays at whatever the batch is.

`convert_npz` exists so shards written before this layout can be adopted without
re-rendering them -- the bytes are identical, only the container changes.

WHY THE NORMALISATION LIVES HERE. Shards store `dist_m` in metres and the
visibility flag, both raw. The training target is `dist_m / max(dist_m[visible])`
-- what Stage 3 found the released model was trained on -- and computing it in
the loader rather than at generation time means the choice stays a one-line
change instead of a re-render.
"""
from __future__ import annotations

import json
import os

import numpy as np

# Training needs the features and the labels; `query_rgb224`, `d_px` and `d_min`
# exist for calibration and visual QA and are deliberately not loaded here.
NEEDED = ("traj_features", "traj_offsets", "seq_lens", "query_features",
          "query_offsets", "pair_offsets", "uv", "visible", "dist_m", "img_wh")


def _stamp_path(out_dir: str) -> str:
    return os.path.join(out_dir, "source.json")


def _is_current(npz_path: str, out_dir: str) -> bool:
    """True when `out_dir` was fully written from this exact `.npz`.

    WHY THIS EXISTS. `ShardSet` globs `root/shard*` for DIRECTORIES and only
    falls back to `.npz` when it finds none -- but `convert_npz` writes to
    `root/npy/shard_XXXX`, which that glob never matches. So every single
    startup re-converted the whole corpus into a directory it had already
    filled. Measured at 86.9 s over 37 shards, paid on every run and on every
    resume, for output that was already on disk byte-for-byte.

    The stamp is written last and records the source's size and mtime, so a
    shard that is re-rendered invalidates its own cache instead of being
    served stale. `keys` is checked against the filesystem as well, because a
    crash midway leaves the stamp absent (it is the last thing written) but a
    truncated directory behind -- and a directory that is missing an array
    must be rebuilt, not adopted.
    """
    stamp = _stamp_path(out_dir)
    if not os.path.exists(stamp):
        return False
    try:
        prev = json.load(open(stamp))
    except (OSError, ValueError):
        return False
    st = os.stat(npz_path)
    if prev.get("size") != st.st_size or prev.get("mtime") != st.st_mtime:
        return False
    return all(os.path.exists(os.path.join(out_dir, f"{k}.npy"))
               or os.path.exists(os.path.join(out_dir, f"{k}.json"))
               for k in prev.get("keys", ()))


def convert_npz(npz_path: str, out_dir: str, force: bool = False) -> str:
    """Adopt an `.npz` shard into the mmap-able layout. Returns `out_dir`.

    Idempotent: a second call for an unchanged source returns immediately.
    """
    if not force and _is_current(npz_path, out_dir):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    written = []
    z = np.load(npz_path, allow_pickle=False)
    for k in z.files:
        if k == "meta":
            with open(os.path.join(out_dir, "meta.json"), "w") as f:
                f.write(str(z[k]))
            written.append("meta")
            continue
        arr = z[k]
        # Only the arrays training reads are kept: dropping d_px/d_min/rgb224
        # here is what makes the converted corpus smaller than the archive.
        if k not in NEEDED:
            continue
        np.save(os.path.join(out_dir, f"{k}.npy"), arr)
        written.append(k)
    st = os.stat(npz_path)
    with open(_stamp_path(out_dir), "w") as f:
        json.dump({"source": os.path.basename(npz_path), "size": st.st_size,
                   "mtime": st.st_mtime, "keys": written}, f)
    return out_dir


class ShardSet:
    """A flat, randomly addressable view over one or more shard directories."""

    def __init__(self, root: str, convert: bool = True):
        import glob
        root = os.path.abspath(os.path.expanduser(root))
        dirs = sorted(d for d in glob.glob(os.path.join(root, "shard*"))
                      if os.path.isdir(d))
        if not dirs:
            npzs = sorted(glob.glob(os.path.join(root, "shard_*.npz")))
            if not npzs:
                raise SystemExit(f"no shards (dirs or .npz) under {root}")
            if not convert:
                raise SystemExit(f"{root} holds .npz shards; rerun with convert=True")
            dirs = [convert_npz(p, os.path.join(root, "npy",
                                                os.path.basename(p)[:-4]))
                    for p in npzs]

        self.dirs = dirs
        self._arr: dict[str, np.ndarray] = {}
        self._meta: dict[str, dict] = {}
        self.lens: list[int] = []
        for d in dirs:
            self._meta[d] = json.load(open(os.path.join(d, "meta.json")))
            self.lens.append(int(self._get(d, "seq_lens").shape[0]))
        self.index: list[tuple[int, int]] = [
            (s, i) for s, n in enumerate(self.lens) for i in range(n)]
        self.n_frames = sum(int(self._get(d, "seq_lens").sum()) for d in dirs)
        self.n_pairs = sum(int(m["n_pairs"]) for m in self._meta.values())

    def _get(self, d: str, key: str) -> np.ndarray:
        k = f"{d}|{key}"
        if k not in self._arr:
            path = os.path.join(d, f"{key}.npy")
            if not os.path.exists(path):
                raise SystemExit(f"shard {d} is missing {key}.npy")
            self._arr[k] = np.load(path, mmap_mode="r")
        return self._arr[k]

    def __len__(self) -> int:
        return len(self.index)

    def describe(self) -> str:
        return (f"{len(self.dirs)} shards, {len(self)} trajectories, "
                f"{self.n_pairs} pairs, {self.n_frames} trajectory frames")

    def trajectory(self, s: int, i: int, dist_norm: str = "visible") -> dict:
        """One trajectory: its frames, its queries, and per-pair label arrays.

        Labels are per PAIR -- each query has its own camera, so the trajectory's
        frames project differently into each. The returned `pair_labels[p]` is
        [S_i, 4] of (row, col, visible, distance).
        """
        d = self.dirs[s]
        t_off = self._get(d, "traj_offsets")
        q_off = self._get(d, "query_offsets")
        p_off = self._get(d, "pair_offsets")

        a, b = int(t_off[i]), int(t_off[i + 1])
        qa, qb = int(q_off[i]), int(q_off[i + 1])
        traj = np.asarray(self._get(d, "traj_features")[a:b], np.float32)
        queries = np.asarray(self._get(d, "query_features")[qa:qb], np.float32)

        pair_labels = []
        for p in range(qa, qb):
            la, lb = int(p_off[p]), int(p_off[p + 1])
            uv = self._get(d, "uv")[la:lb]
            vis = self._get(d, "visible")[la:lb].astype(np.float32)
            dm = self._get(d, "dist_m")[la:lb].astype(np.float32)

            if dist_norm == "visible":
                pool = dm[vis > 0.5] if (vis > 0.5).any() else dm
            elif dist_norm == "all":
                pool = dm
            else:
                raise ValueError(f"unknown dist_norm {dist_norm!r}")
            dmax = max(float(pool.max()) if len(pool) else 1.0, 1e-6)

            # `img_wh` is stored (W, H) -- WIDTH first -- by `generate.query_labels`
            # ("wh": (W, H)). `validate.py` reads it the same way (W = [p][0]).
            # This line used to unpack it as `h, w`, which swapped the two
            # denominators: the row was divided by (W-1) and the column by (H-1)
            # instead of the other way round. Renders are non-square (the aspect
            # ratio is augmented 0-1.2), so it was wrong for nearly every sample,
            # and it is not cosmetic -- an image-centre point in a 694x512 render
            # was labelled (-0.261, +0.358) instead of (0, 0). It also made the
            # target one-to-many (the same picture maps to different labels
            # depending on a resolution the 224x224 input cannot recover), which
            # is why l_pos sat on a floor. Fixed 2026-10-10; shards were always
            # correct, only this read was wrong.
            w, h = self._get(d, "img_wh")[p]
            lab = np.zeros((lb - la, 4), np.float32)
            # (row, col) -- row FIRST. Swapping these trains fine and localises
            # badly; Stage 3 measured col-first as 4.3x worse on the released
            # checkpoint.
            lab[:, 0] = np.clip(uv[:, 1] / (h - 1) * 2.0 - 1.0, -1.0, 1.0)
            lab[:, 1] = np.clip(uv[:, 0] / (w - 1) * 2.0 - 1.0, -1.0, 1.0)
            lab[:, 2] = vis
            lab[:, 3] = dm / dmax
            pair_labels.append(lab)

        return {"traj_features": traj, "seq_len": b - a,
                "query_features": queries, "pair_labels": pair_labels}

    def close(self) -> None:
        self._arr.clear()
