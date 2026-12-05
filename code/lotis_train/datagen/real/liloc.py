"""LILocBench access: files, timestamps, calibration, pose algebra.

Everything EXCEPT the images, so the parts that are pure bookkeeping -- frame
association, the base_link->camera chain, which frames belong to which traversal
-- can be tested without opening a single PNG. R0-R2 did exactly that, and this
module is the result of them being right.

WHAT THE DATASET GIVES, and the three places it differs from the simulator:

  * GT is TUM format at 20 Hz (`timestamp tx ty tz qx qy qz qw`), in ONE global
    frame for every sequence, because the AprilTags on the ceiling are surveyed
    once. No cross-sequence alignment is needed -- which is why two different
    traversals can be paired directly.
  * the cameras are 15 Hz. So `n_gt != n_frames` (3194 vs 2398) and every frame
    needs a timestamp association. R0 measured the resulting error at a median
    of 12 ms, about 4 mm of travel.
  * depth and colour are SEPARATE sensors on the same rig: different intrinsics,
    a 5.9 cm baseline, and only the colour has lens distortion. A depth value
    cannot be read at a colour pixel without reprojection (`frames.py` does it).

Poses are kept as 4x4 MATRICES end to end. The quaternion component order is a
question that only ever causes trouble, and R1 confirmed `qx qy qz qw` on this
data with an independent check (odometry arc length), so it is settled once here
and never re-derived downstream.
"""
from __future__ import annotations

import os

import numpy as np
import yaml

DEFAULT_ROOT = "/media/hdd1/weicong/lilocbench/seq"
CAMERAS = ("camera_front", "camera_left", "camera_right")
FRONT = "camera_front"


def quat_to_R(q) -> np.ndarray:
    """(x, y, z, w) -> 3x3. Normalises first: the yaml values are float64 noise
    either side of unit norm, so a naive formula drifts at the 1e-16 level."""
    x, y, z, w = np.asarray(q, np.float64)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def load_tum(path: str):
    """TUM file -> (timestamps [N], poses [N, 4, 4])."""
    rows = np.loadtxt(path, ndmin=2)
    t = rows[:, 0].astype(np.float64)
    T = np.tile(np.eye(4), (len(rows), 1, 1))
    for i, r in enumerate(rows):
        T[i, :3, :3] = quat_to_R(r[4:8])
        T[i, :3, 3] = r[1:4]
    return t, T


def load_transforms(path: str) -> dict:
    """transformations.yaml -> {(parent, child): T_parent_child}."""
    TF = {}
    for e in yaml.safe_load(open(path)):
        t, r = e["translation"], e["rotation"]
        T = np.eye(4)
        T[:3, :3] = quat_to_R([r["x"], r["y"], r["z"], r["w"]])
        T[:3, 3] = [t["x"], t["y"], t["z"]]
        TF[(e["parent"], e["child"])] = T
    return TF


def chain(TF: dict, base: str, target: str) -> np.ndarray:
    """T_base_target, composed up the tree. Raises if the chain is broken, which
    is worth failing loudly on: a broken chain silently yields the identity."""
    parent_of = {c: p for (p, c) in TF}
    T, cur, hops = np.eye(4), target, 0
    while cur != base:
        p = parent_of.get(cur)
        if p is None:
            raise KeyError(f"no parent for {cur!r}; chain to {base!r} is broken")
        T = TF[(p, cur)] @ T
        cur, hops = p, hops + 1
        if hops > 64:
            raise KeyError("transform tree has a cycle")
    return T


def load_intrinsics(path: str):
    """camera_*/{color,depth}/intrinsics.yaml -> (K [3,3], distortion [5])."""
    d = yaml.safe_load(open(path))
    K = np.asarray(d["K"], np.float64).reshape(3, 3)
    dist = np.asarray(d.get("distortion_coefficients") or [0.0] * 5, np.float64)
    return K, dist


def nearest_index(ref: np.ndarray, q: np.ndarray) -> np.ndarray:
    """For each element of `q`, the index of the nearest element of sorted `ref`."""
    i = np.clip(np.searchsorted(ref, q), 1, len(ref) - 1)
    return np.where(np.abs(q - ref[i - 1]) <= np.abs(ref[i] - q), i - 1, i)


class Rig:
    """One sequence: its GT trajectory, its cameras, and the association between
    them.

    FRAMES, NOT GT ROWS, ARE THE INDEX. A sequence has 3194 GT poses and 2398
    colour frames; anything downstream wants "frame j", so the association is
    resolved once here and everything is addressed by frame index.
    """

    def __init__(self, seq_dir: str, cameras=CAMERAS):
        self.dir = os.path.abspath(os.path.expanduser(seq_dir))
        self.name = os.path.basename(self.dir.rstrip("/\\"))
        self.TF = load_transforms(os.path.join(self.dir, "transformations.yaml"))
        self.gt_t, self.gt_pose = load_tum(os.path.join(self.dir, "gt_poses.txt"))

        self.cam = {}
        for c in cameras:
            Kc, dc = load_intrinsics(os.path.join(self.dir, c, "color", "intrinsics.yaml"))
            Kd, dd = load_intrinsics(os.path.join(self.dir, c, "depth", "intrinsics.yaml"))
            self.cam[c] = {
                "K_color": Kc, "dist_color": dc, "K_depth": Kd, "dist_depth": dd,
                "T_base_color": chain(self.TF, "base_link",
                                      f"{c}_color_optical_frame"),
                "T_base_depth": chain(self.TF, "base_link",
                                      f"{c}_depth_optical_frame"),
            }
        # colour->depth, derived from the tree. R3 cross-checked this against
        # the dataset's own extrinsics_depth_to_color.yaml: they agree to 3e-9 m,
        # which settles which frames that file's parent/child refer to.
        for c in cameras:
            cc = self.cam[c]
            cc["T_color_depth"] = np.linalg.inv(cc["T_base_color"]) @ cc["T_base_depth"]

        self._stamps: dict[tuple[str, str], np.ndarray] = {}

    # ---------------------------------------------------------------- streams
    def stamps(self, cam: str = FRONT, stream: str = "color") -> np.ndarray:
        key = (cam, stream)
        if key not in self._stamps:
            d = os.path.join(self.dir, cam, stream, "images")
            if not os.path.isdir(d):
                raise FileNotFoundError(f"no {stream} images for {cam} in {self.dir}")
            self._stamps[key] = np.array(sorted(float(f[:-4]) for f in os.listdir(d)
                                                if f.endswith(".png")))
        return self._stamps[key]

    def path(self, cam: str, stream: str, ts: float) -> str:
        return os.path.join(self.dir, cam, stream, "images", f"{ts:.9f}.png")

    # ------------------------------------------------------------ association
    def gt_index(self, cam: str = FRONT, stream: str = "color") -> np.ndarray:
        """For each frame of the stream, the GT row it pairs with.

        Nearest timestamp, which R0 measured at a median 12 ms -- about 4 mm of
        travel on this platform. Interpolating instead would remove even that,
        and is the obvious upgrade if the association error ever matters.
        """
        return nearest_index(self.gt_t, self.stamps(cam, stream))

    def gt_offset(self, cam: str = FRONT, stream: str = "color") -> np.ndarray:
        """Signed seconds between each frame and its associated GT row."""
        idx = self.gt_index(cam, stream)
        return self.stamps(cam, stream) - self.gt_t[idx]

    def centres(self, cam: str = FRONT, stream: str = "color") -> np.ndarray:
        """Camera centres in world, [n_frames, 3], indexed by FRAME."""
        idx = self.gt_index(cam, stream)
        T_wc = self.gt_pose[idx] @ self.cam[cam]["T_base_color"]
        return T_wc[:, :3, 3]

    def poses(self, cam: str = FRONT, stream: str = "color") -> np.ndarray:
        """T_world_camera_optical, [n_frames, 4, 4], indexed by FRAME."""
        idx = self.gt_index(cam, stream)
        return self.gt_pose[idx] @ self.cam[cam]["T_base_color"]

    def __repr__(self) -> str:
        return (f"<Rig {self.name}: {len(self.gt_t)} gt rows, "
                f"{len(self.stamps(FRONT))} {FRONT}/color frames>")


def discover(root: str = DEFAULT_ROOT, require=("gt_poses.txt",)) -> list[str]:
    """Sequence directories under `root`, sorted, filtered to those that have
    everything `require` names."""
    if not os.path.isdir(root):
        return []
    out = []
    for n in sorted(os.listdir(root)):
        d = os.path.join(root, n)
        if os.path.isdir(d) and all(os.path.exists(os.path.join(d, r)) for r in require):
            out.append(d)
    return out
