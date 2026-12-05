"""Sampling reference trajectories and cross-traversal queries from real runs.

The paper's real-world rule is the whole point of this branch:

    "For real-world datasets, we sample the reference trajectory T and query
     image Iq from different trajectories within the same environment. ... this
     exposes the model to camera mismatches, off-trajectory viewpoints and
     environmental variations between traversals"

LILocBench supplies exactly that: `mapping`, `static_0`, `dynamics_0` and
`lt_changes_0` are separate drives through one office, all in a single surveyed
global frame. R0 measured the overlap between two of them -- 57% of one
traversal's poses come within 1 m of the other, 100% within 10 m -- so pairing
them is not a matter of luck.

WHAT IS NOT TRANSPLANTED FROM THE SIMULATOR. `sampler.sample_trajectory` asks a
navmesh for a random start and goal; there is no navmesh here and no need for
one, because a real traversal already IS a trajectory someone chose to drive.
What survives is the paper's *frame spacing* rule ("Trajectory frames are
sampled at stochastic intervals"), so `SPACING_RANGE` is imported from the
simulator rather than re-invented -- the same numbers, applied to a real path.

One deliberate difference: the simulator samples positions along a polyline and
this samples FRAME INDICES along the same kind of polyline. They are the same
distribution as long as the platform never revisits a place, and this office is
small enough that it does. Sampling positions and then snapping each to its
nearest frame would jump the trajectory to a different pass through the same
corridor -- the frames would still be individually valid and the sequence would
be nonsense.
"""
from __future__ import annotations

import numpy as np

from ..sampler import CROSS_MAX_ANGLE, CROSS_SRC_RANGE, MAX_FRAMES, SPACING_RANGE

MIN_PATH_LEN = 4.0          # metres, same window as the simulator's
MAX_PATH_LEN = 40.0
MIN_TRAJ_FRAMES = 4
MAX_FLOOR_DY = 0.6          # metres of vertical offset still counted as one level


def path_lengths(centres: np.ndarray) -> np.ndarray:
    """Cumulative arclength along a frame-indexed centre polyline."""
    seg = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def sample_trajectory_frames(centres: np.ndarray, rng: np.random.Generator,
                             max_frames: int = MAX_FRAMES,
                             min_len: float = MIN_PATH_LEN,
                             max_len: float = MAX_PATH_LEN):
    """Frame indices forming one reference trajectory.

    A random contiguous stretch of the drive, long enough to be worth projecting,
    with frames drawn at stochastic arclength intervals. Returns a sorted index
    array, or None if this traversal has no stretch that long.
    """
    cum = path_lengths(centres)
    total = cum[-1]
    if total < min_len:
        return None
    for _ in range(40):
        start = float(rng.uniform(0, max(total - min_len, 1e-6)))
        end = start + float(rng.uniform(min_len, min(max_len, total - start)))
        lo = int(np.searchsorted(cum, start))
        hi = int(np.searchsorted(cum, end))
        if hi - lo < MIN_TRAJ_FRAMES:
            continue
        # Stochastic spacing, then snapped to real frames. Walked forward so the
        # indices stay monotone -- see the module docstring on why not "nearest
        # frame to each sampled position".
        idx, s, i = [], start, lo
        while len(idx) < max_frames and i < hi:
            idx.append(i)
            s += float(rng.uniform(*SPACING_RANGE))
            nxt = int(np.searchsorted(cum, min(s, end)))
            i = max(nxt, i + 1)
        if len(idx) >= MIN_TRAJ_FRAMES:
            return np.asarray(idx, np.int64)
    return None


def pick_cross_query(src_centres: np.ndarray, src_poses: np.ndarray,
                     ref_centres: np.ndarray, rng: np.random.Generator,
                     src_range=CROSS_SRC_RANGE,
                     max_angle_deg: float = CROSS_MAX_ANGLE):
    """A frame of ANOTHER traversal, used verbatim as the query view.

    Returns the source frame index, or None if nothing qualifies.

    A frame qualifies when it stands `src_range` metres from some reference
    frame on the same level AND its own direction of travel points within
    `max_angle_deg` of that reference frame. The heading is never modified: the
    query keeps the source robot's own course, which is the entire content of
    "off-trajectory viewpoint".

    The angle test is imported from the simulator, where it was needed because
    two random paths in an HM3D house share no structure. On real traversals of
    one corridor it is nearly free -- which is why the paper states no such rule.
    Keeping it costs nothing and guards the case where a traversal doubled back.
    """
    d = np.linalg.norm(src_centres[:, None, :] - ref_centres[None, :, :], axis=-1)
    dy = np.abs(src_centres[:, None, 2] - ref_centres[None, :, 2])
    near = (d >= src_range[0]) & (d <= src_range[1]) & (dy <= MAX_FLOOR_DY)
    rows = np.flatnonzero(near.any(axis=1))
    if not len(rows):
        return None

    # Camera optical +z is the view direction (R1 confirmed the real rig maps it
    # to base_link +x, i.e. straight ahead).
    fwd = src_poses[rows][:, :3, 2]
    keep = []
    for r, f in zip(rows, fwd):
        t = ref_centres[int(np.argmin(d[r]))] - src_centres[r]
        fa, ta = f[[0, 2]], t[[0, 2]]      # horizontal only: "ahead" vs "behind"
        na, nb = np.linalg.norm(fa), np.linalg.norm(ta)
        if na < 1e-6 or nb < 1e-6:
            continue
        if np.degrees(np.arccos(np.clip((fa @ ta) / (na * nb), -1.0, 1.0))) <= max_angle_deg:
            keep.append(int(r))
    if not keep:
        return None
    return int(keep[rng.integers(len(keep))])
