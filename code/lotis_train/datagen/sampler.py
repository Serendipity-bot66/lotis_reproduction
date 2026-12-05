"""Sampling of reference trajectories and query poses on the navmesh.

Implements the paper's Section IV-C1 procedure for the simulated half:

    "we generate reference trajectories between random start and goal points,
     sampling query images from random poses in the vicinity of these
     trajectories ... Trajectory frames are sampled at stochastic intervals"

The magnitude of the rotational perturbation is not stated in the paper, so we
do not invent a distribution -- `load_author_rotations()` returns the 6353
quaternions the authors' own generator wrote into the evaluation dataset
(Stage 0 finding), and we bootstrap-resample those.

`sample_query_pose` is the SIMULATION half: a random navigable pose in the
vicinity, heading pointed at the trajectory. `sample_cross_traj_pose` is the
REAL-WORLD half transplanted into Habitat --

    "For real-world datasets, we sample the reference trajectory T and query
     image Iq from different trajectories within the same environment. ... this
     exposes the model to camera mismatches, off-trajectory viewpoints and
     environmental variations between traversals"

-- and the difference that matters is the heading. A vicinity query is aimed at
the reference by construction. A cross-trajectory query is a robot following
its own route, so the reference crosses its view at whatever angle it happens
to; nothing points the camera at it. That is the whole content of
"off-trajectory viewpoint", and it is what a corpus built only from vicinity
queries never contains.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import cameras as cam_mod

EVAL_DATASET = "/home/weicong/lotis-eval/extracted"

MIN_PATH_LEN = 4.0
MAX_PATH_LEN = 40.0
MAX_FRAMES = 40
SPACING_RANGE = (0.25, 0.9)     # metres between consecutive trajectory frames
QUERY_NEAR_RANGE = (1.5, 6.0)   # how far a query may start from the trajectory

# Two constraints on the query pose that were NOT in the first version and that
# a visible-fraction of 0.19 forced into the open (see the run log). Both are
# about the sample being *usable* rather than about being faithful:
#
#   QUERY_MAX_FLOOR_DY  HM3D houses are multi-storey and the navmesh is 3D, so
#       `get_random_navigable_point_near` happily returns a pose on the floor
#       BELOW a trajectory that is upstairs. The measurement is still correct --
#       every frame really is occluded by the floor slab -- but the sample
#       carries no coordinate supervision at all. Measured on 6 samples, the
#       query sat a full storey off in 2 of them and the trajectory itself
#       crossed floors in 2 more. This band keeps the query on the trajectory's
#       own level so there is something to look at.
#   QUERY_MIN_STANDOFF  A query 0.35 m from the nearest trajectory frame is
#       standing inside the trajectory: most frames fall behind the camera or
#       outside the frustum, and what remains is a near-degenerate perspective.
#       A metre back is still "in the vicinity", which is the paper's wording.
QUERY_MAX_FLOOR_DY = 0.6        # metres of vertical offset that still counts as one floor
QUERY_MIN_STANDOFF = 1.0        # metres to the nearest trajectory frame

# The same argument applied to the trajectory itself, and it is the bigger term:
# measured over 200 samples the median reference trajectory spans 2.60 m
# vertically and 64% of them change storey, because a random start and a random
# goal in a multi-storey HM3D house usually land on different floors. A query on
# either floor can then only ever see the frames on its own level, so most of an
# inherently two-storey reference is occluded by the floor slab no matter how
# the query is placed. Restricting the path to one level is what makes a sample
# mean anything. This IS a deviation from "random start and goal points" and it
# is recorded as one -- the alternative is a corpus whose labels are mostly a
# constant zero.
MAX_FLOOR_SPAN = 0.6            # metres of vertical extent allowed along a trajectory


def yaw_to_quat(yaw: float) -> np.ndarray:
    """Habitat agent forward is -Z, so heading (dx,dz) => yaw = atan2(-dx,-dz)."""
    return Rotation.from_euler("y", yaw).as_quat()      # xyzw


def heading_to_yaw(dx: float, dz: float) -> float:
    return float(np.arctan2(-dx, -dz))


def load_author_rotations(root: str = EVAL_DATASET) -> np.ndarray:
    """Bootstrap pool: the authors' own per-frame perturbation quaternions."""
    qs = []
    for ds in ("gibson", "hm3d"):
        for f in glob.glob(f"{root}/{ds}/trajectories/*/*/augmented/pose/*.json"):
            try:
                q = json.load(open(f)).get("aug_rel_rotation_quat")
            except Exception:
                continue
            if q:
                qs.append(q)
    return np.asarray(qs, np.float64)


def resample_by_arclength(points: np.ndarray, rng: np.random.Generator,
                          max_frames: int = MAX_FRAMES) -> np.ndarray:
    """Walk a polyline picking points at stochastic spacing -> trajectory poses."""
    pts = np.asarray(points, np.float64)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 0:
        return pts[:1]

    out, s = [pts[0]], 0.0
    while len(out) < max_frames:
        s += rng.uniform(*SPACING_RANGE)
        if s >= total:
            break
        out.append(pts[np.searchsorted(cum, s)])
    if len(out) < 2:
        out.append(pts[-1])
    return np.asarray(out)


def sample_trajectory(pf, rng: np.random.Generator, max_frames: int = MAX_FRAMES):
    """Random start/goal -> navmesh path -> stochastically spaced poses."""
    import habitat_sim

    for _ in range(40):
        a = pf.get_random_navigable_point()
        b = pf.get_random_navigable_point()
        sp = habitat_sim.ShortestPath()
        sp.requested_start = a
        sp.requested_end = b
        if not pf.find_path(sp) or len(sp.points) < 2:
            continue
        d = float(sp.geodesic_distance)
        if not (MIN_PATH_LEN <= d <= MAX_PATH_LEN):
            continue
        poses = resample_by_arclength(sp.points, rng, max_frames)
        if len(poses) >= 4 and (poses[:, 1].max() - poses[:, 1].min()) <= MAX_FLOOR_SPAN:
            return np.asarray(poses, np.float64)
    return None


def trajectory_rotations(poses: np.ndarray, rng: np.random.Generator,
                         author_q: np.ndarray | None) -> list[np.ndarray]:
    """Face along the direction of travel, then apply an author-sampled perturbation."""
    rots = []
    for i in range(len(poses)):
        j = min(i + 1, len(poses) - 1)
        k = max(i - 1, 0)
        d = poses[j] - poses[k]
        yaw = heading_to_yaw(d[0], d[2])
        q = yaw_to_quat(yaw)
        if author_q is not None and len(author_q):
            q = (Rotation.from_quat(q) * Rotation.from_quat(author_q[rng.integers(len(author_q))])).as_quat()
        rots.append(q)
    return rots


def sample_query_pose(pf, poses: np.ndarray, rng: np.random.Generator,
                      author_q: np.ndarray | None = None):
    """A navigable pose in the vicinity of the trajectory, with a perturbed heading.

    Only trajectory frames on the query's OWN floor are considered, both for the
    standoff test and for the heading. In a staircase trajectory the nearest
    frame in 3D is often on the other level, and heading toward it aims the
    camera at a floor slab.
    """
    anchor = poses[rng.integers(len(poses))]
    radius = rng.uniform(*QUERY_NEAR_RANGE)
    for _ in range(80):
        p = pf.get_random_navigable_point_near(anchor, radius)
        if p is None or not np.isfinite(p).all():
            continue
        cand = np.asarray(p, np.float64)

        same_floor = np.abs(poses[:, 1] - cand[1]) <= QUERY_MAX_FLOOR_DY
        if not same_floor.any():
            continue
        d = np.linalg.norm(poses[same_floor] - cand[None, :], axis=1)
        if not (QUERY_MIN_STANDOFF <= d.min() <= radius * 1.5):
            continue

        near = poses[same_floor][int(np.argmin(d))]
        yaw = heading_to_yaw(near[0] - cand[0], near[2] - cand[2])
        q = yaw_to_quat(yaw)
        if author_q is not None and len(author_q):
            q = (Rotation.from_quat(q) * Rotation.from_quat(
                author_q[rng.integers(len(author_q))])).as_quat()
        return cand, q
    return None, None


# --------------------------------------------------------------------------
# cross-trajectory query sampling -- the real-world half, transplanted
# --------------------------------------------------------------------------

# How far a source frame may stand from the reference and still be worth using.
# The paper never states a distance, because on real recordings the question
# does not arise: traversals of the same environment overlap by construction.
# In Habitat two random paths in one HM3D house usually do not, so the range is
# doing the job that the datasets do for the authors. 1 m below is the same
# standoff as `QUERY_MIN_STANDOFF` and for the same reason (inside the
# trajectory there is nothing left to see); 10 m above is where an 80-degree
# camera has stopped resolving the reference into more than a few frames.
CROSS_SRC_RANGE = (1.0, 10.0)

# And how far off the source's heading the reference may sit. On a real dataset
# this constraint is free -- two traversals of one road run roughly parallel, so
# the reference simply IS ahead of the query -- which is why the paper states no
# such rule. Two random paths through one HM3D house share none of that
# structure: measured on the first version, which used distance alone, the
# corpus came out 71% all-invisible against the vicinity rule's 25%, and a
# corpus that is 71% "nothing is visible" mostly teaches the visibility head to
# answer no. Requiring the reference to be in the forward half-space restores
# the geometry the real data has for free.
#
# NOTE this is NOT `sample_query_pose`'s rule in disguise. There the heading is
# computed TO the nearest trajectory frame; here it is the source frame's own
# direction of travel, and only its rough agreement with the bearing to the
# reference is required.
CROSS_MAX_ANGLE = 60.0          # degrees, horizontal


def plan_trajectory(pf, rng: np.random.Generator, author_q: np.ndarray | None):
    """A trajectory's poses, rotations and camera -- nothing rendered.

    Split out of `one_trajectory` so a scene's trajectories can all be planned
    before any of them is rendered. Cross-trajectory queries need the other
    trajectories to exist as sources, and planning costs no rendering.
    """
    poses = sample_trajectory(pf, rng)
    if poses is None:
        return None
    return {"poses": poses,
            "rots": trajectory_rotations(poses, rng, author_q),
            "cam": cam_mod.sample_camera(rng)}


def sample_cross_traj_pose(sources, poses: np.ndarray, rng: np.random.Generator,
                           max_angle_deg: float = CROSS_MAX_ANGLE):
    """A frame of a DIFFERENT trajectory, used verbatim as the query view.

    Returns `(position, rotation_xyzw, CameraParams)`, or `(None, None, None)`
    when no source has a frame that can plausibly see the reference.

    A frame qualifies when it stands `CROSS_SRC_RANGE` metres from some
    reference frame on the same floor AND its own heading points to within
    `max_angle_deg` of that frame. The heading itself is never modified -- the
    query keeps the source frame's direction of travel, which is the whole
    content of "off-trajectory viewpoint".
    """
    if not sources:
        return None, None, None
    for si in rng.permutation(len(sources)):
        src = sources[si]
        sp = src["poses"]
        d = np.linalg.norm(sp[:, None, :] - poses[None, :, :], axis=-1)
        dy = np.abs(sp[:, None, 1] - poses[None, :, 1])
        near = ((d >= CROSS_SRC_RANGE[0]) & (d <= CROSS_SRC_RANGE[1])
                & (dy <= QUERY_MAX_FLOOR_DY))

        rows = np.flatnonzero(near.any(axis=1))
        if not len(rows):
            continue

        # Habitat's agent forward is -Z, so the sensor heading is R @ (0,0,-1).
        fwd = Rotation.from_quat(np.asarray(src["rots"], np.float64)).apply(
            np.array([0.0, 0.0, -1.0]))
        keep = []
        for f in rows:
            t = poses[int(np.argmin(d[f]))] - sp[f]
            # Horizontal only: the reference is rarely at eye level, and pitch
            # is not what separates "ahead of me" from "behind me".
            fa, ta = fwd[f][[0, 2]], t[[0, 2]]
            na, nb = np.linalg.norm(fa), np.linalg.norm(ta)
            if na < 1e-6 or nb < 1e-6:
                continue
            ang = np.degrees(np.arccos(np.clip((fa @ ta) / (na * nb), -1.0, 1.0)))
            if ang <= max_angle_deg:
                keep.append(f)

        if keep:
            f = int(keep[rng.integers(len(keep))])
            return sp[f], src["rots"][f], src["cam"]
    return None, None, None
