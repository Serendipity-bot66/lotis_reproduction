"""Label computation: project trajectory camera centres into a query view.

This is the part of the pipeline with two silent failure modes -- get either
wrong and nothing crashes, the loss just never goes down:

  1. which local sensor axis is "forward", and the sign of the image y axis;
  2. the order of the stored coordinate pair.

So the sensor-frame convention is NOT hard-coded. `scan_convention()` tries a
small set of handed candidates and scores each by whether the projected depth of
a point agrees with the rendered depth at the pixel it lands on. The right
convention separates cleanly; a wrong one projects points to unrelated pixels
whose depth rarely matches. Stage 1 runs this scan and reports the winner.

Stored label row per trajectory frame: (row, col, visibility, distance)
  row, col   normalised to [-1, 1], row FIRST -- see lotis/model/prediction_head.py:239
             which splits [..., :2] and nav_eval/methods/lotis.py:181-182 which
             reads px from index 1 and py from index 0.
  visibility 1.0 / 0.0
  distance   Euclidean, normalised per (query, trajectory) by the max
"""
from __future__ import annotations

import numpy as np

# Candidates mapping the sensor-local frame to (right, down, forward).
# Row 0 -> camera x (right), row 1 -> camera y (image down), row 2 -> camera z (forward).
_CANDIDATES: dict[str, np.ndarray] = {
    "opengl":   np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float),
    "flip_z":   np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], float),
    "flip_y":   np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1]], float),
    "flip_x":   np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1]], float),
    "x_fwd":    np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float),
    "x_fwd_n":  np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
    "y_fwd":    np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),
    "y_fwd_n":  np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], float),
}
# A real camera frame is a PROPER rotation of the sensor frame; any candidate
# with det = -1 is a mirror and physically impossible. Keeping them in the scan
# made `flip_x` (det = -1) score as well as the true convention on a
# roughly symmetric scene, which is exactly the kind of false positive that
# would have been baked in silently.
_CANDIDATES = {k: v for k, v in _CANDIDATES.items()
               if abs(np.linalg.det(v) - 1.0) < 1e-9}

DEFAULT_CONVENTION = "opengl"


def convention_matrix(name: str = DEFAULT_CONVENTION) -> np.ndarray:
    """Public accessor for a candidate camera-frame convention."""
    if name not in _CANDIDATES:
        raise KeyError(f"unknown convention {name!r}; have {sorted(_CANDIDATES)}")
    return _CANDIDATES[name]


def to_camera_frame(pts_world: np.ndarray, cam_pos: np.ndarray,
                    cam_R: np.ndarray, A: np.ndarray) -> np.ndarray:
    """World points -> camera frame (right, down, forward), shape [N, 3].

    cam_R is the sensor's local->world rotation MATRIX. Taking a matrix rather
    than a quaternion removes the component-ordering question entirely (habitat's
    quat_to_coeffs ordering is not worth relying on).
    """
    R = np.asarray(cam_R, float).reshape(3, 3)
    local = (np.asarray(pts_world, float) - np.asarray(cam_pos, float)) @ R
    return local @ A.T


def project(pts_world: np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray,
            K: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project world points. Returns (uv [N,2] in pixels, depth [N] along the view axis)."""
    pc = to_camera_frame(pts_world, cam_pos, cam_R, A)
    z = pc[:, 2]
    safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
    u = K[0, 0] * pc[:, 0] / safe + K[0, 2]
    v = K[1, 1] * pc[:, 1] / safe + K[1, 2]
    return np.stack([u, v], axis=-1), z


def surface_agreement(uv: np.ndarray, depth: np.ndarray, z: np.ndarray,
                      tol: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided depth equality -- a DIAGNOSTIC, not a label.

    Only meaningful for points that lie ON a rendered surface (e.g. navmesh
    points on the floor). A trajectory CAMERA CENTRE floats ~1 m above the floor,
    so the depth map at its pixel reports whatever is BEHIND it; requiring the
    two to be equal would fail even with a perfect projection. Use
    `occlusion_mask` for those.

    Returns (in_frame [N], agrees [N]).
    """
    H, W = depth.shape
    u, v = uv[:, 0], uv[:, 1]
    in_frame = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    agrees = np.zeros(len(z), bool)
    if in_frame.any():
        ui = np.clip(np.round(u[in_frame]).astype(int), 0, W - 1)
        vi = np.clip(np.round(v[in_frame]).astype(int), 0, H - 1)
        # min over a 3x3 window: edges and antialiasing give isolated bad pixels
        d = np.full(len(ui), np.inf)
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                vv = np.clip(vi + dv, 0, H - 1)[None, :]
                uu = np.clip(ui + du, 0, W - 1)[None, :]
                d = np.minimum(d, depth[vv, uu].ravel())
        agrees[in_frame] = np.abs(d - z[in_frame]) < tol
    return in_frame, agrees


def occlusion_mask(uv: np.ndarray, depth: np.ndarray, z: np.ndarray,
                   tol: float = 0.15, window: str = "px") -> tuple[np.ndarray, np.ndarray]:
    """The paper's visibility rule: in frame AND not occluded.

    Occlusion is ONE-SIDED -- a point is occluded when something is closer to the
    camera than it is (z > surface depth). Points behind the camera or outside the
    frame are excluded before the depth test, so an out-of-range pixel can never
    mark a point occluded.

    `window` decides which depth is compared against:
      "px"     the single pixel the point lands on (default)
      "min3x3" the minimum over a 3x3 window, which is strictly STRICTER -- any
               surface anywhere in the window counts as nearer.

    "px" is the default because Stage 3 scored both against the released model's
    own visibility output and "px" won at every tolerance tried (F1 0.711-0.715
    vs 0.702-0.704). The margin is 0.013, which is small, so this is a lean
    rather than a determination -- but it is the only evidence there is, it
    points the same way three times, and the previous default was chosen for
    antialiasing reasons that were never tested.

    The tolerance itself is NOT identifiable: 0.05, 0.15 and 0.30 all land
    within 0.004 F1, so 0.15 m is kept as a round number rather than a finding.

    Returns (in_frame [N], visible [N]).
    """
    H, W = depth.shape
    u, v = uv[:, 0], uv[:, 1]
    in_frame = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    visible = np.zeros(len(z), bool)
    if in_frame.any():
        ui = np.clip(np.round(u[in_frame]).astype(int), 0, W - 1)
        vi = np.clip(np.round(v[in_frame]).astype(int), 0, H - 1)
        if window == "px":
            d = depth[vi, ui]
        elif window == "min3x3":
            d = np.full(len(ui), np.inf)
            for dv in (-1, 0, 1):
                for du in (-1, 0, 1):
                    vv = np.clip(vi + dv, 0, H - 1)[None, :]
                    uu = np.clip(ui + du, 0, W - 1)[None, :]
                    d = np.minimum(d, depth[vv, uu].ravel())
        else:
            raise ValueError(f"unknown window {window!r}")
        visible[in_frame] = z[in_frame] <= d + tol
    return in_frame, visible


def scan_convention(pts_world: np.ndarray, cam_pos: np.ndarray,
                    cam_R: np.ndarray, K: np.ndarray, depth: np.ndarray,
                    tol: float = 0.15) -> list[tuple[str, float, float, int]]:
    """Score every candidate convention. Returns sorted (name, vis, agree, n_in_frame).

    Ranking is by IN-FRAME COUNT, which is the only one of the three signals here
    that is both decisive and depth-free. Two earlier criteria were wrong:

      * two-sided depth equality -- trajectory camera centres (and floor points
        too) often sit behind other geometry, so their depth legitimately differs
        from whatever surface the pixel shows;
      * the paper's one-sided visibility rule alone -- too permissive, a wrong
        convention that scatters points across an open room still scores well,
        and a single lucky in-frame point gives a meaningless 1.000.

    In-frame count is grounded purely in geometry: put the query camera at the
    start of a trajectory facing along it and every point should be in view.
    Measured that way `opengl` gives 17/18 while every alternative gives <= 1/18.
    """
    out = []
    for name, A in _CANDIDATES.items():
        uv, z = project(pts_world, cam_pos, cam_R, K, A)
        in_frame, visible = occlusion_mask(uv, depth, z, tol)
        _, agrees = surface_agreement(uv, depth, z, tol)
        n = int(in_frame.sum())
        vis = float(visible.sum()) / n if n else 0.0
        ag = float(agrees.sum()) / n if n else 0.0
        out.append((name, vis, ag, n))
    return sorted(out, key=lambda t: -t[3])   # rank by IN-FRAME count


def compute_labels(pts_world: np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray,
                   K: np.ndarray, depth: np.ndarray, A: np.ndarray,
                   tol: float = 0.15, window: str = "px",
                   dist_norm: str = "visible") -> np.ndarray:
    """Per-frame labels [S, 4]: (row_norm, col_norm, visible, distance_norm).

    visibility = in frame AND not occluded, using the ONE-SIDED test from
    `occlusion_mask` -- the projected points are trajectory camera centres that
    float above the floor, so their depth and the surface depth behind them are
    legitimately different and must not be compared for equality.

    `dist_norm` is the Stage 3 finding. "visible" divides by the largest
    distance among VISIBLE frames; "all" divides by the largest over every frame.
    Three independent signals picked "visible" when the released model was run
    against both: rank correlation 0.538 vs 0.331, its own mean output (0.752)
    matching the visible-max scale (0.817) and not the all-max one (0.401), and
    l_dist 0.158 vs 0.356. Only the scale differs -- never the ordering within a
    trajectory -- so getting it wrong biases the distance head rather than
    breaking it, which is why it survived until a checkpoint could be asked.
    """
    pts_world = np.asarray(pts_world, float)
    H, W = depth.shape
    uv, z = project(pts_world, cam_pos, cam_R, K, A)
    in_frame, visible = occlusion_mask(uv, depth, z, tol, window)

    u, v = uv[:, 0], uv[:, 1]

    col_norm = (u / (W - 1)) * 2.0 - 1.0      # index 1 in the stored coords
    row_norm = (v / (H - 1)) * 2.0 - 1.0      # index 0 in the stored coords
    col_norm = np.clip(col_norm, -1.0, 1.0)
    row_norm = np.clip(row_norm, -1.0, 1.0)

    dist = np.linalg.norm(pts_world - np.asarray(cam_pos, float)[None, :], axis=-1)
    if dist_norm == "visible":
        pool = dist[visible] if visible.any() else dist
    elif dist_norm == "all":
        pool = dist
    else:
        raise ValueError(f"unknown dist_norm {dist_norm!r}")
    dmax = max(float(pool.max()), 1e-6)

    out = np.zeros((len(pts_world), 4), np.float32)
    out[:, 0] = row_norm
    out[:, 1] = col_norm
    out[:, 2] = visible.astype(np.float32)
    out[:, 3] = (dist / dmax).astype(np.float32)
    return out
