"""The image boundary for the real branch -- the counterpart of the simulator's
`render_at`. Everything above this line is bookkeeping; everything below is a
file on disk.

THREE THINGS HERE ARE LOAD-BEARING, and all three were established by R3 rather
than assumed:

  * UNDISTORT THE COLOUR IMAGE. The plumb_bob coefficients are not small
    (k1=-0.054, k2=+0.060), about 5% radial at the corners and ~15 px in a
    640-wide frame. The labels are computed with the PINHOLE K, so the image
    they refer to has to be the pinhole image; projecting onto a distorted
    rectangle would displace every coordinate by a few pixels and never raise an
    error. Undistorting also makes the real branch match the simulator, which
    has no distortion to begin with.

  * DEPTH IS MILLIMETRES, AND 0 MEANS "NO RETURN". The zeros are 10-18% of
    pixels. Left as 0 they read as a surface touching the lens, every point
    behind them is marked occluded, and the visibility mask inverts -- silently.

  * DEPTH IS NOT REGISTERED TO COLOUR, so it must be reprojected. The two are
    separate sensors 5.9 cm apart with different intrinsics, and only the colour
    has distortion (so the depth image needs no undistort). A z-buffer warp is
    the honest way to do it: it also resolves occlusion between the two views,
    which a forward interpolation would not.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

# Below this the sensor is reporting garbage on something touching the lens.
MIN_RANGE = 0.2
# The D455 gives up somewhere past 6 m indoors but still returns values; they are
# noisy rather than absent, so they are kept -- only the truly invalid is dropped.
MAX_RANGE = 20.0


def open_color(rig, cam: str, ts: float, undistort: bool = True) -> np.ndarray:
    """A colour frame as uint8 RGB, undistorted by default."""
    p = rig.path(cam, "color", ts)
    bgr = cv2.imread(p, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(p)
    if undistort:
        c = rig.cam[cam]
        bgr = cv2.undistort(bgr, c["K_color"], c["dist_color"])
    return bgr[:, :, ::-1].copy()          # BGR -> RGB


def open_depth(rig, cam: str, ts: float) -> np.ndarray:
    """A depth frame as float32 METRES, with the no-return sentinel set to inf."""
    p = rig.path(cam, "depth", ts)
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(p)
    d = a.astype(np.float32) / 1000.0      # mm -> m
    d[d <= 0] = np.inf                     # sentinel: see the module docstring
    return d


def depth_in_color(depth_m: np.ndarray, K_d: np.ndarray, K_c: np.ndarray,
                   T_c_d: np.ndarray, min_range: float = MIN_RANGE) -> np.ndarray:
    """Warp a depth map into the colour camera's frame.

    Returns z along the COLOUR optical axis (metres), inf where no depth pixel
    lands. That is the quantity `labels.occlusion_mask` compares against, and it
    is defined on the colour pixel grid, so a colour pixel can index it directly.

    Forward-warp with a z-buffer: every valid depth pixel becomes a 3D point,
    that point is projected into the colour view, and the nearest wins. Points
    that project to the same colour pixel are an occlusion, and taking the
    minimum is what makes the result a depth map rather than a smear.
    """
    H, W = depth_m.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32),
                         np.arange(H, dtype=np.float32))
    z = depth_m.ravel()
    ok = np.isfinite(z) & (z > min_range)
    if not ok.any():
        return np.full((H, W), np.inf, np.float32)
    zz = z[ok]
    x = (uu.ravel()[ok] - K_d[0, 2]) / K_d[0, 0] * zz
    y = (vv.ravel()[ok] - K_d[1, 2]) / K_d[1, 1] * zz
    P = np.stack([x, y, zz], 1)
    Pc = P @ T_c_d[:3, :3].T + T_c_d[:3, 3]

    Zc = Pc[:, 2]
    m = Zc > 1e-6                          # behind the colour camera
    Pc, Zc = Pc[m], Zc[m]
    uc = K_c[0, 0] * Pc[:, 0] / Zc + K_c[0, 2]
    vc = K_c[1, 1] * Pc[:, 1] / Zc + K_c[1, 2]
    ui = np.round(uc).astype(np.int64)
    vi = np.round(vc).astype(np.int64)
    inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)

    out = np.full(H * W, np.inf, np.float32)
    np.minimum.at(out, vi[inb] * W + ui[inb], Zc[inb])
    return out.reshape(H, W)


def query_depth(rig, cam: str, ts: float, depth_ts: float | None = None) -> np.ndarray:
    """The depth map a colour frame should be compared against, in colour-frame z.

    `depth_ts` is the depth stream's own nearest frame to `ts`. It is passed in
    rather than looked up because the two streams drift independently: R0 found
    left/right cameras where the colour and depth counts differ by one, so the
    nth colour frame is not the nth depth frame.
    """
    c = rig.cam[cam]
    if depth_ts is None:
        depth_ts = ts
    d = open_depth(rig, cam, depth_ts)
    return depth_in_color(d, c["K_depth"], c["K_color"], c["T_color_depth"])


def frame_size(rig, cam: str, ts: float) -> tuple[int, int]:
    """(W, H) of a colour frame. Read from disk rather than hard-coded: the
    stored `img_wh` is (W, H) with WIDTH first, and getting that backwards is
    the bug recorded in the run log as experiment 029."""
    p = rig.path(cam, "color", ts)
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(p)
    h, w = a.shape[:2]
    return int(w), int(h)
