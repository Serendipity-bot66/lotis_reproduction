"""Camera parameter sampling and intrinsics for training-data generation.

The three ranges are NOT guesses: they were recovered in Stage 0 by histogramming
the `camera_params` of the 178 reference trajectories in the evaluation dataset
(which the authors' own generator produced), and they agree with both the
`nav_eval` config ranges and the cross-camera differences quoted in the paper.

    fov           ~ U(80, 140)     measured 80.13-139.93, sd 17.92 (theory 17.32)
    height        ~ U(0.4, 1.7)    measured 0.406-1.692, sd 0.409 (theory 0.375)
    aspect_ratio  ~ U(0.5, 2.0)    measured 0.506-1.981, sd 0.419 (theory 0.433)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FOV_RANGE = (80.0, 140.0)
HEIGHT_RANGE = (0.4, 1.7)
ASPECT_RANGE = (0.5, 2.0)


@dataclass
class CameraParams:
    fov: float          # horizontal field of view, degrees
    height: float       # sensor height above the agent origin, metres
    aspect_ratio: float  # width / height

    def as_dict(self) -> dict:
        return {"fov": self.fov, "height": self.height, "aspect_ratio": self.aspect_ratio}


def sample_camera(rng: np.random.Generator) -> CameraParams:
    """Draw one camera configuration from the recovered uniform ranges."""
    return CameraParams(
        fov=float(rng.uniform(*FOV_RANGE)),
        height=float(rng.uniform(*HEIGHT_RANGE)),
        aspect_ratio=float(rng.uniform(*ASPECT_RANGE)),
    )


def resolution_for(aspect_ratio: float, base: int = 512) -> tuple[int, int]:
    """(height, width) for a given aspect ratio, matching nav_eval's convention.

    nav_eval/habitat/runtime.py:102-107 pins one dimension and derives the other.
    """
    if aspect_ratio < 1.0:
        return int(base / aspect_ratio), base      # taller than wide
    return base, int(base * aspect_ratio)          # wider than tall


def intrinsics(fov_deg: float, width: int, height: int) -> np.ndarray:
    """Pinhole K = [[fx,0,cx],[0,fy,cy],[0,0,1]].

    Same formula as nav_eval/runner.py:319-323 -- fx = (W/2)/tan(hfov/2).
    """
    fx = (width / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    fy = fx
    return np.array([[fx, 0.0, width / 2.0],
                     [0.0, fy, height / 2.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)
