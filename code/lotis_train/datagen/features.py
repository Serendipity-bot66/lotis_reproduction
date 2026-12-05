"""DINOv3 ViT-B/16 patch features for training data.

The model consumes a [.., 14, 14, 768] token grid. This wraps the released
`lotis.feature_extraction` and `lotis.preprocessing` rather than reimplementing
them, because the preprocessing has two easy-to-get-wrong details that nothing
downstream would flag:

  * the resize target is (224, 224) with NO aspect-ratio preservation
    (`preprocessing.py:50`), so a 512x1024 render is squashed, not letterboxed.
    The coordinate labels are normalised to the ORIGINAL image rectangle, while
    the features come from the squashed square -- that mismatch is the authors'
    design, not an accident, and reproducing it is the point.
  * normalisation is ImageNet mean/std, applied after the resize.

Extracting with a different resize or a different normalisation produces
features that are *plausible* -- same shape, same scale -- and quietly wrong.
The failure shows up only as a model that predicts badly, which is
indistinguishable from bad labels.
"""
from __future__ import annotations

import os

import numpy as np
import torch

DEFAULT_WEIGHTS = "/home/weicong/lotis/dinov3_vitb16_pretrain.pth"
DEFAULT_REPO = "/home/weicong/lotis/dinov3"

FEATURE_DIM = 768
PATCH_GRID = 14
INPUT_SIZE = (224, 224)


def build_extractor(device: str = "cuda", weights: str | None = None,
                    repo: str | None = None) -> torch.nn.Module:
    """The released extractor, frozen and in eval mode, on `device`."""
    from lotis.feature_extraction import setup_feature_extractor

    weights = weights or os.environ.get("DINOV3_WEIGHTS") or DEFAULT_WEIGHTS
    repo = repo or os.environ.get("DINOV3_REPO") or DEFAULT_REPO
    if not os.path.exists(weights):
        raise FileNotFoundError(f"DINOv3 weights not found: {weights}")
    if not os.path.exists(os.path.join(repo, "hubconf.py")):
        raise FileNotFoundError(f"not a dinov3 repo clone (no hubconf.py): {repo}")

    model = setup_feature_extractor("dinov3", dinov3_weights=weights, dinov3_repo=repo)
    return model.to(device).eval()


@torch.no_grad()
def extract(images, extractor: torch.nn.Module, device: str = "cuda",
            chunk: int = 32) -> np.ndarray:
    """List of HxWx3 uint8 RGB arrays -> [N, 14, 14, 768] float32.

    Go through `lotis.preprocessing.preprocess_image` and
    `lotis.feature_extraction.extract_features` so the tensors that reach the
    backbone are the ones the released localiser would have built.
    """
    from lotis.feature_extraction import extract_features
    from lotis.preprocessing import preprocess_image

    images = list(images)
    if not images:
        return np.zeros((0, PATCH_GRID, PATCH_GRID, FEATURE_DIM), np.float32)

    out = []
    for i in range(0, len(images), chunk):
        batch = torch.stack([preprocess_image(im, size=INPUT_SIZE)
                             for im in images[i:i + chunk]])
        f = extract_features(batch, extractor, device)      # [b, g, g, C]
        if f.shape[1] != PATCH_GRID or f.shape[-1] != FEATURE_DIM:
            raise ValueError(f"unexpected feature grid {tuple(f.shape)}; "
                             f"expected (b, {PATCH_GRID}, {PATCH_GRID}, {FEATURE_DIM})")
        out.append(f.float().cpu().numpy())
    return np.concatenate(out, 0)


def preprocess_rgb(image: np.ndarray) -> np.ndarray:
    """The exact 224x224x3 uint8 square the extractor sees, for QA overlays.

    `preprocess_image` resizes with PIL bilinear and then only rescales and
    normalises, both of which are invertible in float -- so redoing just the
    resize reproduces the same picture without a lossy round trip through
    uint8.
    """
    from PIL import Image

    img = Image.fromarray(np.asarray(image, np.uint8), mode="RGB")
    img = img.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(img, np.uint8)
