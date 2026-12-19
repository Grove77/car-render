"""Fill the parts of the chase view that no camera saw.

The repaint model turns a rough image into a clean one, but it needs *something*
everywhere. Holes above the horizon get a sky gradient; holes on the ground are
filled from their surroundings at several scales ("pull-push").
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from ..geometry import ground_depth, pixel_rays


def pull_push(rgb: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Fill pixels with weight 0 from weighted neighbours, coarse to fine.

    rgb [H, W, 3] (any values where unknown), weight float32 [H, W]: 1 = known, 0 = fill.
    Known pixels are returned unchanged. Returns float32.
    """
    # Pull: halve the resolution repeatedly, carrying colour already multiplied by weight.
    known = (weight > 0).view(np.uint8)          # OpenCV mask: non-zero = copy
    rgb = rgb.astype(np.float32, copy=False)
    color = cv2.copyTo(rgb, known)               # zero wherever unknown
    levels = []
    while True:
        levels.append((color, weight))
        h, w = weight.shape
        if min(h, w) <= 1:
            break
        size = ((w + 1) // 2, (h + 1) // 2)
        color = cv2.resize(color, size, interpolation=cv2.INTER_AREA)
        weight = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)

    color, weight = levels[-1]
    total = float(weight.sum())
    mean = color.reshape(-1, 3).sum(axis=0) / total if total > 0 else np.zeros(3, np.float32)
    result = np.where(weight[..., None] > 1e-6, color / np.maximum(weight[..., None], 1e-6), mean).astype(np.float32)

    # Push: back up to full resolution, letting each level overrule the coarser one where it
    # knows something. With confidence c = min(2 * weight, 1) and colour stored as colour * weight,
    #   c * (stored / weight) + (1 - c) * coarser  =  stored * (c / weight) + coarser * (1 - c)
    for color, weight in reversed(levels[1:-1]):
        h, w = weight.shape
        result = cv2.resize(result, (w, h), interpolation=cv2.INTER_LINEAR)
        confidence = np.minimum(weight * 2.0, 1.0)
        gain = confidence / np.maximum(weight, 1e-6)
        result = cv2.multiply(result, cv2.merge([1.0 - confidence] * 3))
        result = cv2.add(result, cv2.multiply(color, cv2.merge([gain] * 3)))
    # Full resolution: weights are 0 or 1 here, so known pixels are simply copied back.
    color, weight = levels[0]
    if len(levels) > 1:
        h, w = weight.shape
        result = cv2.resize(result, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.copyTo(rgb, known, np.ascontiguousarray(result))


class HoleFiller:
    """Hole filling for one fixed camera above a flat ground (the chase camera)."""

    def __init__(self, cam2ego: np.ndarray, K: np.ndarray, width: int, height: int,
                 alpha_threshold: float = 0.10, far: float = 80.0,
                 sky_zenith=(104, 148, 204), sky_horizon=(200, 214, 228)):
        self.alpha_threshold = alpha_threshold
        self.far = far
        self.ground = ground_depth(cam2ego, K, width, height)
        self.is_sky = ~(self.ground < far)
        self._sky_mask = self.is_sky.view(np.uint8)

        # Sky colour by how far above the horizon each pixel looks.
        rays = pixel_rays(K, width, height) @ np.asarray(cam2ego)[:3, :3].T
        elevation = np.arcsin(rays[..., 2] / np.linalg.norm(rays, axis=-1))
        t = np.clip(elevation / np.radians(30.0), 0.0, 1.0)[..., None]
        self.sky = ((1 - t) * np.array(sky_horizon) + t * np.array(sky_zenith)).astype(np.float32)
        self.fallback_depth = np.where(self.is_sky, far, self.ground).astype(np.float32)

    def __call__(self, rgb: np.ndarray, alpha: np.ndarray, depth: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (filled uint8 image, depth with no holes, bool mask of pixels that were real)."""
        valid = alpha >= self.alpha_threshold
        background = pull_push(rgb, valid.astype(np.float32))
        background = cv2.copyTo(self.sky, self._sky_mask, background)
        # Thinly covered pixels are mixed with the fill instead of switching abruptly:
        # out = background + cover * (render - background)
        cover = np.where(valid, alpha, np.float32(0)).astype(np.float32)
        delta = cv2.subtract(rgb, background, dtype=cv2.CV_32F)
        delta = cv2.multiply(delta, cv2.merge([cover] * 3))
        out = cv2.add(background, delta, dtype=cv2.CV_8U)          # rounds and clamps to 0..255
        depth_out = np.where(valid & (depth > 0), depth, self.fallback_depth).astype(np.float32)
        return out, depth_out, valid
