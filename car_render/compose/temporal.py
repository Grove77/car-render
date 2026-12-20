"""Keep consecutive repainted frames from flickering.

The repaint model invents detail independently for every frame. Here the previous
output is moved to where it should be now (using this frame's depth and how far the
camera travelled) and mixed with the new output, wherever the two frames show the
same thing.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from ..geometry import invert_pose, pixel_rays


class TemporalBlender:
    def __init__(self, K: np.ndarray, width: int, height: int, keep: float = 0.65,
                 tolerance: float = 28.0, static_mask: Optional[np.ndarray] = None):
        """
        keep        share of the previous frame kept where both frames agree (0 disables blending)
        tolerance   mean colour difference (0..255) above which the previous frame is ignored
        static_mask pixels that do not move in the image (the pasted car)
        """
        self.K = np.asarray(K, dtype=np.float64)
        self.keep = keep
        self.tolerance = tolerance
        self.static_mask = static_mask
        self._shape = (height, width)
        self._rays = pixel_rays(self.K, width, height).reshape(-1, 3).astype(np.float32)
        u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        self._identity = (u, v)
        self.reset()

    def reset(self) -> None:
        self._prev_out = None
        self._prev_guide = None
        self._prev_cam2global = None

    def step(self, out: np.ndarray, guide: np.ndarray, depth: np.ndarray, cam2global: np.ndarray) -> np.ndarray:
        """
        out         this frame's repainted image, uint8
        guide       this frame's image before repainting (used to tell whether content changed)
        depth       camera depth for every pixel, no holes
        cam2global  camera pose
        """
        cam2global = np.asarray(cam2global, dtype=np.float64)
        if self._prev_out is None or self.keep <= 0:
            self._remember(out, guide, cam2global)
            return out

        map_x, map_y, usable = self._mapping(depth, cam2global)
        prev_out = cv2.remap(self._prev_out, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        prev_guide = cv2.remap(self._prev_guide, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Trust the previous frame only where the scene looks the same as it did then.
        difference = cv2.cvtColor(cv2.absdiff(prev_guide, guide), cv2.COLOR_RGB2GRAY).astype(np.float32)
        agreement = np.clip((self.tolerance - difference) * np.float32(2.0 / self.tolerance), 0.0, 1.0)
        agreement[~usable] = 0
        weight = cv2.blur(agreement, (5, 5)) * np.float32(self.keep)
        # blended = out + weight * (previous - out)
        delta = cv2.subtract(prev_out, out, dtype=cv2.CV_32F)
        delta = cv2.multiply(delta, cv2.merge([weight] * 3))
        blended = cv2.add(out, delta, dtype=cv2.CV_8U)              # rounds and clamps to 0..255
        self._remember(blended, guide, cam2global)
        return blended

    def flow_from_previous(self, depth: np.ndarray, cam2global: np.ndarray):
        """Where each pixel of this view was in the previous frame.

        Returns (map_x, map_y, usable): ``cv2.remap(previous, map_x, map_y, ...)`` moves any
        picture of the previous frame into this view, and ``usable`` marks the pixels that
        were inside the previous frame. None before the first frame. Works with blending
        switched off as well.
        """
        if self._prev_out is None:
            return None
        return self._mapping(depth, np.asarray(cam2global, dtype=np.float64))

    def _mapping(self, depth: np.ndarray, cam2global: np.ndarray):
        # Where was each of this frame's pixels in the previous frame?
        # A pixel with ray r and depth d is the point d * r; in the previous camera it is
        # d * (R r) + t. Everything below is float32 and one pass per image for speed.
        cur2prev = (invert_pose(self._prev_cam2global) @ cam2global).astype(np.float32)
        h, w = self._shape
        d = depth.reshape(-1)
        rotated = self._rays @ cur2prev[:3, :3].T
        z = rotated[:, 2] * d + cur2prev[2, 3]
        inv_z = 1.0 / np.where(z > 0.05, z, np.float32(1.0))
        # Pixel centres sit at +0.5 in our convention and at integers in OpenCV's.
        fx, fy, cx, cy = (np.float32(v) for v in (self.K[0, 0], self.K[1, 1], self.K[0, 2] - 0.5, self.K[1, 2] - 0.5))
        map_x = ((rotated[:, 0] * d + cur2prev[0, 3]) * inv_z * fx + cx).reshape(h, w)
        map_y = ((rotated[:, 1] * d + cur2prev[1, 3]) * inv_z * fy + cy).reshape(h, w)
        # Up to half a pixel outside still belongs to the border pixel (and rounding puts the
        # outermost row and column a hair outside when the camera has not moved).
        usable = ((z.reshape(h, w) > 0.05) & (map_x >= -0.5) & (map_x <= w - 0.5)
                  & (map_y >= -0.5) & (map_y <= h - 0.5))
        if self.static_mask is not None:
            np.copyto(map_x, self._identity[0], where=self.static_mask)
            np.copyto(map_y, self._identity[1], where=self.static_mask)
            usable |= self.static_mask
        return map_x, map_y, usable

    def _remember(self, out: np.ndarray, guide: np.ndarray, cam2global: np.ndarray) -> None:
        self._prev_out = out
        self._prev_guide = guide
        self._prev_cam2global = cam2global
