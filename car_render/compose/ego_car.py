"""The car itself, which its own cameras never see.

A small hand-built model (body, cabin, wheels, tail lights) is drawn once from the
chase camera and pasted into every frame. The chase camera is fixed to the car, so
the picture of the car never changes.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..geometry import invert_pose

BODY = (214, 217, 222)
GLASS = (38, 48, 62)
TYRE = (26, 26, 28)
LIGHT = (200, 30, 36)

_QUADS = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
_BOTTOM, _TOP, _RIGHT, _FRONT, _LEFT, _REAR = range(6)


def _block(x: Tuple[float, float], half_width: float, z: Tuple[float, float], color,
           top_x: Optional[Tuple[float, float]] = None, top_half_width: Optional[float] = None,
           y_center: float = 0.0, face_colors: Optional[dict] = None):
    """A box, optionally tapered towards the top. Returns (vertices, list of (quad, colour))."""
    tx = top_x or x
    tw = half_width if top_half_width is None else top_half_width
    vertices = np.array([
        [x[0], y_center - half_width, z[0]], [x[1], y_center - half_width, z[0]],
        [x[1], y_center + half_width, z[0]], [x[0], y_center + half_width, z[0]],
        [tx[0], y_center - tw, z[1]], [tx[1], y_center - tw, z[1]],
        [tx[1], y_center + tw, z[1]], [tx[0], y_center + tw, z[1]],
    ], dtype=np.float64)
    faces = [(quad, (face_colors or {}).get(i, color)) for i, quad in enumerate(_QUADS)]
    return vertices, faces


def car_parts(length: float = 4.1, width: float = 1.76, height: float = 1.52, rear_overhang: float = 0.85):
    """Compact hatchback in the ego frame: rear axle at x = 0, ground at z = 0."""
    x0, x1 = -rear_overhang, length - rear_overhang
    hw = width / 2
    wheelbase = length - rear_overhang - 0.66
    glass = {_RIGHT: GLASS, _FRONT: GLASS, _LEFT: GLASS, _REAR: GLASS}
    parts = [
        _block((x0, x1), hw, (0.28, 0.93), BODY, top_x=(x0 + 0.06, x1 - 0.12), top_half_width=hw - 0.04),
        _block((x0 + 0.22, x1 - 1.10), hw - 0.08, (0.93, height), BODY,
               top_x=(x0 + 0.72, x1 - 1.80), top_half_width=hw - 0.22, face_colors=glass),
    ]
    for wheel_x in (0.0, wheelbase):
        for side in (-1, 1):
            parts.append(_block((wheel_x - 0.33, wheel_x + 0.33), 0.10, (0.0, 0.66), TYRE, y_center=side * (hw - 0.08)))
    for side in (-1, 1):
        parts.append(_block((x0 - 0.03, x0 + 0.02), 0.20, (0.70, 0.86), LIGHT, y_center=side * (hw - 0.26)))
    footprint = np.array([[x0 - 0.25, -hw - 0.2, 0], [x1 + 0.25, -hw - 0.2, 0],
                          [x1 + 0.25, hw + 0.2, 0], [x0 - 0.25, hw + 0.2, 0]], dtype=np.float64)
    return parts, footprint


def _rasterize(triangles: Sequence[np.ndarray], colors: Sequence[np.ndarray], width: int, height: int):
    """Z-buffered flat-colour triangles. Each triangle is [3, 3] rows of (u, v, depth)."""
    image = np.zeros((height, width, 3), np.float32)
    zbuf = np.full((height, width), np.inf, np.float32)
    for tri, color in zip(triangles, colors):
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = tri
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-9:
            continue
        u0, u1 = int(max(np.floor(min(ax, bx, cx)), 0)), int(min(np.ceil(max(ax, bx, cx)), width))
        v0, v1 = int(max(np.floor(min(ay, by, cy)), 0)), int(min(np.ceil(max(ay, by, cy)), height))
        if u0 >= u1 or v0 >= v1:
            continue
        px, py = np.meshgrid(np.arange(u0, u1) + 0.5, np.arange(v0, v1) + 0.5)
        wa = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
        wb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
        wc = 1.0 - wa - wb
        inside = (wa >= 0) & (wb >= 0) & (wc >= 0)
        # 1/depth is what varies linearly across the screen.
        depth = 1.0 / (wa / az + wb / bz + wc / cz)
        region = zbuf[v0:v1, u0:u1]
        hit = inside & (depth < region)
        region[hit] = depth[hit]
        image[v0:v1, u0:u1][hit] = color
    return image, zbuf


class EgoCarSprite:
    """Picture of the car as seen by a fixed camera, ready to paste into frames."""

    def __init__(self, cam2ego: np.ndarray, K: np.ndarray, width: int, height: int,
                 supersample: int = 3, shadow_strength: float = 0.45):
        ego2cam = invert_pose(cam2ego)
        Ks = np.array(K, dtype=np.float64)
        Ks[:2] *= supersample
        w, h = width * supersample, height * supersample
        light = np.array([-0.35, 0.30, 0.88])   # sun behind and above, so the visible rear is lit
        light /= np.linalg.norm(light)

        def to_screen(points: np.ndarray) -> np.ndarray:
            pc = points @ ego2cam[:3, :3].T + ego2cam[:3, 3]
            if (pc[:, 2] < 0.1).any():
                raise ValueError("the chase camera must be behind the car with all of it in front of the lens")
            return np.stack([Ks[0, 0] * pc[:, 0] / pc[:, 2] + Ks[0, 2],
                             Ks[1, 1] * pc[:, 1] / pc[:, 2] + Ks[1, 2], pc[:, 2]], axis=1)

        parts, footprint = car_parts()
        triangles, colors = [], []   # type: List[np.ndarray], List[np.ndarray]
        for vertices, faces in parts:
            center = vertices.mean(axis=0)
            screen = to_screen(vertices)
            for quad, color in faces:
                corners = vertices[list(quad)]
                normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
                normal /= np.linalg.norm(normal)
                if np.dot(normal, corners.mean(axis=0) - center) < 0:
                    normal = -normal
                shade = 0.42 + 0.58 * max(float(np.dot(normal, light)), 0.0)
                if color == LIGHT:
                    shade = 1.0          # tail lights glow; they are not lit by the sun
                for tri in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
                    triangles.append(screen[list(tri)])
                    colors.append(np.array(color, np.float32) * shade)

        image, zbuf = _rasterize(triangles, colors, w, h)
        covered = np.isfinite(zbuf)
        size = (width, height)
        self.alpha = cv2.resize(covered.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        premultiplied = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        self.rgb = premultiplied / np.maximum(self.alpha[..., None], 1e-6)
        self.rgb[self.alpha <= 0] = 0
        depth = np.where(covered, zbuf, 0).astype(np.float32)
        depth = cv2.resize(depth, size, interpolation=cv2.INTER_AREA) / np.maximum(self.alpha, 1e-6)
        self.depth = np.where(self.alpha > 0, depth, np.inf).astype(np.float32)
        self.mask = self.alpha > 0.5

        # Soft dark patch on the road under the car.
        shadow = np.zeros((h, w), np.float32)
        cv2.fillConvexPoly(shadow, np.round(to_screen(footprint)[:, :2]).astype(np.int32), 1.0)
        shadow = cv2.resize(shadow, size, interpolation=cv2.INTER_AREA)
        blur = max(int(width * 0.03) | 1, 3)
        self.shadow = cv2.GaussianBlur(shadow, (blur, blur), 0) * shadow_strength

        # Pasting runs twice per frame, so precompute it as  out = image * keep + add  and
        # restrict it to the small rectangle the car and its shadow occupy.
        rows, cols = np.nonzero((self.alpha > 0) | (self.shadow > 0.004))
        self._box = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
        alpha3 = np.repeat(self.alpha[..., None], 3, axis=2)[self._box]
        shadow3 = np.repeat(self.shadow[..., None], 3, axis=2)[self._box]
        self._add = np.ascontiguousarray(self.rgb[self._box] * alpha3, dtype=np.float32)
        self._keep = np.ascontiguousarray(1.0 - alpha3, dtype=np.float32)
        self._keep_shadowed = np.ascontiguousarray((1.0 - alpha3) * (1.0 - shadow3), dtype=np.float32)

    def paste(self, image: np.ndarray, depth: Optional[np.ndarray] = None, shadow: bool = True):
        """Draw the car over a uint8 image. If depth is given, returns (image, depth with the car in it)."""
        out = image.copy()
        keep = self._keep_shadowed if shadow else self._keep
        region = cv2.multiply(np.ascontiguousarray(out[self._box]), keep, dtype=cv2.CV_32F)
        out[self._box] = cv2.add(region, self._add, dtype=cv2.CV_8U)   # rounds and clamps to 0..255
        if depth is None:
            return out
        return out, np.where(self.mask, self.depth, depth).astype(np.float32)
