"""CPU stand-in for DrivingForward: paint the camera images onto a flat road.

Every pixel whose ray goes down is dropped on the ground plane ("inverse perspective
mapping"); everything else lands on a far vertical wall around the car. Cars and
buildings come out smeared, but the geometry conventions are exactly those of the real
backend, so the whole pipeline can run and be tested on a machine without a GPU.
"""
from __future__ import annotations

import numpy as np


class IpmBackend:
    name = "ipm"

    def __init__(self, max_ground_range: float = 60.0, backdrop_radius: float = 45.0,
                 stride: int = 1, max_point_px: int = 3):
        self.max_ground_range = max_ground_range
        self.backdrop_radius = backdrop_radius
        self.stride = max(int(stride), 1)
        self.max_point_px = max_point_px

    def describe(self) -> dict:
        return {"backend": self.name}

    def build(self, images: np.ndarray, K: np.ndarray, cam2ego: np.ndarray,
              ego2global=None, stamp_us=None) -> dict:
        points, colors, sizes = [], [], []
        n, h, w, _ = images.shape
        s = self.stride
        u, v = np.meshgrid(np.arange(s // 2, w, s) + 0.5, np.arange(s // 2, h, s) + 0.5)
        for i in range(n):
            fx, fy, cx, cy = K[i, 0, 0], K[i, 1, 1], K[i, 0, 2], K[i, 1, 2]
            rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1).reshape(-1, 3)
            d = rays @ cam2ego[i, :3, :3].T            # ray directions in the ego frame, camera z == 1
            o = cam2ego[i, :3, 3]

            with np.errstate(divide="ignore", invalid="ignore"):
                t_ground = np.where(d[:, 2] < -1e-6, -o[2] / d[:, 2], np.inf)
            hit = o + t_ground[:, None].clip(0, 1e6) * d
            on_ground = np.isfinite(t_ground) & (np.hypot(hit[:, 0], hit[:, 1]) < self.max_ground_range)

            # Remaining rays meet a cylinder of radius R around the car: |o_xy + t d_xy| = R.
            a = d[:, 0] ** 2 + d[:, 1] ** 2
            b = 2 * (o[0] * d[:, 0] + o[1] * d[:, 1])
            c = o[0] ** 2 + o[1] ** 2 - self.backdrop_radius ** 2
            with np.errstate(divide="ignore", invalid="ignore"):
                t_wall = (-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
            t_wall = np.where(np.isfinite(t_wall), t_wall, 1e4)

            t = np.where(on_ground, t_ground, t_wall)
            p = o + t[:, None] * d
            # Road seen at a shallow angle is stretched along the ray; grow those points.
            grazing = np.abs(d[:, 2]) / np.linalg.norm(d, axis=1)
            stretch = np.where(on_ground, np.minimum(1.0 / np.maximum(grazing, 1e-3), 4.0), 1.0)

            # The car's own body shows up at the image borders; do not paint it on the road.
            own_car = on_ground & (p[:, 0] > -1.3) & (p[:, 0] < 3.7) & (np.abs(p[:, 1]) < 1.15)
            keep = ~own_car
            points.append(p[keep])
            colors.append(images[i, s // 2::s, s // 2::s].reshape(-1, 3)[keep])
            sizes.append((t * s / fx * stretch)[keep])
        return {
            "xyz": np.concatenate(points).astype(np.float32),
            "rgb": np.concatenate(colors),
            "size": np.concatenate(sizes).astype(np.float32),
        }

    def render(self, scene: dict, cam2scene: np.ndarray, K: np.ndarray, width: int, height: int):
        scene2cam = np.linalg.inv(cam2scene)
        pc = scene["xyz"] @ scene2cam[:3, :3].T.astype(np.float32) + scene2cam[:3, 3].astype(np.float32)
        z = pc[:, 2]
        front = z > 0.2
        pc, z, rgb, size = pc[front], z[front], scene["rgb"][front], scene["size"][front]
        px = np.floor(K[0, 0] * pc[:, 0] / z + K[0, 2]).astype(np.int64)
        py = np.floor(K[1, 1] * pc[:, 1] / z + K[1, 2]).astype(np.int64)
        radius = np.clip(np.rint(0.5 * size * K[0, 0] / z), 0, self.max_point_px).astype(np.int64)

        # Each point covers a (2r+1)^2 square. Collect every covered pixel, then write far
        # to near so the nearest point wins (NumPy keeps the last write to an index).
        idx_parts, z_parts, src_parts = [], [], []
        source = np.arange(len(z))
        for r in range(self.max_point_px + 1):
            sel = radius >= r
            if not sel.any():
                break
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue   # inner squares were added by smaller r
                    x, y = px[sel] + dx, py[sel] + dy
                    ok = (x >= 0) & (x < width) & (y >= 0) & (y < height)
                    idx_parts.append((y[ok] * width + x[ok]))
                    z_parts.append(z[sel][ok])
                    src_parts.append(source[sel][ok])
        out_rgb = np.zeros((height * width, 3), dtype=np.uint8)
        out_alpha = np.zeros(height * width, dtype=np.uint8)
        out_depth = np.zeros(height * width, dtype=np.float32)
        if idx_parts:
            idx, zz, src = np.concatenate(idx_parts), np.concatenate(z_parts), np.concatenate(src_parts)
            order = np.argsort(-zz, kind="stable")
            idx, zz, src = idx[order], zz[order], src[order]
            out_rgb[idx] = rgb[src]
            out_alpha[idx] = 255
            out_depth[idx] = zz
        return (out_rgb.reshape(height, width, 3), out_alpha.reshape(height, width),
                out_depth.reshape(height, width))
