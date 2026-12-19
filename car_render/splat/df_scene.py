"""Scene clean-up for the DrivingForward backend (PyTorch; runs in the splat worker).

Two things the network's one-Gaussian-per-pixel output gets wrong from a chase camera:

* At object outlines the predicted depth ramps from the object to whatever is behind it,
  so those pixels turn into streaks hanging in mid-air. ``depth_edge_mask`` finds them.
* The cameras cannot see the road next to and under the car, so it is missing from every
  scene. ``GroundMemory`` keeps road Gaussians from earlier moments and hands back the
  ones that lie where the cameras see nothing now.

Only element-wise tensor operations are used on purpose: no matrix products (cuBLAS).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..geometry import rot_to_quat

KEYS = ("xyz", "rot", "scale", "opacity", "sh")


def near_ground(xyz: torch.Tensor, base: float = 0.3, slope: float = 0.03) -> torch.Tensor:
    """True for points close to the road plane z = 0 of the car frame.

    The tolerance grows with distance, for depth errors and roads that are not flat.
    """
    reach = torch.sqrt(xyz[..., 0] ** 2 + xyz[..., 1] ** 2)
    return xyz[..., 2].abs() < base + slope * reach


def depth_edge_mask(depth: torch.Tensor, threshold: float) -> torch.Tensor:
    """True where depth changes by more than ``threshold`` (relative) within a 3x3 window.

    depth: [N, 1, H, W]. A surface seen at a grazing angle also trips this, which is why
    the caller exempts the road.
    """
    padded = F.pad(depth, (1, 1, 1, 1), mode="replicate")
    near = -F.max_pool2d(-padded, 3, stride=1)
    far = F.max_pool2d(padded, 3, stride=1)
    return (far - near) > threshold * near


def surface_shape(xyz: torch.Tensor, origin: torch.Tensor):
    """Spacing to the neighbouring pixels' points, and how squarely the camera saw each surface.

    xyz: [N, H, W, 3] points of each camera's pixels; origin: [N, 3] camera centres.
    Returns spacing [N, H, W] (metres, larger of the two neighbour distances) and facing
    [N, H, W]: |cos| of the angle between the viewing ray and the surface normal, 1 for a
    surface seen head-on, near 0 for one seen edge-on.
    """
    right = F.pad(xyz[:, :, 1:] - xyz[:, :, :-1], (0, 0, 0, 1), mode="replicate")
    down = F.pad((xyz[:, 1:] - xyz[:, :-1]).permute(0, 3, 1, 2), (0, 0, 0, 1), mode="replicate").permute(0, 2, 3, 1)
    spacing = torch.maximum(right.norm(dim=-1), down.norm(dim=-1))
    normal = torch.stack([
        right[..., 1] * down[..., 2] - right[..., 2] * down[..., 1],
        right[..., 2] * down[..., 0] - right[..., 0] * down[..., 2],
        right[..., 0] * down[..., 1] - right[..., 1] * down[..., 0],
    ], dim=-1)
    ray = xyz - origin[:, None, None, :]
    facing = (normal * ray).sum(dim=-1).abs() / (normal.norm(dim=-1) * ray.norm(dim=-1)).clamp_min(1e-9)
    return spacing, facing


def quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product a * b of (w, x, y, z) quaternions; a: [4], b: [M, 4]."""
    aw, ax, ay, az = a[0], a[1], a[2], a[3]
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=1)


def move(gaussians: Dict[str, torch.Tensor], transform: np.ndarray) -> Dict[str, torch.Tensor]:
    """Gaussians expressed in another frame; ``transform`` maps old coordinates to new."""
    device = gaussians["xyz"].device
    rotation = torch.from_numpy(transform[:3, :3].astype(np.float32)).to(device)
    offset = torch.from_numpy(transform[:3, 3].astype(np.float32)).to(device)
    quat = torch.from_numpy(rot_to_quat(transform[:3, :3]).astype(np.float32)).to(device)
    out = dict(gaussians)
    out["xyz"] = (gaussians["xyz"][:, None, :] * rotation[None, :, :]).sum(dim=-1) + offset
    out["rot"] = F.normalize(quat_multiply(quat, gaussians["rot"]), dim=1)
    return out


class GroundMemory:
    """Road Gaussians from earlier scenes, for the places the cameras cannot see now.

    The road within ``radius`` of the car is divided into square cells. Wherever the
    current scene has road, it replaces what was remembered; remembered Gaussians survive
    only in cells with no current road (next to and under the car, behind other traffic).
    They are dropped once they are further than ``radius`` from the car.
    """

    def __init__(self, radius: float = 12.0, cell: float = 0.25, max_points: int = 600000,
                 max_gap_s: float = 2.0):
        self.radius = float(radius)
        self.cell = float(cell)
        self.max_points = int(max_points)
        self.max_gap_s = float(max_gap_s)
        self._n = int(np.ceil(2 * self.radius / self.cell))
        self.reset()

    def reset(self) -> None:
        self._mem = None            # Gaussians in the car frame of the last update
        self._pose = None           # that frame's ego -> global pose
        self._stamp_us = None

    def __len__(self) -> int:
        return 0 if self._mem is None else int(self._mem["xyz"].shape[0])

    def _cells(self, xyz: torch.Tensor) -> torch.Tensor:
        ix = ((xyz[:, 0] + self.radius) / self.cell).floor().long().clamp_(0, self._n - 1)
        iy = ((xyz[:, 1] + self.radius) / self.cell).floor().long().clamp_(0, self._n - 1)
        return ix * self._n + iy

    def _inside(self, xyz: torch.Tensor) -> torch.Tensor:
        return (xyz[:, 0] ** 2 + xyz[:, 1] ** 2) < self.radius ** 2

    def update(self, current: Dict[str, torch.Tensor], ego2global: np.ndarray,
               stamp_us: int) -> Optional[Dict[str, torch.Tensor]]:
        """Take in the newest scene (car frame). Returns remembered road for the unseen cells."""
        ego2global = np.asarray(ego2global, dtype=np.float64)
        xyz = current["xyz"]
        ground = near_ground(xyz, base=0.25, slope=0.02) & self._inside(xyz)

        n = self._n
        seen = torch.zeros(n * n, dtype=torch.bool, device=xyz.device)
        seen[self._cells(xyz[ground])] = True
        # One cell of margin, so that old and new road do not overlap along the boundary.
        seen = F.max_pool2d(seen.view(1, 1, n, n).float(), 3, stride=1, padding=1).view(-1) > 0

        if self._mem is not None:
            gap_s = (int(stamp_us) - self._stamp_us) / 1e6
            if gap_s < 0 or gap_s > self.max_gap_s:
                self.reset()        # the recording rewound or jumped: the old road is elsewhere

        kept = None
        if self._mem is not None:
            old = move(self._mem, np.linalg.inv(ego2global) @ self._pose)
            keep = self._inside(old["xyz"]) & ~seen[self._cells(old["xyz"])]
            if bool(keep.any()):
                kept = {k: old[k][keep] for k in KEYS}
                count = kept["xyz"].shape[0]
                if count > self.max_points:             # thin evenly rather than forget a region
                    step = -(-count // self.max_points)
                    kept = {k: v[::step] for k, v in kept.items()}

        fresh = {k: current[k][ground] for k in KEYS}
        # Colour that depends on the viewing direction is tied to the frame it was predicted
        # in; remembered Gaussians keep only the direction-independent part.
        fresh["sh"] = fresh["sh"].clone()
        fresh["sh"][:, 1:, :] = 0
        mem = fresh if kept is None else {k: torch.cat([kept[k], fresh[k]]) for k in KEYS}
        self._mem, self._pose, self._stamp_us = mem, ego2global.copy(), int(stamp_us)
        return kept
