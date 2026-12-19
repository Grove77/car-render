"""Camera and pose maths shared by every stage. NumPy only.

Conventions
-----------
* Ego frame (nuScenes): x forward, y left, z up, origin on the ground under the
  middle of the rear axle.
* Camera frame (OpenCV): x right, y down, z forward.
* A pose named ``a2b`` is a 4x4 matrix that maps points from frame a to frame b.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


def quat_to_rot(q) -> np.ndarray:
    """Rotation matrix from a (w, x, y, z) quaternion."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rot_to_quat(R) -> np.ndarray:
    """(w, x, y, z) quaternion from a rotation matrix."""
    R = np.asarray(R, dtype=np.float64)
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def make_pose(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def pose_from_quat(translation, rotation_wxyz) -> np.ndarray:
    return make_pose(quat_to_rot(rotation_wxyz), translation)


def invert_pose(T) -> np.ndarray:
    """Inverse of a rigid transform (cheaper and more exact than a general inverse)."""
    T = np.asarray(T, dtype=np.float64)
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def interpolate_pose(T0, T1, alpha: float) -> np.ndarray:
    """Pose between T0 (alpha=0) and T1 (alpha=1): straight line plus shortest rotation."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    q0, q1 = rot_to_quat(T0[:3, :3]), rot_to_quat(T1[:3, :3])
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
    else:
        theta = np.arccos(dot)
        q = (np.sin((1 - alpha) * theta) * q0 + np.sin(alpha * theta) * q1) / np.sin(theta)
    t = (1 - alpha) * np.asarray(T0)[:3, 3] + alpha * np.asarray(T1)[:3, 3]
    return make_pose(quat_to_rot(q), t)


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """camera->world pose of an OpenCV camera at ``eye`` looking at ``target``."""
    eye = np.asarray(eye, dtype=np.float64)
    z = np.asarray(target, dtype=np.float64) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, dtype=np.float64))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return make_pose(np.stack([x, y, z], axis=1), eye)


def intrinsics_from_hfov(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """Pinhole intrinsics with square pixels and the principal point in the image centre."""
    f = 0.5 * width / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])


def scale_intrinsics(K, src_size: Tuple[int, int], dst_size: Tuple[int, int]) -> np.ndarray:
    """Intrinsics after resizing an image from src (w, h) to dst (w, h)."""
    K = np.array(K, dtype=np.float64)
    K[0] *= dst_size[0] / float(src_size[0])
    K[1] *= dst_size[1] / float(src_size[1])
    return K


def pixel_rays(K, width: int, height: int) -> np.ndarray:
    """Camera-frame ray for every pixel centre, scaled so z == 1. Shape [H, W, 3]."""
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return np.stack([x, y, np.ones_like(x)], axis=-1)


def project(points, world2cam, K) -> Tuple[np.ndarray, np.ndarray]:
    """Project [N, 3] world points. Returns pixel coordinates [N, 2] and camera depth [N]."""
    pc = points @ world2cam[:3, :3].T + world2cam[:3, 3]
    z = pc[:, 2]
    safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    uv = np.stack([K[0, 0] * pc[:, 0] / safe + K[0, 2], K[1, 1] * pc[:, 1] / safe + K[1, 2]], axis=1)
    return uv, z


def ground_depth(cam2ground, K, width: int, height: int, ground_z: float = 0.0) -> np.ndarray:
    """Camera depth at which each pixel's ray meets the plane z == ground_z.

    ``cam2ground`` is the camera pose in any frame whose z axis points up. Pixels whose
    rays never reach the plane (at or above the horizon) get ``inf``.
    """
    rays = pixel_rays(K, width, height) @ np.asarray(cam2ground)[:3, :3].T
    dz = rays[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (ground_z - cam2ground[2, 3]) / dz
    depth[~(dz < -1e-6) | (depth <= 0)] = np.inf
    return depth


@dataclass
class ChaseCamera:
    """Virtual third-person camera rigidly attached behind and above the car."""

    back: float = 7.5          # metres behind the rear axle
    up: float = 2.4            # metres above the ground
    look_ahead: float = 10.0   # the camera aims at a point this far ahead of the rear axle
    look_height: float = 0.8
    width: int = 512           # Difix needs multiples of 8
    height: int = 288
    hfov_deg: float = 75.0

    @property
    def cam2ego(self) -> np.ndarray:
        return look_at((-self.back, 0.0, self.up), (self.look_ahead, 0.0, self.look_height))

    @property
    def K(self) -> np.ndarray:
        return intrinsics_from_hfov(self.width, self.height, self.hfov_deg)

    def cam2global(self, ego2global) -> np.ndarray:
        return np.asarray(ego2global, dtype=np.float64) @ self.cam2ego
