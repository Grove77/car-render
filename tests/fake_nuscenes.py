"""A tiny synthetic dataset in nuScenes' on-disk format.

A car drives along a flat, procedurally painted road under a plain sky. Because the
world is a known function, tests can compute exactly what any camera should see,
including the virtual chase camera.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from car_render.feeds.base import CAMERAS
from car_render.geometry import intrinsics_from_hfov, make_pose, pixel_rays, rot_to_quat

SIZE = (320, 176)
# (yaw in degrees, position in the ego frame, horizontal field of view)
RIG = {
    "CAM_FRONT": (0.0, (1.7, 0.0, 1.5), 70.0),
    "CAM_FRONT_LEFT": (55.0, (1.5, 0.5, 1.5), 70.0),
    "CAM_FRONT_RIGHT": (-55.0, (1.5, -0.5, 1.5), 70.0),
    "CAM_BACK_LEFT": (110.0, (1.0, 0.5, 1.5), 70.0),
    "CAM_BACK_RIGHT": (-110.0, (1.0, -0.5, 1.5), 70.0),
    "CAM_BACK": (180.0, (0.0, 0.0, 1.5), 110.0),
}
# Camera axes (x right, y down, z forward) expressed in ego axes (x forward, y left, z up).
_CAM_AXES = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def _yaw(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def cam2ego(channel: str) -> np.ndarray:
    yaw_deg, position, _ = RIG[channel]
    return make_pose(_yaw(np.radians(yaw_deg)) @ _CAM_AXES, position)


def intrinsics(channel: str) -> np.ndarray:
    return intrinsics_from_hfov(SIZE[0], SIZE[1], RIG[channel][2])


def ego_pose(t: float, speed: float = 8.0, yaw_rate: float = 0.03) -> np.ndarray:
    """Gentle left-hand arc starting at the origin heading along +x."""
    heading = yaw_rate * t
    radius = speed / yaw_rate
    return make_pose(_yaw(heading), (radius * np.sin(heading), radius * (1 - np.cos(heading)), 0.0))


def ground_color(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Colour of the ground at world position (x, y): road, lane markings, verges."""
    color = np.empty(x.shape + (3,), np.float32)
    color[...] = (92, 92, 98)                                        # asphalt
    patch = ((np.floor(x / 4.0) + np.floor(y / 4.0)) % 2 == 0)
    color[patch] = (104, 104, 110)                                   # large repair patches
    dashed = (np.abs(np.abs(y - 3.0) - 1.8) < 0.25) & ((x % 6.0) < 3.0)
    color[dashed] = (235, 235, 225)                                  # lane lines either side of y = 3
    verge = np.abs(y - 3.0) > 7.0
    color[verge] = np.where(patch[verge][:, None], (70, 130, 60), (84, 150, 72))
    return color


def render_view(cam2global: np.ndarray, K: np.ndarray, width: int, height: int) -> np.ndarray:
    """Exact image of the synthetic world from any camera."""
    rays = pixel_rays(K, width, height) @ cam2global[:3, :3].T
    origin = cam2global[:3, 3]
    down = rays[..., 2] < -1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(down, -origin[2] / rays[..., 2], 0.0)
    hit = origin + t[..., None] * rays
    image = np.empty((height, width, 3), np.float32)
    image[...] = (150, 190, 235)                                      # sky
    far = np.hypot(hit[..., 0] - origin[0], hit[..., 1] - origin[1]) > 150.0
    ground = down & ~far
    image[ground] = ground_color(hit[..., 0][ground], hit[..., 1][ground])
    return image.astype(np.uint8)


def write_dataset(root: Path, seconds: float = 2.5, hz: float = 12.0, version: str = "v1.0-mini") -> dict:
    root = Path(root)
    (root / version).mkdir(parents=True, exist_ok=True)
    frames = int(seconds * hz)
    base_us = 1_532_402_927_000_000
    scene_token = "scene0"
    keyframe_every = 6

    sensors, calibrated, ego_poses, sample_data, samples = [], [], [], [], []
    for c, channel in enumerate(CAMERAS):
        _, position, _ = RIG[channel]
        sensors.append({"token": "sensor%d" % c, "channel": channel, "modality": "camera"})
        calibrated.append({
            "token": "calib%d" % c, "sensor_token": "sensor%d" % c, "translation": list(position),
            "rotation": rot_to_quat(cam2ego(channel)[:3, :3]).tolist(),
            "camera_intrinsic": intrinsics(channel).tolist(),
        })
    # A lidar entry, which the feed must ignore.
    sensors.append({"token": "sensor_lidar", "channel": "LIDAR_TOP", "modality": "lidar"})
    calibrated.append({"token": "calib_lidar", "sensor_token": "sensor_lidar", "translation": [1.0, 0.0, 1.8],
                       "rotation": [1.0, 0.0, 0.0, 0.0], "camera_intrinsic": []})

    keyframes = list(range(0, frames, keyframe_every))
    for k, frame in enumerate(keyframes):
        samples.append({
            "token": "sample%d" % k, "scene_token": scene_token,
            "timestamp": base_us + int(frame * 1e6 / hz),
            "prev": "sample%d" % (k - 1) if k else "", "next": "sample%d" % (k + 1) if k + 1 < len(keyframes) else "",
        })
    # A sample of some other scene, which must not leak into this one.
    samples.append({"token": "other_sample", "scene_token": "other_scene", "timestamp": base_us, "prev": "", "next": ""})

    for c, channel in enumerate(CAMERAS):
        folder_by_kind = {True: "samples", False: "sweeps"}
        for frame in range(frames):
            t = frame / hz + c * 0.008                      # cameras fire one after another
            pose = ego_pose(t)
            token = "data_%d_%d" % (c, frame)
            is_key = frame % keyframe_every == 0
            filename = "%s/%s/%s_%04d.jpg" % (folder_by_kind[is_key], channel, channel, frame)
            path = root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            image = render_view(pose @ cam2ego(channel), intrinsics(channel), SIZE[0], SIZE[1])
            cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 96])
            ego_poses.append({"token": "pose_" + token, "timestamp": base_us + int(t * 1e6),
                              "translation": pose[:3, 3].tolist(), "rotation": rot_to_quat(pose[:3, :3]).tolist()})
            sample_data.append({
                "token": token, "sample_token": "sample%d" % (frame // keyframe_every),
                "ego_pose_token": "pose_" + token, "calibrated_sensor_token": "calib%d" % c,
                "filename": filename, "fileformat": "jpg", "timestamp": base_us + int(t * 1e6),
                "is_key_frame": is_key, "width": SIZE[0], "height": SIZE[1],
                "prev": "data_%d_%d" % (c, frame - 1) if frame else "",
                "next": "data_%d_%d" % (c, frame + 1) if frame + 1 < frames else "",
            })
    ego_poses.append({"token": "pose_lidar", "timestamp": base_us, "translation": [0.0, 0.0, 0.0],
                      "rotation": [1.0, 0.0, 0.0, 0.0]})
    sample_data.append({"token": "data_lidar", "sample_token": "sample0", "ego_pose_token": "pose_lidar",
                        "calibrated_sensor_token": "calib_lidar", "filename": "samples/LIDAR_TOP/0.pcd.bin",
                        "fileformat": "pcd", "timestamp": base_us, "is_key_frame": True, "width": 0, "height": 0,
                        "prev": "", "next": ""})

    scenes = [{"token": scene_token, "name": "scene-0001", "description": "synthetic road",
               "nbr_samples": len(keyframes), "first_sample_token": "sample0",
               "last_sample_token": "sample%d" % (len(keyframes) - 1), "log_token": "log0"}]
    tables = {"scene": scenes, "sample": samples, "sensor": sensors, "calibrated_sensor": calibrated,
              "ego_pose": ego_poses, "sample_data": sample_data}
    for name, rows in tables.items():
        with open(str(root / version / (name + ".json")), "w") as f:
            json.dump(rows, f)
    return {"frames": frames, "hz": hz, "base_us": base_us}
