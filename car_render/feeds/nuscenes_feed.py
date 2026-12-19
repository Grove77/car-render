"""nuScenes scenes as a six-camera feed, read straight from the JSON tables.

The nuScenes devkit is not used: it loads lidar and map tables this project never
touches, and it does not install cleanly next to DrivingForward's old PyTorch.
"""
from __future__ import annotations

import bisect
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import cv2
import numpy as np

from ..geometry import interpolate_pose, invert_pose, pose_from_quat, scale_intrinsics
from .base import CAMERAS, CameraFeed, RigFrame


@dataclass
class _CamFrame:
    timestamp_us: int
    path: Path
    ego2global: np.ndarray
    cam2ego: np.ndarray
    K: np.ndarray
    size: Tuple[int, int]


def _load_table(root: Path, version: str, name: str) -> list:
    path = root / version / (name + ".json")
    if not path.exists():
        raise FileNotFoundError(
            "%s not found. Expected a nuScenes folder with %s/ and samples/ inside %s" % (path, version, root)
        )
    with open(str(path), "r") as f:
        return json.load(f)


def list_scenes(dataroot: Union[str, Path], version: str = "v1.0-mini") -> List[dict]:
    """Name, description and length of every scene, in table order."""
    scenes = _load_table(Path(dataroot), version, "scene")
    return [{"index": i, "name": s["name"], "description": s.get("description", ""), "samples": s["nbr_samples"]}
            for i, s in enumerate(scenes)]


class NuScenesFeed(CameraFeed):
    """One nuScenes scene. Cameras run at about 12 Hz and are not synchronised."""

    def __init__(self, dataroot: Union[str, Path], scene: Union[int, str] = 0, version: str = "v1.0-mini",
                 compensate_ego_motion: bool = True, decode_threads: int = 6):
        self.root = Path(dataroot)
        self.compensate_ego_motion = compensate_ego_motion
        self._pool = ThreadPoolExecutor(max_workers=decode_threads)

        scenes = _load_table(self.root, version, "scene")
        record = self._pick_scene(scenes, scene)
        self.name = record["name"]
        self.description = record.get("description", "")

        sensors = {s["token"]: s["channel"] for s in _load_table(self.root, version, "sensor")}
        calibrated = {c["token"]: c for c in _load_table(self.root, version, "calibrated_sensor")}
        ego_poses = {p["token"]: p for p in _load_table(self.root, version, "ego_pose")}
        sample_data = {d["token"]: d for d in _load_table(self.root, version, "sample_data")}

        # Each camera's images form a linked list. Find its head inside this scene's first
        # sample, then follow "next" until the chain leaves the scene.
        scene_samples = {s["token"] for s in _load_table(self.root, version, "sample")
                         if s["scene_token"] == record["token"]}
        heads = {}
        for d in sample_data.values():
            if d["sample_token"] == record["first_sample_token"] and d["is_key_frame"]:
                channel = sensors[calibrated[d["calibrated_sensor_token"]]["sensor_token"]]
                if channel in CAMERAS:
                    heads[channel] = d
        missing = [c for c in CAMERAS if c not in heads]
        if missing:
            raise ValueError("scene %s has no images for %s" % (self.name, ", ".join(missing)))

        self._frames = {}   # type: Dict[str, List[_CamFrame]]
        self._stamps = {}   # type: Dict[str, List[int]]
        for channel in CAMERAS:
            frames = []
            d = heads[channel]
            while d is not None and d["sample_token"] in scene_samples:
                cs = calibrated[d["calibrated_sensor_token"]]
                pose = ego_poses[d["ego_pose_token"]]
                frames.append(_CamFrame(
                    timestamp_us=int(d["timestamp"]),
                    path=self.root / d["filename"],
                    ego2global=pose_from_quat(pose["translation"], pose["rotation"]),
                    cam2ego=pose_from_quat(cs["translation"], cs["rotation"]),
                    K=np.array(cs["camera_intrinsic"], dtype=np.float64),
                    size=(int(d["width"]), int(d["height"])),
                ))
                d = sample_data.get(d["next"]) if d["next"] else None
            frames.sort(key=lambda f: f.timestamp_us)
            self._frames[channel] = frames
            self._stamps[channel] = [f.timestamp_us for f in frames]

        # Start once every camera has delivered an image; stop when the first one runs out.
        self.start_us = max(s[0] for s in self._stamps.values())
        self.end_us = min(s[-1] for s in self._stamps.values())

        # Odometry: ego poses of all cameras merged into one time-ordered track.
        track = sorted(((f.timestamp_us, f.ego2global) for fs in self._frames.values() for f in fs),
                       key=lambda item: item[0])
        self._pose_stamps = [t for t, _ in track]
        self._poses = [p for _, p in track]

    @staticmethod
    def _pick_scene(scenes: list, scene: Union[int, str]) -> dict:
        if isinstance(scene, str) and not scene.lstrip("-").isdigit():
            for s in scenes:
                if s["name"] == scene:
                    return s
            raise ValueError("no scene named %r. Available: %s" % (scene, ", ".join(s["name"] for s in scenes)))
        index = int(scene)
        if not -len(scenes) <= index < len(scenes):
            raise ValueError("scene index %d out of range: the dataset has %d scenes" % (index, len(scenes)))
        return scenes[index]

    # ------------------------------------------------------------------ queries

    def frame_ids_at(self, t_us: int) -> Tuple[int, ...]:
        return tuple(max(bisect.bisect_right(self._stamps[c], t_us) - 1, 0) for c in CAMERAS)

    def ego_pose_at(self, t_us: int) -> np.ndarray:
        i = bisect.bisect_right(self._pose_stamps, t_us)
        if i <= 0:
            return self._poses[0]
        if i >= len(self._poses):
            return self._poses[-1]
        t0, t1 = self._pose_stamps[i - 1], self._pose_stamps[i]
        if t1 == t0:
            return self._poses[i]
        return interpolate_pose(self._poses[i - 1], self._poses[i], (t_us - t0) / float(t1 - t0))

    def _decode(self, frame: _CamFrame, size: Tuple[int, int]) -> np.ndarray:
        bgr = cv2.imread(str(frame.path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError("cannot read image %s" % frame.path)
        if (bgr.shape[1], bgr.shape[0]) != size:
            bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def load_rig(self, t_us: int, size: Tuple[int, int] = (640, 352)) -> RigFrame:
        ids = self.frame_ids_at(t_us)
        frames = [self._frames[c][i] for c, i in zip(CAMERAS, ids)]
        images = np.stack(list(self._pool.map(lambda f: self._decode(f, size), frames)))

        # The cameras fire at different moments while the car moves. Express every camera in
        # the ego frame of the front camera's exposure so the six views agree in 3D.
        reference = frames[0].ego2global
        global2ref = invert_pose(reference)
        cam2ego = []
        for f in frames:
            if self.compensate_ego_motion:
                cam2ego.append(global2ref @ f.ego2global @ f.cam2ego)
            else:
                cam2ego.append(f.cam2ego)

        return RigFrame(
            stamp_us=int(t_us),
            images=images,
            K=np.stack([scale_intrinsics(f.K, f.size, size) for f in frames]),
            cam2ego=np.stack(cam2ego),
            ego2global=reference,
            cam_stamps_us=np.array([f.timestamp_us for f in frames], dtype=np.int64),
            frame_ids=ids,
        )
