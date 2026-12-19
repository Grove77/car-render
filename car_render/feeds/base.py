"""What every camera feed provides, whatever the footage comes from."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# Order DrivingForward was trained with. Do not reorder: its fusion network
# hard-codes which cameras overlap by index.
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_BACK")


@dataclass
class RigFrame:
    """One set of six images with everything needed to place them in 3D."""

    stamp_us: int              # feed time the set was asked for
    images: np.ndarray         # uint8 [6, H, W, 3] RGB, already resized
    K: np.ndarray              # float64 [6, 3, 3] intrinsics of the resized images
    cam2ego: np.ndarray        # float64 [6, 4, 4] camera poses in the reference ego frame
    ego2global: np.ndarray     # float64 [4, 4] reference ego pose
    cam_stamps_us: np.ndarray  # int64 [6] exposure time of each image
    frame_ids: Tuple[int, ...]  # index of each image in its camera's stream

    @property
    def oldest_us(self) -> int:
        return int(self.cam_stamps_us.min())


class CameraFeed:
    """A recorded or live multi-camera source, addressed by feed time in microseconds."""

    start_us = 0
    end_us = 0

    def frame_ids_at(self, t_us: int) -> Tuple[int, ...]:
        """Which image each camera would deliver at t_us (cheap, no decoding)."""
        raise NotImplementedError

    def load_rig(self, t_us: int, size: Tuple[int, int] = (640, 352)) -> RigFrame:
        """Newest image from every camera exposed at or before t_us, resized to (w, h)."""
        raise NotImplementedError

    def ego_pose_at(self, t_us: int) -> np.ndarray:
        """ego->global pose at t_us (the car's odometry)."""
        raise NotImplementedError

    @property
    def duration_s(self) -> float:
        return (self.end_us - self.start_us) / 1e6


class ReplayClock:
    """Maps wall-clock time onto feed time so a recording plays back like a live car."""

    def __init__(self, start_us: int, speed: float = 1.0):
        self.start_us = int(start_us)
        self.speed = speed
        self._t0 = time.monotonic()  # type: Optional[float]

    def restart(self) -> None:
        self._t0 = time.monotonic()

    def now_us(self) -> int:
        return self.start_us + int((time.monotonic() - self._t0) * 1e6 * self.speed)
