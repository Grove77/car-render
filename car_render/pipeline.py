"""Turns splat renders into finished chase-view frames, offline or live.

    camera set -> splat worker (3D scene) -> render from the chase camera
               -> fill holes -> draw the car -> repaint -> steady against the last frame
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import cv2
import numpy as np

from .compose import EgoCarSprite, HoleFiller, TemporalBlender
from .feeds.base import CameraFeed, ReplayClock
from .geometry import ChaseCamera
from .splat.client import SplatClient, SplatRender
from .timing import StageTimer


@dataclass
class ComposedFrame:
    raw: np.ndarray        # splat render, holes left black
    filled: np.ndarray     # holes filled (or invented) and car drawn: what the repaint model receives
    repainted: np.ndarray  # straight out of the repaint model
    final: np.ndarray      # after the car is redrawn and frames are steadied
    coverage: float        # share of pixels the cameras actually saw


class ViewComposer:
    """Everything between the splat render and the finished frame."""

    def __init__(self, chase: ChaseCamera, repainter, temporal_keep: float = 0.65,
                 redraw_car: bool = True, timer: Optional[StageTimer] = None, inpainter=None):
        self.chase = chase
        self.repainter = repainter
        self.inpainter = inpainter          # optional: invents what no camera saw
        self.redraw_car = redraw_car
        self.timer = timer or StageTimer()
        cam2ego, K, w, h = chase.cam2ego, chase.K, chase.width, chase.height
        self.filler = HoleFiller(cam2ego, K, w, h)
        self.car = EgoCarSprite(cam2ego, K, w, h)
        self.temporal = TemporalBlender(K, w, h, keep=temporal_keep, static_mask=self.car.mask)

    def reset(self) -> None:
        self.temporal.reset()
        if self.inpainter is not None:
            self.inpainter.reset()

    def compose(self, render: SplatRender, cam2global: np.ndarray,
                reference: Optional[np.ndarray] = None) -> ComposedFrame:
        timer = self.timer
        with timer.stage("fill"):
            filled, depth, valid = self.filler(render.rgb, render.alpha, render.depth)
            filled, depth = self.car.paste(filled, depth)
        if self.inpainter is not None:
            with timer.stage("inpaint"):
                # Knowing how the picture moved since the last frame lets the inpainter keep
                # what it invented then, instead of changing its mind every frame.
                flow = self.temporal.flow_from_previous(depth, cam2global)
                filled = self.inpainter(filled, ~valid, flow, protect=self.car.mask)
        with timer.stage("repaint"):
            repainted = self.repainter(filled, reference)
        with timer.stage("steady"):
            final = self.car.paste(repainted, shadow=False) if self.redraw_car else repainted
            final = self.temporal.step(final, filled, depth, cam2global)
        raw = (render.rgb.astype(np.float32) * render.alpha[..., None]).astype(np.uint8)
        return ComposedFrame(raw=raw, filled=filled, repainted=repainted, final=final,
                             coverage=float(valid.mean()))


@dataclass
class LiveFrame:
    index: int
    jpeg: bytes                 # finished chase view
    inset_jpeg: bytes           # front camera, for comparison
    stats: Dict[str, object] = field(default_factory=dict)


class LivePipeline:
    """Plays a feed against the wall clock and publishes the newest finished frame.

    Two threads, neither of which ever waits on a backlog:

    * feed thread: at ``feed_hz`` it takes the newest image of every camera and hands the
      set to the splat worker, which keeps only the most recent one it has not started on.
    * view thread: renders the current 3D scene from where the chase camera is *now*
      (so the view keeps moving between scene updates), composes, and publishes.
    """

    def __init__(self, feed: CameraFeed, splat: SplatClient, composer: ViewComposer,
                 feed_hz: float = 10.0, max_fps: float = 30.0, speed: float = 1.0, loop: bool = True,
                 jpeg_quality: int = 85, input_size=(640, 352),
                 on_frame: Optional[Callable[[LiveFrame], None]] = None):
        self.feed, self.splat, self.composer = feed, splat, composer
        self.chase = composer.chase
        self.feed_hz, self.max_fps, self.loop = feed_hz, max_fps, loop
        self.jpeg_quality = jpeg_quality
        self.input_size = input_size
        self.on_frame = on_frame
        self.clock = ReplayClock(feed.start_us, speed)
        self.timer = composer.timer
        self.latest = None          # type: Optional[LiveFrame]
        self.error = None           # type: Optional[BaseException]
        self._inset = None          # type: Optional[np.ndarray]
        self._reference = None      # type: Optional[np.ndarray]
        self._stop = threading.Event()
        self._clock_lock = threading.Lock()
        self._lap = 0
        self._threads = [threading.Thread(target=self._guard, args=(self._feed_loop,), name="feed", daemon=True),
                         threading.Thread(target=self._guard, args=(self._view_loop,), name="view", daemon=True)]

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        self.clock.restart()
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            if thread.is_alive():
                thread.join(timeout=10)

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def _guard(self, target: Callable[[], None]) -> None:
        try:
            target()
        except BaseException as exc:   # surface thread failures instead of hanging silently
            self.error = exc
            self._stop.set()
            raise

    def _feed_time(self) -> Optional[int]:
        """Current feed time; rewinds the recording when it runs out (or stops if not looping)."""
        with self._clock_lock:     # both threads call this; only one may rewind
            now = self.clock.now_us()
            if now <= self.feed.end_us:
                return now
            if not self.loop:
                self._stop.set()
                return None
            self.clock.restart()
            self._lap += 1
            return self.clock.now_us()

    # ---------------------------------------------------------------- threads

    def _feed_loop(self) -> None:
        period = 1.0 / self.feed_hz
        last_ids = None
        next_tick = time.monotonic()
        while not self._stop.is_set():
            now = self._feed_time()
            if now is None:
                return
            ids = (self._lap,) + self.feed.frame_ids_at(now)
            if ids != last_ids:          # nothing to do until some camera has a new image
                last_ids = ids
                with self.timer.stage("decode"):
                    rig = self.feed.load_rig(now, self.input_size)
                with self.timer.stage("send"):
                    self.splat.update(rig, wait=False)
                front = rig.images[0]
                self._reference = front
                self._inset = cv2.resize(front, (256, 144), interpolation=cv2.INTER_AREA)
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                self._stop.wait(delay)
            else:
                next_tick = time.monotonic()   # fell behind: skip ticks rather than catch up

    def _view_loop(self) -> None:
        chase, composer = self.chase, self.composer
        K, w, h = chase.K, chase.width, chase.height
        min_period = 1.0 / self.max_fps
        index, lap, fps, last_publish = 0, self._lap, 0.0, None
        encode = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        while not self._stop.is_set():
            started = time.monotonic()
            now = self._feed_time()
            if now is None:
                return
            if lap != self._lap:           # the recording jumped back to its start
                lap = self._lap
                composer.reset()
            cam2global = chase.cam2global(self.feed.ego_pose_at(now))
            with self.timer.stage("render"):
                render = self.splat.render(cam2global, K, w, h)
            if render is None or render.stamp_us > now:
                # No scene yet, or only one left over from before the recording rewound
                # (a scene can never be newer than the present otherwise).
                self._stop.wait(0.01)
                continue
            frame = composer.compose(render, cam2global, self._reference)
            with self.timer.stage("encode"):
                ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(frame.final, cv2.COLOR_RGB2BGR), encode)
                inset = self._inset
                inset_jpeg = b""
                if inset is not None:
                    inset_jpeg = cv2.imencode(".jpg", cv2.cvtColor(inset, cv2.COLOR_RGB2BGR), encode)[1].tobytes()

            finished = time.monotonic()
            if last_publish is not None:
                instant = 1.0 / max(finished - last_publish, 1e-6)
                fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant
            last_publish = finished
            stats = {
                "frame": index,
                "fps": round(fps, 1),
                # Age of what is on screen: from the oldest camera exposure used until now.
                "delay_ms": round((now - render.oldest_us) / 1000.0
                                  + (finished - started) * 1000.0 * self.clock.speed, 1),
                "scene_seq": render.seq,
                "scene_build_ms": round(render.build_ms, 1),
                "dropped_camera_sets": render.dropped,
                "coverage": round(frame.coverage, 3),
                "stages_ms": self.timer.smoothed(),
                "feed_time_s": round((now - self.feed.start_us) / 1e6, 2),
                "size": [w, h],
            }
            live = LiveFrame(index=index, jpeg=jpeg.tobytes(), inset_jpeg=inset_jpeg, stats=stats)
            self.latest = live
            if self.on_frame is not None:
                self.on_frame(live)
            index += 1
            spare = min_period - (time.monotonic() - started)
            if spare > 0:
                self._stop.wait(spare)
