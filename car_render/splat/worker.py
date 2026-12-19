"""Splat worker process: owns the 3D model and answers render requests.

Started by ``SplatClient`` as ``python -m car_render.splat.worker`` under the
DrivingForward interpreter. Talks ``car_render.ipc`` messages on stdin/stdout.

Requests
  init    backend name and options              -> ok
  update  six images + calibration + ego pose   -> scene rebuilt (wait) or queued (no wait)
  render  camera pose in the global frame       -> rgb, alpha, depth of the newest scene
  close                                         -> ok, then exit

A queued update is built on a background thread while renders keep being served from
the previous scene. If updates arrive faster than they can be built, only the newest
waits: old camera frames are dropped, never queued up.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time
import traceback

import numpy as np

from .. import ipc


def _make_backend(name: str, options: dict):
    if name == "ipm":
        from .ipm_backend import IpmBackend
        return IpmBackend(**options)
    if name == "drivingforward":
        from .df_model import DrivingForwardBackend
        return DrivingForwardBackend(**options)
    raise ValueError("unknown splat backend %r (expected 'drivingforward' or 'ipm')" % name)


class _Worker:
    def __init__(self):
        self.backend = None
        self.scene = None          # dict: data, ego2global, stamp_us, oldest_us, seq, build_ms
        self.seq = 0
        self.build_error = None
        self.dropped = 0
        self._pending = None
        self._cond = threading.Condition()
        self._build_lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._build_loop, name="splat-build", daemon=True)
        self._thread.start()

    # --------------------------------------------------------------- building

    def _build(self, header: dict, arrays: dict) -> dict:
        with self._build_lock:
            start = time.perf_counter()
            ego2global = np.array(arrays["ego2global"], dtype=np.float64)
            data = self.backend.build(arrays["images"], arrays["K"], arrays["cam2ego"],
                                      ego2global=ego2global, stamp_us=int(header["stamp_us"]))
            build_ms = (time.perf_counter() - start) * 1000.0
            self.seq += 1
            scene = {
                "data": data,
                "ego2global": ego2global,
                "stamp_us": int(header["stamp_us"]),
                "oldest_us": int(header["oldest_us"]),
                "seq": self.seq,
                "build_ms": build_ms,
            }
            self.scene = scene     # one reference swap; renders in flight keep the old scene
            return scene

    def _build_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and self._running:
                    self._cond.wait()
                if not self._running:
                    return
                header, arrays = self._pending
                self._pending = None
            try:
                self._build(header, arrays)
                self.build_error = None
            except Exception:
                self.build_error = traceback.format_exc()
                sys.stderr.write(self.build_error)
                sys.stderr.flush()

    # --------------------------------------------------------------- requests

    def handle(self, header: dict, arrays: dict):
        op = header.get("op")
        if op == "init":
            self.backend = _make_backend(header["backend"], header.get("options") or {})
            return {"info": self.backend.describe()}, {}
        if op == "close":
            with self._cond:
                self._running = False
                self._cond.notify_all()
            return {}, {}
        if self.backend is None:
            raise RuntimeError("the first request must be 'init'")

        if op == "update":
            if header.get("wait", True):
                scene = self._build(header, arrays)
                return {"seq": scene["seq"], "build_ms": scene["build_ms"]}, {}
            with self._cond:
                if self._pending is not None:
                    self.dropped += 1
                # Copy: the arrays are views into a buffer owned by this request.
                self._pending = (header, {k: np.array(v) for k, v in arrays.items()})
                self._cond.notify_all()
            return {"queued": True, "dropped": self.dropped}, {}

        if op == "render":
            scene = self.scene
            if scene is None:
                return {"empty": True, "build_error": self.build_error}, {}
            start = time.perf_counter()
            cam2scene = np.linalg.inv(scene["ego2global"]) @ np.asarray(arrays["cam2global"], dtype=np.float64)
            rgb, alpha, depth = self.backend.render(
                scene["data"], cam2scene, np.asarray(arrays["K"], dtype=np.float64),
                int(header["width"]), int(header["height"]))
            reply = {
                "empty": False,
                "seq": scene["seq"],
                "stamp_us": scene["stamp_us"],
                "oldest_us": scene["oldest_us"],
                "build_ms": scene["build_ms"],
                "render_ms": (time.perf_counter() - start) * 1000.0,
                "dropped": self.dropped,
                "build_error": self.build_error,
            }
            return reply, {"rgb": rgb, "alpha": alpha, "depth": depth}

        raise ValueError("unknown request %r" % op)


def main() -> int:
    # Keep the message stream clean: libraries that print (PyTorch, CUDA, upstream code)
    # must not write into it. Messages go to a private copy of stdout and everything
    # else that targets stdout is sent to stderr.
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    inp = os.fdopen(os.dup(0), "rb")
    # If native code crashes (CUDA, the rasterizer), at least say where Python was.
    faulthandler.enable(file=sys.stderr, all_threads=True)

    worker = _Worker()
    while True:
        message = ipc.read_msg(inp)
        if message is None:
            return 0          # parent went away
        header, arrays = message
        try:
            reply, reply_arrays = worker.handle(header, arrays)
            reply["ok"] = True
        except Exception:
            reply, reply_arrays = {"ok": False, "error": traceback.format_exc()}, {}
        reply["id"] = header.get("id")
        ipc.write_msg(out, reply, reply_arrays)
        if header.get("op") == "close":
            return 0


if __name__ == "__main__":
    sys.exit(main())
