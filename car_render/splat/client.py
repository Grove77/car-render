"""Main-process handle on the splat worker."""
from __future__ import annotations

import collections
import subprocess
import sys
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import ipc, paths
from ..feeds.base import RigFrame


@dataclass
class SplatRender:
    rgb: np.ndarray        # uint8 [H, W, 3], straight (not premultiplied) colour
    alpha: np.ndarray      # float32 [H, W] coverage in 0..1
    depth: np.ndarray      # float32 [H, W] camera depth in metres, 0 where nothing was drawn
    seq: int               # which scene build this came from
    stamp_us: int          # feed time of that scene's camera set
    oldest_us: int         # exposure time of its oldest image
    build_ms: float
    render_ms: float
    dropped: int           # camera sets skipped because the model was still busy


class SplatWorkerError(RuntimeError):
    pass


class SplatClient:
    """Starts the worker under its own interpreter and exchanges messages with it."""

    def __init__(self, backend: str = "drivingforward", options: Optional[dict] = None,
                 python: Optional[str] = None):
        if backend == "drivingforward":
            defaults = {"df_root": str(paths.DF_ROOT), "weights": str(paths.DF_WEIGHTS)}
            defaults.update(options or {})
            options = defaults
        self.backend = backend
        self._lock = threading.Lock()
        self._next_id = 0
        self._log = collections.deque(maxlen=40)    # last lines the worker printed
        self._proc = subprocess.Popen(
            [python or paths.splat_python(), "-u", "-m", "car_render.splat.worker"],
            cwd=str(paths.REPO_ROOT), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self._log_thread = threading.Thread(target=self._pump_log, args=(self._proc.stderr,),
                                            name="splat-log", daemon=True)
        self._log_thread.start()
        try:
            self.info = self._request({"op": "init", "backend": backend, "options": options or {}})[0]["info"]
        except Exception:
            self.close()
            raise

    def _pump_log(self, stream) -> None:
        """Pass the worker's output through and remember its tail for error messages."""
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            self._log.append(line)
            sys.stderr.write("[splat] %s\n" % line)
        stream.close()

    def _lost(self, proc, reason: str) -> SplatWorkerError:
        try:
            code = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            code = None
        self._log_thread.join(timeout=2)
        state = "exited with code %s" % code if code is not None else "is still running"
        tail = "\n".join(self._log) or "(it printed nothing)"
        return SplatWorkerError("lost the splat worker: %s. The process %s. Its last output:\n%s"
                                % (reason, state, tail))

    def _request(self, header: dict, arrays: Optional[dict] = None):
        with self._lock:
            proc = self._proc
            if proc is None:
                raise SplatWorkerError("the splat worker is closed")
            self._next_id += 1
            header = dict(header, id=self._next_id)
            try:
                ipc.write_msg(proc.stdin, header, arrays)
                message = ipc.read_msg(proc.stdout)
            except (OSError, ValueError, ipc.ProtocolError) as exc:
                raise self._lost(proc, "%s while handling %r" % (exc, header["op"]))
            if message is None:
                raise self._lost(proc, "no reply to %r" % header["op"])
        reply, reply_arrays = message
        if reply.get("id") != header["id"]:
            raise SplatWorkerError("splat worker answered request %s instead of %s" % (reply.get("id"), header["id"]))
        if not reply.get("ok"):
            raise SplatWorkerError("splat worker failed on %r:\n%s" % (header["op"], reply.get("error")))
        return reply, reply_arrays

    def update(self, rig: RigFrame, wait: bool = True) -> dict:
        """Rebuild the 3D scene from a camera set. With wait=False it is built in the background."""
        header = {"op": "update", "wait": wait, "stamp_us": int(rig.stamp_us), "oldest_us": rig.oldest_us}
        arrays = {
            "images": rig.images,
            "K": np.asarray(rig.K, dtype=np.float64),
            "cam2ego": np.asarray(rig.cam2ego, dtype=np.float64),
            "ego2global": np.asarray(rig.ego2global, dtype=np.float64),
        }
        return self._request(header, arrays)[0]

    def render(self, cam2global: np.ndarray, K: np.ndarray, width: int, height: int) -> Optional[SplatRender]:
        """Render the newest scene from a camera given in the global frame. None until a scene exists."""
        reply, arrays = self._request(
            {"op": "render", "width": int(width), "height": int(height)},
            {"cam2global": np.asarray(cam2global, dtype=np.float64), "K": np.asarray(K, dtype=np.float64)},
        )
        if reply.get("build_error"):
            raise SplatWorkerError("building the 3D scene failed in the worker:\n%s" % reply["build_error"])
        if reply["empty"]:
            return None
        return SplatRender(
            rgb=arrays["rgb"], alpha=arrays["alpha"].astype(np.float32) / 255.0, depth=arrays["depth"],
            seq=reply["seq"], stamp_us=reply["stamp_us"], oldest_us=reply["oldest_us"],
            build_ms=reply["build_ms"], render_ms=reply["render_ms"], dropped=reply["dropped"],
        )

    def close(self) -> None:
        # Take the lock so a request in flight on another thread finishes first; otherwise
        # two messages could interleave on the pipe.
        with self._lock:
            proc, self._proc = self._proc, None
            if proc is None:
                return
            try:
                if proc.poll() is None:
                    ipc.write_msg(proc.stdin, {"op": "close"})
                    proc.wait(timeout=10)
            except Exception:
                proc.kill()
            finally:
                for stream in (proc.stdin, proc.stdout):
                    try:
                        stream.close()
                    except Exception:
                        pass
                self._log_thread.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
