"""Live chase view in a browser.

    python -m car_render.serve.server --dataroot data/nuscenes --scene 0

Listens on 127.0.0.1 only. From your own computer, open a tunnel and browse to
http://localhost:8000 :

    ssh -L 8000:localhost:8000 user@cloud-machine

WebSocket messages are binary: uint32 LE header length, JSON header, then the JPEGs
listed in the header's "images" field (name and byte size, in order).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import struct
import sys
from pathlib import Path
from typing import Optional

from aiohttp import WSMsgType, web

from .. import paths
from ..feeds import NuScenesFeed
from ..geometry import ChaseCamera
from ..pipeline import LiveFrame, LivePipeline, ViewComposer
from ..repaint import make_repainter
from ..splat.client import SplatClient

WEB_DIR = Path(__file__).resolve().parent / "web"
PIPELINE = web.AppKey("pipeline", LivePipeline) if hasattr(web, "AppKey") else "pipeline"
HUB = web.AppKey("hub", object) if hasattr(web, "AppKey") else "hub"


def pack_frame(frame: LiveFrame) -> bytes:
    images = [("view", frame.jpeg)]
    if frame.inset_jpeg:
        images.append(("front", frame.inset_jpeg))
    header = dict(frame.stats, images=[{"name": n, "bytes": len(b)} for n, b in images])
    blob = json.dumps(header).encode("utf-8")
    return struct.pack("<I", len(blob)) + blob + b"".join(b for _, b in images)


class FrameHub:
    """Hands the newest frame from the pipeline thread to every connected browser.

    A browser that cannot keep up simply skips frames; nothing is queued per client.
    """

    def __init__(self):
        self.loop = None         # type: Optional[asyncio.AbstractEventLoop]
        self.latest = None       # type: Optional[LiveFrame]
        self._changed = None     # type: Optional[asyncio.Condition]

    async def attach(self) -> None:
        self.loop = asyncio.get_running_loop()
        self._changed = asyncio.Condition()

    def publish(self, frame: LiveFrame) -> None:
        """Called from the pipeline thread."""
        if self.loop is not None and not self.loop.is_closed():
            asyncio.run_coroutine_threadsafe(self._set(frame), self.loop)

    async def _set(self, frame: LiveFrame) -> None:
        async with self._changed:
            self.latest = frame
            self._changed.notify_all()

    async def next_after(self, index: int) -> LiveFrame:
        async with self._changed:
            await self._changed.wait_for(lambda: self.latest is not None and self.latest.index != index)
            return self.latest


async def _index(_request: web.Request) -> web.FileResponse:
    return web.FileResponse(WEB_DIR / "index.html")


async def _health(request: web.Request) -> web.Response:
    pipeline = request.app[PIPELINE]
    latest = pipeline.latest
    return web.json_response({
        "running": pipeline.running,
        "error": repr(pipeline.error) if pipeline.error else None,
        "stats": latest.stats if latest else None,
    })


async def _stream(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    hub = request.app[HUB]

    async def sender() -> None:
        last = -1
        while not ws.closed:
            frame = await hub.next_after(last)
            last = frame.index
            await ws.send_bytes(pack_frame(frame))

    task = asyncio.ensure_future(sender())
    try:
        async for message in ws:
            if message.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                break
    finally:
        task.cancel()
    return ws


def build_app(pipeline: LivePipeline) -> web.Application:
    hub = FrameHub()
    pipeline.on_frame = hub.publish
    app = web.Application()
    app[PIPELINE] = pipeline
    app[HUB] = hub

    async def on_startup(_app: web.Application) -> None:
        await hub.attach()
        pipeline.start()

    async def on_cleanup(_app: web.Application) -> None:
        pipeline.stop()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/", _index)
    app.router.add_get("/health", _health)
    app.router.add_get("/ws", _stream)
    return app


def add_pipeline_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataroot", default=str(paths.NUSCENES_ROOT), help="nuScenes folder")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--scene", default="0", help="scene index or name, e.g. 0 or scene-0061")
    parser.add_argument("--backend", default="drivingforward", choices=["drivingforward", "ipm"],
                        help="3D model; 'ipm' is a CPU flat-road stand-in for testing")
    parser.add_argument("--repaint", default="difix", choices=["difix", "difix_ref", "none", "fake"])
    parser.add_argument("--fp16", action="store_true", help="run the repaint model in half precision")
    parser.add_argument("--compile", action="store_true", help="torch.compile the repaint UNet (slow first frames)")
    parser.add_argument("--min-footprint", type=float, default=0.5,
                        help="minimum Gaussian size as a fraction of its source pixel (0 = model output as is)")
    parser.add_argument("--edge-threshold", type=float, default=0.08,
                        help="drop 3D points where depth jumps by more than this fraction between "
                             "neighbouring pixels, which removes streaks at object outlines (0 = keep all)")
    parser.add_argument("--road-memory", type=float, default=12.0,
                        help="remember the road within this many metres of the car to fill the area "
                             "the cameras cannot see (0 = off)")
    parser.add_argument("--road-fill", type=float, default=0.6,
                        help="grow road points to this fraction of the distance to their neighbours, "
                             "so the road is solid when seen from above (0 = off)")
    parser.add_argument("--max-view-angle", type=float, default=78.0,
                        help="drop surfaces (other than the road) that their camera saw at more than this "
                             "many degrees off head-on; these smear into stripes (0 = keep all)")
    parser.add_argument("--repaint-strength", type=int, default=199,
                        help="Difix timestep, 1-999: how large a correction its single step makes. It was "
                             "trained at 199; higher changes the picture more (experimental)")
    parser.add_argument("--inpaint", default="none",
                        help="model that invents what no camera saw: none, sd15, sdxl, or a Hugging Face "
                             "repository with an inpainting pipeline")
    parser.add_argument("--inpaint-steps", type=int, default=20, help="denoising steps of the inpainting model")
    parser.add_argument("--inpaint-fresh", action="store_true",
                        help="invent the unseen parts from scratch in every frame instead of keeping the "
                             "previous frame's invention: sharper stills, flickering video")
    parser.add_argument("--inpaint-prompt", default=None, help="what the invented parts should show")
    parser.add_argument("--temporal-keep", type=float, default=0.65,
                        help="share of the previous frame kept where frames agree (0 = off)")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--chase-back", type=float, default=7.5)
    parser.add_argument("--chase-up", type=float, default=2.4)
    parser.add_argument("--hfov", type=float, default=75.0)


def make_feed(args: argparse.Namespace) -> NuScenesFeed:
    return NuScenesFeed(args.dataroot, args.scene, version=args.version)


def make_composer(args: argparse.Namespace) -> ViewComposer:
    chase = ChaseCamera(back=args.chase_back, up=args.chase_up, width=args.width, height=args.height,
                        hfov_deg=args.hfov)
    repaint_options = {}
    if args.repaint in ("difix", "difix_ref"):
        repaint_options = {"fp16": args.fp16, "compile_unet": args.compile, "timestep": args.repaint_strength}
    inpainter = None
    if args.inpaint != "none":
        from ..repaint.inpaint import HoleInpainter
        options = {"steps": args.inpaint_steps, "keep": not args.inpaint_fresh}
        if args.inpaint_prompt:
            options["prompt"] = args.inpaint_prompt
        inpainter = HoleInpainter(args.inpaint, **options)
    return ViewComposer(chase, make_repainter(args.repaint, **repaint_options), temporal_keep=args.temporal_keep,
                        inpainter=inpainter)


def make_splat(args: argparse.Namespace) -> SplatClient:
    options = {}
    if args.backend == "drivingforward":
        options = {"min_footprint": args.min_footprint, "edge_threshold": args.edge_threshold,
                   "road_memory": args.road_memory, "road_fill": args.road_fill,
                   "max_view_angle": args.max_view_angle}
    # The flat-road stand-in needs no special environment; run it under this interpreter.
    return SplatClient(args.backend, options, python=sys.executable if args.backend == "ipm" else None)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Live chase view served to a browser")
    add_pipeline_args(parser)
    parser.add_argument("--host", default="127.0.0.1", help="keep this on localhost and use an SSH tunnel")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--feed-hz", type=float, default=10.0, help="how often camera sets are sent to the 3D model")
    parser.add_argument("--max-fps", type=float, default=30.0)
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed of the recording")
    parser.add_argument("--no-loop", action="store_true", help="stop at the end of the scene")
    args = parser.parse_args(argv)

    feed = make_feed(args)
    print("scene %s (%.1f s): %s" % (feed.name, feed.duration_s, feed.description))
    composer = make_composer(args)
    splat = make_splat(args)
    pipeline = LivePipeline(feed, splat, composer, feed_hz=args.feed_hz, max_fps=args.max_fps,
                            speed=args.speed, loop=not args.no_loop)
    try:
        web.run_app(build_app(pipeline), host=args.host, port=args.port)
    finally:
        splat.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
