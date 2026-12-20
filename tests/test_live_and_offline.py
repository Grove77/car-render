"""Whole pipeline on CPU: synthetic cameras -> flat-road backend -> compose -> video / browser stream."""
import asyncio
import json
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import fake_nuscenes
from car_render.feeds import NuScenesFeed
from car_render.geometry import ChaseCamera
from car_render.pipeline import LivePipeline, ViewComposer
from car_render.repaint import make_repainter
from car_render.splat.client import SplatClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _decode(jpeg: bytes) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


@pytest.fixture()
def live(fake_dataset):
    feed = NuScenesFeed(fake_dataset["root"])
    splat = SplatClient("ipm", python=sys.executable)
    composer = ViewComposer(ChaseCamera(), make_repainter("fake"))
    pipeline = LivePipeline(feed, splat, composer, feed_hz=10, max_fps=20, input_size=fake_nuscenes.SIZE)
    yield pipeline
    pipeline.stop()
    splat.close()


def test_live_pipeline_publishes_fresh_frames(live):
    frames = []
    live.on_frame = frames.append
    live.start()
    deadline = time.time() + 40
    # Run past the end of the 2.4 s recording so the rewind is exercised too.
    while time.time() < deadline and not (frames and frames[-1].stats["scene_seq"] >= 30):
        time.sleep(0.1)
        assert live.error is None, live.error
    assert live.error is None
    assert frames and frames[-1].stats["scene_seq"] >= 30, "pipeline produced %d frames" % len(frames)

    assert [f.index for f in frames] == list(range(len(frames)))
    stats = frames[-1].stats
    assert set(stats["stages_ms"]) >= {"decode", "send", "render", "fill", "repaint", "steady", "encode"}
    assert stats["fps"] > 1
    # Delay is measured from the oldest camera exposure. It can never be negative (that would
    # mean showing images from the future) and must stay bounded: a backlog would make it grow
    # without limit. The absolute value only reflects the slow CPU stand-in for the 3D model.
    delays = [f.stats["delay_ms"] for f in frames[3:]]
    assert min(delays) >= 0 and max(delays) < 4000
    assert np.median(delays[-10:]) < np.median(delays[:10]) + 1000
    feed_times = [f.stats["feed_time_s"] for f in frames]
    assert any(b < a for a, b in zip(feed_times, feed_times[1:])), "the recording never rewound"

    view = _decode(frames[len(frames) // 2].jpeg)
    chase = live.chase
    assert view.shape == (chase.height, chase.width, 3)
    assert view[5, chase.width // 2, 2] > view[5, chase.width // 2, 0] + 20        # sky on top
    car_pixel = view[int(chase.height * 0.70), chase.width // 2].astype(int)       # below the rear window
    assert car_pixel.min() > 110 and car_pixel.max() - car_pixel.min() < 40       # light grey car in the middle
    assert _decode(frames[-1].inset_jpeg).shape == (144, 256, 3)


def test_live_pipeline_stops_at_the_end_without_loop(fake_dataset):
    feed = NuScenesFeed(fake_dataset["root"])
    with SplatClient("ipm", python=sys.executable) as splat:
        composer = ViewComposer(ChaseCamera(), make_repainter("none"))
        pipeline = LivePipeline(feed, splat, composer, speed=4.0, loop=False, input_size=fake_nuscenes.SIZE)
        pipeline.start()
        deadline = time.time() + 30
        while pipeline.running and time.time() < deadline:
            time.sleep(0.05)
        pipeline.stop()
        assert not pipeline.running and pipeline.error is None
        assert pipeline.latest is not None


def test_browser_stream(live):
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp import web
    from car_render.serve.server import build_app

    async def scenario():
        runner = web.AppRunner(build_app(live))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        base = "http://127.0.0.1:%d" % port
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(base + "/") as page:
                    assert page.status == 200 and "Chase view" in await page.text()
                indices = []
                async with session.ws_connect(base + "/ws") as ws:
                    for _ in range(5):
                        data = await asyncio.wait_for(ws.receive_bytes(), timeout=30)
                        (length,) = struct.unpack("<I", data[:4])
                        header = json.loads(data[4:4 + length].decode("utf-8"))
                        offset = 4 + length
                        images = {}
                        for item in header["images"]:
                            images[item["name"]] = data[offset:offset + item["bytes"]]
                            offset += item["bytes"]
                        assert offset == len(data)
                        assert _decode(images["view"]).shape == (live.chase.height, live.chase.width, 3)
                        assert "front" in images
                        indices.append(header["frame"])
                assert indices == sorted(set(indices)), "frames arrived out of order or twice"
                async with session.get(base + "/health") as health:
                    body = await health.json()
                    assert body["running"] and body["error"] is None and body["stats"]["frame"] >= indices[-1]
        finally:
            await runner.cleanup()

    asyncio.get_event_loop().run_until_complete(scenario())
    assert not live.running                        # server shutdown stops the pipeline


def test_offline_clip_and_reuse(fake_dataset, tmp_path, monkeypatch):
    import imageio
    import offline_clip
    from car_render.feeds import nuscenes_feed

    # The script loads camera sets at DrivingForward's size; the synthetic images are smaller,
    # which is fine for the flat-road backend.
    out = tmp_path / "clip"
    common = ["--dataroot", str(fake_dataset["root"]), "--backend", "ipm", "--out", str(out),
              "--seconds", "1.2", "--fps", "10"]
    assert offline_clip.main(common + ["--repaint", "none", "--update-every", "3"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["frames"] == 12 and summary["repaint"] == "none"
    assert 0.3 < summary["mean_share_seen_by_cameras"] <= 1.0
    assert len(list((out / "renders").glob("frame_*.npz"))) == 12

    reader = imageio.get_reader(str(out / "clip.mp4"))
    frames = [frame for frame in reader]
    reader.close()
    assert len(frames) == 12 and frames[0].shape[:2] == (288 * 2, 512 * 2)

    # Second run: different repaint, no 3D model. The feed must not even be opened.
    def forbidden(*_args, **_kwargs):
        raise AssertionError("the feed was opened although renders were reused")
    monkeypatch.setattr(nuscenes_feed.NuScenesFeed, "__init__", forbidden)
    assert offline_clip.main(["--out", str(out), "--reuse-renders", "--repaint", "fake", "--tag", "fake"]) == 0
    reused = json.loads((out / "summary_fake.json").read_text())
    assert reused["frames"] == 12 and reused["reused_renders"] and reused["repaint"] == "fake"
    assert reused["mean_share_seen_by_cameras"] == summary["mean_share_seen_by_cameras"]
    assert (out / "clip_fake.mp4").stat().st_size > 10_000

    # Asking for another size with saved renders: the renders' size wins.
    assert offline_clip.main(["--out", str(out), "--reuse-renders", "--repaint", "none", "--tag", "size",
                              "--width", "1024", "--height", "576", "--stills", "1"]) == 0
    assert cv2.imread(str(out / "frame_00000_size.png")).shape[:2] == (288 * 2, 512 * 2)

    # Third run: a model invents the unseen parts (here a stand-in that paints them magenta).
    from car_render.repaint.inpaint import HoleInpainter
    runs = []

    def paint(self, image, mask):
        runs.append(int(mask.sum()))
        return np.full_like(image, (255, 0, 255))
    monkeypatch.setattr(HoleInpainter, "_load", staticmethod(lambda repo, device: (repo, device)))
    monkeypatch.setattr(HoleInpainter, "_run", paint)
    options = ["--out", str(out), "--reuse-renders", "--repaint", "none", "--temporal-keep", "0", "--stills", "12"]
    assert offline_clip.main(options + ["--inpaint", "sd15", "--tag", "invent"]) == 0
    invented = json.loads((out / "summary_invent.json").read_text())
    assert invented["inpaint"] == "sd15" and reused["inpaint"] == "none"
    assert invented["mean_share_seen_by_cameras"] == summary["mean_share_seen_by_cameras"]
    assert 1 <= len(runs) < 12                     # kept between frames, not invented twelve times
    assert runs[0] == max(runs)                    # the first frame is the big one
    final = cv2.cvtColor(cv2.imread(str(out / "frame_00011_invent.png")), cv2.COLOR_BGR2RGB)[288:, 512:]
    magenta = (np.abs(final.astype(int) - (255, 0, 255)).max(axis=2) < 40).mean()
    assert magenta > 0.05                          # and the last frame still shows the invention

    kept_runs = len(runs)
    del runs[:]
    assert offline_clip.main(options + ["--inpaint", "sd15", "--inpaint-fresh", "--tag", "fresh"]) == 0
    assert len(runs) == 12 > kept_runs             # from scratch in every frame
