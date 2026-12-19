"""The worker process end to end, with the CPU flat-road backend standing in for DrivingForward."""
import sys

import numpy as np
import pytest

import fake_nuscenes
from car_render.feeds import NuScenesFeed
from car_render.geometry import ChaseCamera, ground_depth
from car_render.splat.client import SplatClient, SplatWorkerError

CHASE = ChaseCamera()


@pytest.fixture(scope="module")
def feed(fake_dataset):
    return NuScenesFeed(fake_dataset["root"])


@pytest.fixture()
def splat():
    client = SplatClient("ipm", python=sys.executable)
    yield client
    client.close()


def _error(render, truth, region):
    seen = region & (render.alpha > 0.5)
    difference = np.abs(render.rgb.astype(np.float32) - truth.astype(np.float32)).mean(axis=2)
    return seen.sum() / float(region.sum()), float(difference[seen].mean())


def test_chase_view_matches_the_known_world(feed, splat):
    size = fake_nuscenes.SIZE
    t = feed.start_us + 300_000
    assert splat.render(CHASE.cam2global(feed.ego_pose_at(t)), CHASE.K, CHASE.width, CHASE.height) is None

    rig = feed.load_rig(t, size=size)
    reply = splat.update(rig)
    assert reply["seq"] == 1

    cam2global = CHASE.cam2global(feed.ego_pose_at(t))
    render = splat.render(cam2global, CHASE.K, CHASE.width, CHASE.height)
    assert render.rgb.shape == (CHASE.height, CHASE.width, 3) and render.rgb.dtype == np.uint8
    assert render.seq == 1 and render.stamp_us == t and render.oldest_us == rig.oldest_us

    truth = fake_nuscenes.render_view(cam2global, CHASE.K, CHASE.width, CHASE.height)
    # Road between the car and 25 m ahead is seen by the cameras and must match the real world.
    depth = ground_depth(CHASE.cam2ego, CHASE.K, CHASE.width, CHASE.height)
    road = np.isfinite(depth) & (depth > 13.0) & (depth < 32.0)
    share, error = _error(render, truth, road)
    assert share > 0.9, "only %.0f%% of the visible road was reconstructed" % (100 * share)
    assert error < 9.0, "reconstructed road is off by %.1f grey levels on average" % error
    # Depth of those pixels is the flat-road depth (loosely: this backend draws square points,
    # and far up the road one pixel row spans metres).
    seen = road & (render.alpha > 0.5)
    assert (np.abs(render.depth[seen] - depth[seen]) / depth[seen]).mean() < 0.08


def test_view_keeps_moving_between_scene_updates(feed, splat):
    """Render an old scene from where the camera is later: still the right picture."""
    t0 = feed.start_us + 200_000
    splat.update(feed.load_rig(t0, size=fake_nuscenes.SIZE))
    t1 = t0 + 400_000                                   # 3.2 m further, scene not rebuilt
    cam2global = CHASE.cam2global(feed.ego_pose_at(t1))
    render = splat.render(cam2global, CHASE.K, CHASE.width, CHASE.height)
    truth = fake_nuscenes.render_view(cam2global, CHASE.K, CHASE.width, CHASE.height)
    depth = ground_depth(CHASE.cam2ego, CHASE.K, CHASE.width, CHASE.height)
    share, error = _error(render, truth, np.isfinite(depth) & (depth > 13.0) & (depth < 28.0))
    assert share > 0.85 and error < 10.0

    # Sanity: compared with the picture from the *old* position it is clearly worse.
    stale = fake_nuscenes.render_view(CHASE.cam2global(feed.ego_pose_at(t0)), CHASE.K, CHASE.width, CHASE.height)
    assert _error(render, stale, np.isfinite(depth) & (depth > 13.0) & (depth < 28.0))[1] > error + 3.0


def test_background_updates_keep_only_the_newest(feed, splat):
    import time
    rigs = [feed.load_rig(feed.start_us + i * 100_000, size=fake_nuscenes.SIZE) for i in range(6)]
    for rig in rigs:
        assert splat.update(rig, wait=False)["queued"]
    pose = CHASE.cam2global(feed.ego_pose_at(rigs[-1].stamp_us))
    deadline = time.time() + 60
    render = None
    while time.time() < deadline:
        render = splat.render(pose, CHASE.K, CHASE.width, CHASE.height)
        if render is not None and render.stamp_us == rigs[-1].stamp_us:
            break
        time.sleep(0.05)
    assert render is not None and render.stamp_us == rigs[-1].stamp_us   # the newest set always gets built
    assert render.seq + render.dropped == len(rigs)                       # every set was built or skipped
    assert render.dropped >= 1                                            # and some were skipped, not queued


def test_worker_errors_reach_the_caller(feed, splat):
    rig = feed.load_rig(feed.start_us, size=fake_nuscenes.SIZE)
    rig.K = rig.K[:3]                                                     # calibration for 3 of 6 cameras
    with pytest.raises(SplatWorkerError, match="IndexError"):
        splat.update(rig)
    # The worker survives a bad request.
    assert splat.update(feed.load_rig(feed.start_us, size=fake_nuscenes.SIZE))["seq"] == 1


def test_unknown_backend_and_dead_worker():
    with pytest.raises(SplatWorkerError, match="unknown splat backend"):
        SplatClient("nope", python=sys.executable)
    client = SplatClient("ipm", python=sys.executable)
    client._proc.kill()
    client._proc.wait()
    with pytest.raises(SplatWorkerError):
        client.render(np.eye(4), CHASE.K, 64, 32)
    client.close()
