import numpy as np
import pytest

import fake_nuscenes
from car_render.feeds import CAMERAS, NuScenesFeed, list_scenes
from car_render.geometry import invert_pose


def test_scene_listing_and_selection(fake_dataset):
    scenes = list_scenes(fake_dataset["root"])
    assert [s["name"] for s in scenes] == ["scene-0001"]
    assert NuScenesFeed(fake_dataset["root"], "scene-0001").name == "scene-0001"
    with pytest.raises(ValueError):
        NuScenesFeed(fake_dataset["root"], "scene-9999")
    with pytest.raises(ValueError):
        NuScenesFeed(fake_dataset["root"], 5)


def test_missing_dataset_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="v1.0-mini"):
        NuScenesFeed(tmp_path)


def test_feed_never_shows_the_future(fake_dataset):
    feed = NuScenesFeed(fake_dataset["root"])
    assert feed.duration_s > 2.0
    # Slowest camera fires 40 ms after the first, so the feed starts there.
    assert feed.start_us == fake_dataset["base_us"] + 40_000
    for t in np.linspace(feed.start_us, feed.end_us, 23).astype(np.int64):
        rig = feed.load_rig(int(t), size=(160, 88))
        assert rig.images.shape == (6, 88, 160, 3) and rig.images.dtype == np.uint8
        assert (rig.cam_stamps_us <= t).all()
        assert (t - rig.cam_stamps_us < 1e6 / fake_dataset["hz"] + 1).all()   # and it is the newest one
        assert rig.frame_ids == feed.frame_ids_at(int(t))


def test_intrinsics_follow_the_resize(fake_dataset):
    feed = NuScenesFeed(fake_dataset["root"])
    rig = feed.load_rig(feed.start_us, size=(160, 88))
    for i, channel in enumerate(CAMERAS):
        K = fake_nuscenes.intrinsics(channel)
        assert np.allclose(rig.K[i, 0], K[0] * 0.5) and np.allclose(rig.K[i, 1], K[1] * 0.5)


def test_camera_poses_are_compensated_for_ego_motion(fake_dataset):
    t = None
    feed = NuScenesFeed(fake_dataset["root"])
    t = feed.start_us + 500_000
    rig = feed.load_rig(t)
    # The front camera defines the reference frame, so its pose is the plain calibration.
    assert np.allclose(rig.cam2ego[0], fake_nuscenes.cam2ego("CAM_FRONT"), atol=1e-6)
    # Every camera, placed through the reference pose, must land where it really was.
    for i, channel in enumerate(CAMERAS):
        exposure_s = (rig.cam_stamps_us[i] - fake_dataset["base_us"]) / 1e6
        truth = fake_nuscenes.ego_pose(exposure_s) @ fake_nuscenes.cam2ego(channel)
        assert np.allclose(rig.ego2global @ rig.cam2ego[i], truth, atol=1e-4)
    # The rear camera fired 40 ms later at 8 m/s: it sits about 0.32 m further along.
    plain = NuScenesFeed(fake_dataset["root"], compensate_ego_motion=False).load_rig(t)
    shift = rig.cam2ego[5][:3, 3] - plain.cam2ego[5][:3, 3]
    assert 0.2 < shift[0] < 0.45


def test_ego_pose_is_interpolated(fake_dataset):
    feed = NuScenesFeed(fake_dataset["root"])
    for offset_us in (0, 123_456, 1_000_001):
        t = feed.start_us + offset_us
        truth = fake_nuscenes.ego_pose((t - fake_dataset["base_us"]) / 1e6)
        assert np.allclose(invert_pose(truth) @ feed.ego_pose_at(t), np.eye(4), atol=2e-3)
