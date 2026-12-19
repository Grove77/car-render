import numpy as np

from car_render.compose import EgoCarSprite, HoleFiller, TemporalBlender
from car_render.compose.fill import pull_push
from car_render.geometry import ChaseCamera, ground_depth, invert_pose, make_pose, project
from car_render.repaint import make_repainter

CHASE = ChaseCamera()
W, H = CHASE.width, CHASE.height


def test_pull_push_keeps_known_pixels_and_fills_the_rest():
    rng = np.random.RandomState(0)
    rgb = np.zeros((64, 96, 3), np.float32)
    rgb[:, :48] = (200, 40, 40)
    rgb[:, 48:] = (40, 40, 200)
    weight = (rng.rand(64, 96) > 0.6).astype(np.float32)
    weight[20:40, 10:30] = 0                      # a large hole inside the red half
    filled = pull_push(rgb * weight[..., None], weight)
    known = weight > 0
    assert np.allclose(filled[known], rgb[known], atol=1e-3)
    assert np.abs(filled[25:35, 15:25] - (200, 40, 40)).max() < 25     # hole takes the colour around it
    assert filled.min() >= 0 and filled.max() <= 255


def test_pull_push_with_nothing_known_does_not_crash():
    out = pull_push(np.zeros((16, 16, 3), np.float32), np.zeros((16, 16), np.float32))
    assert out.shape == (16, 16, 3) and np.isfinite(out).all()


def test_hole_filler_sky_ground_and_depth():
    filler = HoleFiller(CHASE.cam2ego, CHASE.K, W, H)
    rgb = np.zeros((H, W, 3), np.uint8)
    alpha = np.zeros((H, W), np.float32)
    depth = np.zeros((H, W), np.float32)
    # The cameras saw a green band of road in the lower part of the image.
    rgb[200:240] = (60, 160, 60)
    alpha[200:240] = 1.0
    depth[200:240] = 9.0
    out, depth_out, valid = filler(rgb, alpha, depth)

    assert valid[200:240].all() and valid.sum() == 40 * W
    assert (out[200:240] == (60, 160, 60)).all()                       # real pixels untouched
    assert (depth_out[200:240] == 9.0).all()
    assert out[0, W // 2, 2] > out[0, W // 2, 0]                       # sky at the top is blue
    assert np.abs(out[270, W // 2].astype(int) - (60, 160, 60)).max() < 12   # ground hole takes road colour
    assert np.isfinite(depth_out).all() and (depth_out > 0).all()      # no holes left in depth
    ground = ground_depth(CHASE.cam2ego, CHASE.K, W, H)
    assert np.isclose(depth_out[280, 100], ground[280, 100])           # holes get the flat-road depth
    assert depth_out[0, 0] == filler.far


def test_thin_coverage_is_treated_as_a_hole():
    filler = HoleFiller(CHASE.cam2ego, CHASE.K, W, H)
    rgb = np.full((H, W, 3), 255, np.uint8)
    alpha = np.full((H, W), 0.05, np.float32)
    out, _, valid = filler(rgb, alpha, np.ones((H, W), np.float32))
    assert not valid.any()


def test_ego_car_sprite_sits_where_the_car_is():
    car = EgoCarSprite(CHASE.cam2ego, CHASE.K, W, H)
    assert car.rgb.shape == (H, W, 3) and car.alpha.shape == (H, W)
    assert 0.02 < car.mask.mean() < 0.35
    rows, cols = np.nonzero(car.mask)
    assert abs(cols.mean() - W / 2) < 3                                # centred left to right
    assert abs((cols.min() + cols.max()) / 2 - W / 2) < 3              # and symmetric
    # The roof centre projects inside the sprite; a point beside the car does not.
    uv, z = project(np.array([[1.0, 0.0, 1.5], [1.0, 2.5, 0.5]]), invert_pose(CHASE.cam2ego), CHASE.K)
    assert car.mask[int(uv[0, 1]), int(uv[0, 0])]
    assert not car.mask[int(uv[1, 1]), int(uv[1, 0])]
    assert np.isclose(car.depth[int(uv[0, 1]), int(uv[0, 0])], z[0], atol=0.6)
    # Tail lights are visible from behind: some clearly red pixels.
    red = (car.rgb[..., 0] > 120) & (car.rgb[..., 1] < 60) & car.mask
    assert red.sum() > 10

    background = np.full((H, W, 3), 128, np.uint8)
    pasted, depth = car.paste(background, np.full((H, W), 50.0, np.float32))
    assert (pasted[0] == 128).all()                                    # sky untouched
    assert (depth[car.mask] < 20).all() and (depth[~car.mask] == 50.0).all()
    assert pasted[rows.max() + 3, W // 2].mean() < 128                 # shadow under the car


def _road(cam2global):
    """A textured flat road seen from the chase camera at the given pose, with its depth."""
    depth = ground_depth(cam2global, CHASE.K, W, H)
    finite = np.isfinite(depth)
    from car_render.geometry import pixel_rays
    points = (pixel_rays(CHASE.K, W, H) * np.where(finite, depth, 0)[..., None]) @ cam2global[:3, :3].T
    points = points + cam2global[:3, 3]
    stripes = ((np.floor(points[..., 0] / 2.0) + np.floor(points[..., 1] / 2.0)) % 2) * 120 + 60
    image = np.where(finite[..., None], stripes[..., None], 200).astype(np.uint8).repeat(3, axis=2)
    return image, np.where(finite, depth, 80.0).astype(np.float32)


def test_temporal_blend_follows_camera_motion():
    ego0 = np.eye(4)
    ego1 = make_pose(np.eye(3), (0.8, 0.0, 0.0))                       # car moved 0.8 m forward
    img0, depth0 = _road(CHASE.cam2global(ego0))
    img1, depth1 = _road(CHASE.cam2global(ego1))
    assert np.abs(img0.astype(int) - img1.astype(int)).mean() > 5      # the two frames really differ

    blender = TemporalBlender(CHASE.K, W, H, keep=0.65)
    assert (blender.step(img0, img0, depth0, CHASE.cam2global(ego0)) == img0).all()
    # Second frame: the "repaint" is wildly different (white), but the scene is the same, so
    # the result should be pulled towards the correctly moved previous frame.
    white = np.full_like(img1, 255)
    blended = blender.step(white, img1, depth1, CHASE.cam2global(ego1))
    expected = 0.35 * 255 + 0.65 * img1.astype(np.float32)
    interior = (slice(H // 2 + 20, H - 10), slice(40, W - 40))         # road, away from image borders
    assert np.abs(blended[interior].astype(np.float32) - expected[interior]).mean() < 6.0


def test_temporal_blend_ignores_previous_frame_when_content_changed():
    pose = CHASE.cam2global(np.eye(4))
    img, depth = _road(pose)
    blender = TemporalBlender(CHASE.K, W, H, keep=0.65)
    blender.step(img, img, depth, pose)
    changed = 255 - img                                                # completely different scene
    out = blender.step(changed, changed, depth, pose)
    assert np.abs(out.astype(int) - changed.astype(int)).mean() < 1.0


def test_temporal_static_mask_and_disable():
    pose0 = CHASE.cam2global(np.eye(4))
    pose1 = CHASE.cam2global(make_pose(np.eye(3), (3.0, 0.0, 0.0)))
    flat = np.full((H, W, 3), 100, np.uint8)
    depth = np.full((H, W), 10.0, np.float32)
    mask = np.zeros((H, W), bool)
    mask[100:150, 200:300] = True
    marked = flat.copy()
    marked[mask] = 30
    blender = TemporalBlender(CHASE.K, W, H, keep=0.5, static_mask=mask)
    blender.step(marked, marked, depth, pose0)
    out = blender.step(marked, marked, depth, pose1)
    assert np.abs(out[110:140, 210:290].astype(int) - 30).max() <= 1   # masked region did not slide

    off = TemporalBlender(CHASE.K, W, H, keep=0.0)
    off.step(flat, flat, depth, pose0)
    assert (off.step(marked, marked, depth, pose1) == marked).all()


def test_cpu_repainters():
    image = np.random.RandomState(0).randint(0, 255, (H, W, 3)).astype(np.uint8)
    assert make_repainter("none")(image) is image
    fake = make_repainter("fake")(image)
    assert fake.shape == image.shape and fake.dtype == np.uint8 and not (fake == image).all()
