"""Scene clean-up used with the DrivingForward backend: depth-edge streaks and road memory.

Pure tensor logic, checked on hand-made scenes. Skipped where PyTorch is not installed.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from car_render.geometry import make_pose, quat_to_rot  # noqa: E402
from car_render.splat import df_scene  # noqa: E402


def yaw_pose(yaw, position):
    c, s = np.cos(yaw), np.sin(yaw)
    return make_pose(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), position)


def test_depth_edges_are_found_but_smooth_surfaces_are_not():
    h, w = 40, 80
    # A wall 30 m away, and a 10 m object in front of it whose outline is smeared over six
    # pixels on each side, as a depth network draws it.
    column = torch.arange(w, dtype=torch.float32)
    blend = ((column - 20) / 6).clamp(0, 1) * ((60 - column) / 6).clamp(0, 1)
    disparity = (1 / 30.0) + blend * (1 / 10.0 - 1 / 30.0)
    depth = (1.0 / disparity).view(1, 1, 1, w).repeat(1, 1, h, 1)
    mask = df_scene.depth_edge_mask(depth, 0.08)[0, 0]
    assert mask[:, 21:26].all() and mask[:, 55:60].all()            # both smeared outlines
    assert not mask[:, :18].any() and not mask[:, 62:].any()         # the wall
    assert not mask[:, 29:52].any()                                  # the object itself

    # A road seen from 1.5 m up: depth grows smoothly towards the horizon. Nothing within
    # 30 m may count as an edge.
    rows = torch.arange(1, h + 1, dtype=torch.float32)               # pixels below the horizon
    road = (500.0 * 1.5 / rows).view(1, 1, h, 1).repeat(1, 1, 1, w)
    edge = df_scene.depth_edge_mask(road, 0.08)[0, 0]
    assert not edge[road[0, 0] < 30.0].any()


def camera_points(depth_fn, h=60, w=100, f=50.0, height=1.5):
    """Points seen by a camera 1.5 m above the road looking along +x (car frame)."""
    v, u = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
    right = (u - w / 2) / f                 # camera x -> car -y
    down = (v - h / 2) / f                  # camera y -> car -z
    ray = torch.stack([torch.ones_like(right), -right, -down], dim=-1)
    origin = torch.tensor([0.0, 0.0, height])
    t = depth_fn(ray, origin)
    return (origin + ray * t[..., None])[None], origin[None]


def test_surface_shape_spacing_and_facing():
    # Road: the ray hits z = 0. Seen at a grazing angle, neighbours far apart along x.
    def road(ray, origin):
        return torch.where(ray[..., 2] < -1e-3, -origin[2] / ray[..., 2].clamp(max=-1e-3), torch.full_like(ray[..., 0], 1e3))
    xyz, origin = camera_points(road)
    spacing, facing = df_scene.surface_shape(xyz, origin)
    rows = slice(37, 43)                                # road roughly 6-10 m ahead
    distance = xyz[0, rows, 50, 0]
    assert ((distance > 5.5) & (distance < 11)).all()
    # Row-to-row spacing on the road is about d^2 / (f h), much more than the column spacing d / f.
    expected = distance ** 2 / (50.0 * 1.5)
    assert torch.allclose(spacing[0, rows, 50], expected, rtol=0.25)
    assert (facing[0, rows, 50] < 0.3).all()             # the road is seen at a grazing angle

    # A wall straight ahead at 10 m is seen head-on; one alongside the car is seen edge-on.
    def ahead(ray, origin):
        return 10.0 / ray[..., 0]
    xyz, origin = camera_points(ahead)
    spacing, facing = df_scene.surface_shape(xyz, origin)
    assert (facing[0, 22:38, 40:60] > 0.9).all()                     # centre of a 90-degree view
    assert torch.allclose(spacing[0, 30, 50], torch.tensor(10.0 / 50.0), rtol=0.05)

    def alongside(ray, origin):                        # wall at y = 3 m on the left
        return torch.where(ray[..., 1] > 1e-3, 3.0 / ray[..., 1].clamp(min=1e-3), torch.full_like(ray[..., 0], 1e3))
    xyz, origin = camera_points(alongside)
    spacing, facing = df_scene.surface_shape(xyz, origin)
    # Pixel column c looks atan((50 - c) / 50) away from the wall's direction; |cos| to the
    # wall's normal is the sine of that.
    angle = torch.atan((50 - (torch.arange(100) + 0.5)) / 50.0)
    assert torch.allclose(facing[0, 30, 2:49], torch.sin(angle[2:49]), atol=1e-3)
    assert (facing[0, 20:40, 40:49] < float(np.cos(np.radians(78)))).all()   # within 12 degrees: dropped
    assert (facing[0, 20:40, 2:30] > float(np.cos(np.radians(78)))).all()    # seen more squarely: kept


def test_near_ground_tolerance_grows_with_distance():
    xyz = torch.tensor([[2.0, 0.0, 0.2], [2.0, 0.0, 0.5], [40.0, 0.0, 1.0], [40.0, 0.0, 2.0], [5.0, 1.0, -0.1]])
    assert df_scene.near_ground(xyz).tolist() == [True, False, True, False, True]


def test_moving_gaussians_matches_rotation_matrices():
    torch.manual_seed(1)
    quats = torch.nn.functional.normalize(torch.randn(50, 4), dim=1)
    xyz = torch.randn(50, 3) * 5
    transform = yaw_pose(0.7, (3.0, -2.0, 0.5))
    tilt = make_pose(quat_to_rot([0.9, 0.1, -0.3, 0.2]), (0, 0, 0))
    transform = transform @ tilt
    gaussians = {"xyz": xyz, "rot": quats, "scale": torch.ones(50, 3), "opacity": torch.ones(50, 1),
                 "sh": torch.zeros(50, 25, 3)}
    moved = df_scene.move(gaussians, transform)
    expected = xyz.numpy().astype(np.float64) @ transform[:3, :3].T + transform[:3, 3]
    assert np.allclose(moved["xyz"].numpy(), expected, atol=1e-4)
    for i in range(50):
        want = transform[:3, :3] @ quat_to_rot(quats[i].numpy())
        assert np.allclose(quat_to_rot(moved["rot"][i].numpy()), want, atol=1e-5)
    assert moved["scale"] is gaussians["scale"]


# The car's cameras cannot see the road in this box around it (car frame, metres).
BLIND = (-1.0, 4.0, -1.5, 1.5)


def in_box(xyz, box, margin=0.0):
    return ((xyz[:, 0] > box[0] - margin) & (xyz[:, 0] < box[1] + margin)
            & (xyz[:, 1] > box[2] - margin) & (xyz[:, 1] < box[3] + margin))


def scene_at(ego2global):
    """Road on a 12.5 cm grid out to 15 m, minus the blind box, plus a wall of non-road points.

    The first colour coefficients hold each point's position in the world, so a remembered
    point can be checked against where it really is.
    """
    axis = torch.arange(-15.0, 15.0, 0.125) + 0.0625
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    road = torch.stack([x.reshape(-1), y.reshape(-1), torch.zeros(x.numel())], dim=1)
    road = road[~in_box(road, BLIND)]
    wall = torch.stack([torch.full((200,), 8.0), torch.linspace(-3, 3, 200), torch.full((200,), 1.5)], dim=1)
    xyz = torch.cat([road, wall])
    count = xyz.shape[0]
    world = xyz.numpy().astype(np.float64) @ ego2global[:3, :3].T + ego2global[:3, 3]
    sh = torch.full((count, 25, 3), 0.5)
    sh[:, 0, :] = torch.from_numpy(world.astype(np.float32))
    rot = torch.zeros(count, 4)
    rot[:, 0] = 1.0
    return {"xyz": xyz, "rot": rot, "scale": torch.full((count, 3), 0.01),
            "opacity": torch.full((count, 1), 0.9), "sh": sh}


def test_road_memory_fills_what_the_cameras_cannot_see_now():
    memory = df_scene.GroundMemory(radius=12.0)
    pose_a = yaw_pose(0.3, (100.0, 50.0, 0.0))
    pose_b = pose_a @ yaw_pose(0.1, (3.0, 0.2, 0.0))          # 3 m further on, turning left
    assert memory.update(scene_at(pose_a), pose_a, 1_000_000) is None     # nothing remembered yet

    extra = memory.update(scene_at(pose_b), pose_b, 1_500_000)
    assert extra is not None
    xyz = extra["xyz"]
    # Only where there is no road in the current scene: inside the blind box.
    assert in_box(xyz, BLIND).all()
    # Each remembered point is where it really is in the world.
    world = xyz.numpy().astype(np.float64) @ pose_b[:3, :3].T + pose_b[:3, 3]
    assert np.abs(world - extra["sh"][:, 0, :].numpy()).max() < 2e-3
    # Direction-dependent colour is gone, orientation follows the car's turn.
    assert (extra["sh"][:, 1:, :] == 0).all()
    want = np.linalg.inv(pose_b)[:3, :3] @ pose_a[:3, :3]
    assert np.allclose(quat_to_rot(extra["rot"][0].numpy()), want, atol=1e-5)
    # The front of the blind box was in view 3 m ago and is now filled; its back end was
    # inside the blind box then as well, so nothing is known about it.
    def filled(px, py):
        return bool((((xyz[:, 0] - px) ** 2 + (xyz[:, 1] - py) ** 2) < 0.15 ** 2).any())
    assert filled(3.0, 0.0) and filled(2.0, 1.0) and filled(2.0, -1.0)
    assert not filled(-0.5, 0.0)
    # The wall is not road and is never remembered.
    assert (xyz[:, 2].abs() < 0.01).all()

    # Standing still: the filled area stays, and the memory does not grow.
    size = len(memory)
    again = memory.update(scene_at(pose_b), pose_b, 2_000_000)
    assert again["xyz"].shape[0] == xyz.shape[0] and len(memory) == size

    # Driving on 20 m: everything remembered is out of range and forgotten.
    pose_c = pose_b @ yaw_pose(0.0, (30.0, 0.0, 0.0))
    assert memory.update(scene_at(pose_c), pose_c, 2_500_000) is None


def test_road_memory_is_dropped_when_time_jumps():
    memory = df_scene.GroundMemory(radius=12.0)
    pose_a = yaw_pose(0.0, (0.0, 0.0, 0.0))
    pose_b = yaw_pose(0.0, (3.0, 0.0, 0.0))
    memory.update(scene_at(pose_a), pose_a, 5_000_000)
    assert memory.update(scene_at(pose_b), pose_b, 4_000_000) is None      # recording rewound
    assert memory.update(scene_at(pose_a), pose_a, 9_000_000) is None      # long gap
    assert memory.update(scene_at(pose_b), pose_b, 9_100_000) is not None


def test_road_memory_is_thinned_not_truncated():
    memory = df_scene.GroundMemory(radius=12.0, max_points=500)
    pose_a = yaw_pose(0.0, (0.0, 0.0, 0.0))
    pose_b = yaw_pose(0.0, (3.0, 0.0, 0.0))
    memory.update(scene_at(pose_a), pose_a, 0)
    extra = memory.update(scene_at(pose_b), pose_b, 100_000)
    assert 200 < extra["xyz"].shape[0] <= 500
    # Still spread over the whole filled area, not just one end of it.
    assert float(extra["xyz"][:, 0].min()) < 2.5 and float(extra["xyz"][:, 0].max()) > 3.5
