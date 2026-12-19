import io

import numpy as np
import pytest

from car_render import ipc
from car_render.geometry import (ChaseCamera, ground_depth, interpolate_pose, invert_pose, look_at, make_pose,
                                 project, quat_to_rot, rot_to_quat, scale_intrinsics)


def _random_rotation(rng):
    q = rng.normal(size=4)
    return quat_to_rot(q / np.linalg.norm(q))


def test_quaternion_round_trip():
    rng = np.random.RandomState(0)
    for _ in range(50):
        R = _random_rotation(rng)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        assert np.allclose(quat_to_rot(rot_to_quat(R)), R, atol=1e-9)


def test_quaternion_matches_nuscenes_convention():
    # (w, x, y, z) with a 90 degree turn about z: x axis goes to y.
    R = quat_to_rot([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_invert_and_interpolate_pose():
    rng = np.random.RandomState(1)
    A = make_pose(_random_rotation(rng), rng.normal(size=3))
    B = make_pose(_random_rotation(rng), rng.normal(size=3))
    assert np.allclose(invert_pose(A) @ A, np.eye(4), atol=1e-9)
    assert np.allclose(interpolate_pose(A, B, 0.0), A, atol=1e-9)
    assert np.allclose(interpolate_pose(A, B, 1.0), B, atol=1e-9)
    mid = interpolate_pose(A, B, 0.5)
    assert np.allclose(mid[:3, :3] @ mid[:3, :3].T, np.eye(3), atol=1e-9)
    assert np.allclose(mid[:3, 3], (A[:3, 3] + B[:3, 3]) / 2)


def test_look_at_is_an_opencv_camera():
    pose = look_at((0, 0, 2), (10, 0, 2))
    assert np.allclose(pose[:3, 2], [1, 0, 0])      # camera z looks forward along ego x
    assert np.allclose(pose[:3, 0], [0, -1, 0])     # camera x points to the car's right
    assert np.allclose(pose[:3, 1], [0, 0, -1])     # camera y points down
    assert np.isclose(np.linalg.det(pose[:3, :3]), 1.0)


def test_chase_camera_sees_the_car_and_the_road_ahead():
    chase = ChaseCamera()
    world2cam = invert_pose(chase.cam2ego)
    # Rear axle, front bumper and a point on the left: all in view, left appears on the left.
    uv, z = project(np.array([[0.0, 0, 0.5], [3.3, 0, 0.5], [5.0, 3.0, 0.0], [40.0, 0, 0]]), world2cam, chase.K)
    assert (z > 0).all()
    assert ((uv[:, 0] >= 0) & (uv[:, 0] < chase.width) & (uv[:, 1] >= 0) & (uv[:, 1] < chase.height)).all()
    assert uv[2, 0] < chase.width / 2
    assert uv[3, 1] < uv[1, 1] < uv[0, 1]           # farther points sit higher in the image


def test_ground_depth_agrees_with_projection():
    chase = ChaseCamera()
    depth = ground_depth(chase.cam2ego, chase.K, chase.width, chase.height)
    assert np.isinf(depth[0]).all()                 # top row is sky
    assert np.isfinite(depth[-1]).all()             # bottom row is road
    point = np.array([[12.0, -2.0, 0.0]])
    uv, z = project(point, invert_pose(chase.cam2ego), chase.K)
    assert np.isclose(depth[int(uv[0, 1]), int(uv[0, 0])], z[0], rtol=0.03)


def test_scale_intrinsics():
    K = np.array([[1266.0, 0, 816.0], [0, 1266.0, 491.0], [0, 0, 1]])
    scaled = scale_intrinsics(K, (1600, 900), (640, 352))
    assert np.allclose(scaled[0], K[0] * 0.4)
    assert np.allclose(scaled[1], K[1] * 352 / 900)
    assert K[0, 0] == 1266.0                        # input untouched


def test_ipc_round_trip():
    stream = io.BytesIO()
    arrays = {"a": np.arange(24, dtype=np.float32).reshape(2, 3, 4)[:, ::2],   # not contiguous
              "b": np.array([[1, 2], [3, 4]], dtype=np.uint8), "empty": np.zeros((0, 3), np.float64)}
    ipc.write_msg(stream, {"op": "x", "n": 3}, arrays)
    ipc.write_msg(stream, {"op": "y"})
    stream.seek(0)
    header, got = ipc.read_msg(stream)
    assert header["op"] == "x" and header["n"] == 3
    for name, value in arrays.items():
        assert got[name].dtype == value.dtype and np.array_equal(got[name], value)
    assert ipc.read_msg(stream)[0]["op"] == "y"
    assert ipc.read_msg(stream) is None


def test_ipc_rejects_foreign_bytes_and_truncation():
    with pytest.raises(ipc.ProtocolError):
        ipc.read_msg(io.BytesIO(b"Traceback (most recent call last)"))
    stream = io.BytesIO()
    ipc.write_msg(stream, {"op": "x"}, {"a": np.zeros(100, np.float32)})
    with pytest.raises(ipc.ProtocolError):
        ipc.read_msg(io.BytesIO(stream.getvalue()[:-10]))
