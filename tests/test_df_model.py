"""DrivingForward wrapper on CPU, with random weights and a stand-in rasterizer.

This cannot say anything about picture quality (that needs the real weights and a GPU),
but it does run the upstream networks through our wrapper and checks the geometry around
them: tensor layouts, camera pose directions and the rasterizer's camera conventions.
Skipped where PyTorch or the DrivingForward sources are not available.
"""
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("e3nn")
pytest.importorskip("einops")
pytest.importorskip("jaxtyping")

import fake_nuscenes  # noqa: E402
from car_render import paths  # noqa: E402
from car_render.feeds import NuScenesFeed  # noqa: E402
from car_render.geometry import ChaseCamera, ground_depth, pixel_rays  # noqa: E402

pytestmark = pytest.mark.skipif(not (paths.DF_ROOT / "network" / "depth_network.py").exists(),
                                reason="DrivingForward submodule not checked out")


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    from car_render.splat import df_model

    try:
        import diff_gaussian_rasterization  # noqa: F401
    except ImportError:
        import fake_rasterizer
        sys.modules["diff_gaussian_rasterization"] = fake_rasterizer

    df_model._prepare_imports(paths.DF_ROOT)
    from models.gaussian import GaussianNetwork
    from network import DepthNetwork

    # Checkpoints with random weights, saved the way upstream saves them.
    torch.manual_seed(0)
    weights = tmp_path_factory.mktemp("weights")
    torch.save(DepthNetwork(df_model.load_config(paths.DF_ROOT)).state_dict(), str(weights / "depth_net.pth"))
    torch.save(GaussianNetwork(rgb_dim=3, depth_dim=1).state_dict(), str(weights / "gs_net.pth"))
    # Scene clean-up off: these tests address Gaussians by the pixel they came from.
    model = df_model.DrivingForwardBackend(str(paths.DF_ROOT), str(weights), device="cpu", min_footprint=0.5,
                                           edge_threshold=0.0, road_memory=0.0, road_fill=0.0,
                                           max_view_angle=0.0)
    model.weights_dir = weights
    return model


@pytest.fixture(scope="module")
def rig(fake_dataset):
    feed = NuScenesFeed(fake_dataset["root"])
    return feed.load_rig(feed.start_us + 300_000)          # default size: 640x352, as the model expects


def test_missing_weights_are_an_error(backend, tmp_path):
    from car_render.splat import df_model

    state = torch.load(str(backend.weights_dir / "gs_net.pth"))
    first = next(iter(state))
    del state[first]
    torch.save(state, str(tmp_path / "gs_net.pth"))
    with pytest.raises(RuntimeError, match="lacks 1 weights"):
        df_model._load_strict(backend.gs_net, tmp_path / "gs_net.pth", "gs_net")
    # Checkpoints saved from a DataParallel model carry a "module." prefix; those load.
    full = torch.load(str(backend.weights_dir / "gs_net.pth"))
    torch.save({"module." + k: v for k, v in full.items()}, str(tmp_path / "gs_net.pth"))
    df_model._load_strict(backend.gs_net, tmp_path / "gs_net.pth", "gs_net")
    with pytest.raises(FileNotFoundError):
        df_model._load_strict(backend.gs_net, tmp_path / "nope.pth", "gs_net")


def test_released_gs_net_kernel_mismatch_loads(tmp_path):
    from car_render.splat import df_model
    from models.gaussian import GaussianNetwork

    # The released gs_net.pth has a 3x3 kernel here; the released code builds a 1x1 one.
    key = "depth_encoder.res3.0.downsample.0.weight"
    state = GaussianNetwork(rgb_dim=3, depth_dim=1).state_dict()
    assert tuple(state[key].shape) == (96, 48, 1, 1)
    state[key] = torch.randn(96, 48, 3, 3)
    torch.save(state, str(tmp_path / "gs_net.pth"))

    net = GaussianNetwork(rgb_dim=3, depth_dim=1).eval()
    df_model._load_strict(net, tmp_path / "gs_net.pth", "gs_net")
    assert torch.equal(net.state_dict()[key], state[key])
    x = torch.randn(1, 48, 88, 160)
    assert net.depth_encoder.res3(x).shape == (1, 96, 44, 80)

    # Any other kind of mismatch is still an error, listing every offending tensor.
    state[key] = torch.randn(96, 40, 3, 3)
    torch.save(state, str(tmp_path / "gs_net.pth"))
    with pytest.raises(RuntimeError, match="does not fit the model code"):
        df_model._load_strict(GaussianNetwork(rgb_dim=3, depth_dim=1), tmp_path / "gs_net.pth", "gs_net")


def test_build_puts_every_pixel_on_its_own_camera_ray(backend, rig):
    mask = backend.mask
    backend.mask = torch.ones_like(mask)        # keep all pixels so they can be addressed by index
    try:
        scene = backend.build(rig.images, rig.K, rig.cam2ego)
    finally:
        backend.mask = mask
    n_pix = backend.height * backend.width
    count = 6 * n_pix
    assert scene["xyz"].shape == (count, 3) and scene["rot"].shape == (count, 4)
    assert scene["scale"].shape == (count, 3) and scene["opacity"].shape == (count, 1)
    assert scene["sh"].shape == (count, 25, 3)
    for value in scene.values():
        assert torch.isfinite(value).all()
    assert torch.allclose(scene["rot"].norm(dim=1), torch.ones(count), atol=1e-4)
    assert (scene["opacity"] >= 0).all() and (scene["opacity"] <= 1).all()

    # Each Gaussian must lie on the ray of the pixel it came from, in front of its camera.
    # This fails if camera->ego and ego->camera are swapped or the intrinsics are mis-scaled.
    xyz = scene["xyz"].numpy().astype(np.float64).reshape(6, n_pix, 3)
    scale = scene["scale"].numpy().reshape(6, n_pix, 3)
    u, v = np.meshgrid(np.arange(backend.width) + 0.5, np.arange(backend.height) + 0.5)
    for i in range(6):
        ego2cam = np.linalg.inv(rig.cam2ego[i])
        pc = xyz[i] @ ego2cam[:3, :3].T + ego2cam[:3, 3]
        depth = pc[:, 2]
        # Upstream depth range: 1.5..80 m for a 300 px focal length, rescaled to this camera's.
        focal_ratio = rig.K[i, 0, 0] / 300.0
        assert depth.min() > 1.4 * focal_ratio and depth.max() < 81.0 * focal_ratio
        pu = rig.K[i, 0, 0] * pc[:, 0] / depth + rig.K[i, 0, 2]
        pv = rig.K[i, 1, 1] * pc[:, 1] / depth + rig.K[i, 1, 2]
        assert np.abs(pu - u.reshape(-1)).max() < 0.05 and np.abs(pv - v.reshape(-1)).max() < 0.05
        # Size floor: at least half the footprint of the source pixel at that depth.
        assert (scale[i] >= 0.5 * (depth / rig.K[i, 0, 0])[:, None] * 0.999).all()


def test_build_drops_the_cars_own_body(backend, rig):
    scene = backend.build(rig.images, rig.K, rig.cam2ego)
    usable = int((backend.mask > 0.5).sum())
    assert 0 < usable < 6 * backend.height * backend.width       # upstream masks do hide something
    assert scene["xyz"].shape[0] == usable
    with pytest.raises(ValueError, match="expected 6 images of 640x352"):
        backend.build(rig.images[:, ::2, ::2], rig.K, rig.cam2ego)


def test_build_with_edge_dropping_and_road_memory(backend, rig, fake_dataset):
    """Plumbing only (the weights are random): the clean-up steps run inside build()."""
    from car_render.splat import df_scene

    feed = NuScenesFeed(fake_dataset["root"])
    later = feed.load_rig(rig.stamp_us + 400_000)
    plain = backend.build(rig.images, rig.K, rig.cam2ego)["xyz"].shape[0]
    backend.edge_threshold, backend.memory = 0.08, df_scene.GroundMemory(radius=12.0)
    backend.road_fill, backend.max_view_angle = 0.6, 78.0
    try:
        first = backend.build(rig.images, rig.K, rig.cam2ego, ego2global=rig.ego2global, stamp_us=rig.stamp_us)
        assert 0 < first["xyz"].shape[0] <= plain
        second = backend.build(later.images, later.K, later.cam2ego, ego2global=later.ego2global,
                               stamp_us=later.stamp_us)
        count = second["xyz"].shape[0]
        assert second["rot"].shape == (count, 4) and second["scale"].shape == (count, 3)
        assert second["opacity"].shape == (count, 1) and second["sh"].shape == (count, 25, 3)
        for value in second.values():
            assert torch.isfinite(value).all()
        # Without a pose the memory is left alone and the scene is still built.
        assert backend.build(rig.images, rig.K, rig.cam2ego)["xyz"].shape[0] == first["xyz"].shape[0]
    finally:
        backend.edge_threshold, backend.memory = 0.0, None
        backend.road_fill, backend.max_view_angle = 0.0, 0.0


def test_batched_sh_rotation_equals_upstream_per_camera(backend, rig):
    """We rotate all six cameras' harmonics in one call; upstream does one camera at a time."""
    from einops import rearrange

    torch.manual_seed(1)
    sh = torch.randn(6, 50, 1, 1, 3, 25)                          # layout produced by GaussianNetwork
    c2e = torch.from_numpy(rig.cam2ego.astype(np.float32))
    ours = backend._rotate_sh(sh, c2e[:, :3, :3].reshape(6, 1, 1, 1, 1, 3, 3))
    assert ours.shape == sh.shape
    for i in range(6):
        rotations = rearrange(c2e[i:i + 1, :3, :3], "k i j -> k () () () i j")
        upstream = backend._rotate_sh(sh[i:i + 1], rotations[..., None, :, :])      # as in drivingforward_model.py
        assert upstream.shape == (1, 50, 1, 1, 3, 25)
        assert torch.allclose(ours[i], upstream[0], atol=1e-5)
    assert not torch.allclose(ours[1], sh[1], atol=1e-3)          # and the rotation does something
    # Degree 0 (plain colour) is unaffected by rotation; higher degrees keep their energy.
    assert torch.allclose(ours[..., 0], sh[..., 0], atol=1e-5)
    assert torch.allclose(ours[..., 1:4].norm(dim=-1), sh[..., 1:4].norm(dim=-1), atol=1e-4)


def test_render_uses_the_rasterizer_camera_correctly(backend):
    """A hand-made scene (the synthetic road as coloured points) must come out pixel-exact."""
    chase = ChaseCamera()
    w, h = chase.width, chase.height
    cam2scene = chase.cam2ego                                     # scene frame = ego frame here
    depth = ground_depth(cam2scene, chase.K, w, h)
    on_road = np.isfinite(depth) & (depth < 60.0)
    points = (pixel_rays(chase.K, w, h)[on_road] * depth[on_road][:, None]) @ cam2scene[:3, :3].T + cam2scene[:3, 3]
    colors = fake_nuscenes.ground_color(points[:, 0], points[:, 1]) / 255.0
    n = len(points)
    sh = torch.zeros(n, 25, 3)
    sh[:, 0, :] = torch.from_numpy((colors - 0.5) / 0.28209479177387814)
    identity = torch.zeros(n, 4)
    identity[:, 0] = 1.0
    scene = {"xyz": torch.from_numpy(points.astype(np.float32)), "rot": identity,
             "scale": torch.full((n, 3), 0.01), "opacity": torch.ones(n, 1), "sh": sh}

    rgb, alpha, out_depth = backend.render(scene, cam2scene, chase.K, w, h)
    assert rgb.shape == (h, w, 3) and rgb.dtype == np.uint8
    assert alpha.shape == (h, w) and alpha.dtype == np.uint8 and out_depth.dtype == np.float32
    assert ((alpha == 255) == on_road).all()                      # every point landed on its own pixel
    truth = fake_nuscenes.render_view(cam2scene, chase.K, w, h)
    assert np.abs(rgb[on_road].astype(int) - truth[on_road].astype(int)).max() <= 1
    assert np.abs(out_depth[on_road] - depth[on_road]).max() < 1e-2
    assert (out_depth[~on_road] == 0).all() and (rgb[~on_road] == 0).all()

    # Same scene from a camera moved 2 m to the left and turned: still the right picture.
    from car_render.geometry import look_at
    moved = look_at((-7.5, 2.0, 2.4), (10.0, -1.0, 0.8))
    rgb2, alpha2, _ = backend.render(scene, moved, chase.K, w, h)
    truth2 = fake_nuscenes.render_view(moved, chase.K, w, h)
    seen = alpha2 == 255
    assert seen.mean() > 0.25
    assert np.abs(rgb2[seen].astype(float) - truth2[seen].astype(float)).mean() < 6.0
