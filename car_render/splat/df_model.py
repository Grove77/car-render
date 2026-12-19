"""DrivingForward as a library: six images in, 3D Gaussians out, rendered from any camera.

Runs only inside the DrivingForward environment (Python 3.8, torch 1.12, CUDA 11.3).
The upstream repo is a training/evaluation script, so this module rebuilds its
single-frame ("SF") inference path directly from the two networks and skips the
dataset, loss and pose code entirely.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Optional

import numpy as np

CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_BACK")


def _log(message: str) -> None:
    sys.stderr.write("[drivingforward] %s\n" % message)
    sys.stderr.flush()


def _prepare_imports(df_root: Path) -> None:
    root = str(df_root)
    if root not in sys.path:
        sys.path.insert(0, root)

    # models/__init__.py imports the trainer class, which drags in the dataset code and
    # the dgp/packnet data stack. Register a bare package so that only the submodules
    # asked for (models.gaussian) are loaded.
    if "models" not in sys.modules:
        package = types.ModuleType("models")
        package.__path__ = [os.path.join(root, "models")]
        sys.modules["models"] = package

    # network/volumetric_fusionnet.py imports pytorch3d for a training-only augmentation.
    try:
        import pytorch3d.transforms  # noqa: F401
    except ImportError:
        def _training_only(*_args, **_kwargs):
            raise NotImplementedError("pytorch3d is not installed; it is only needed for training")

        transforms = types.ModuleType("pytorch3d.transforms")
        transforms.axis_angle_to_matrix = _training_only
        transforms.matrix_to_euler_angles = _training_only
        package = types.ModuleType("pytorch3d")
        package.transforms = transforms
        sys.modules["pytorch3d"] = package
        sys.modules["pytorch3d.transforms"] = transforms


def _load_strict(net, path: Path, name: str):
    """Load a checkpoint and fail loudly on missing weights.

    Upstream silently drops keys that do not match, which would leave layers randomly
    initialised and produce garbage with no error.
    """
    import torch

    if not path.exists():
        raise FileNotFoundError("%s weights not found at %s" % (name, path))
    state = torch.load(str(path), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    _match_conv_kernels(net, state, name)
    own = net.state_dict()
    mismatched = ["%s: checkpoint %s, model %s" % (k, tuple(v.shape), tuple(own[k].shape))
                  for k, v in state.items() if k in own and tuple(v.shape) != tuple(own[k].shape)]
    if mismatched:
        raise RuntimeError("%s checkpoint %s does not fit the model code (%d tensors):\n  %s"
                           % (name, path, len(mismatched), "\n  ".join(mismatched)))
    result = net.load_state_dict(state, strict=False)
    if result.missing_keys:
        raise RuntimeError("%s checkpoint %s lacks %d weights, e.g. %s"
                           % (name, path, len(result.missing_keys), result.missing_keys[:5]))
    if result.unexpected_keys:
        _log("%s: ignored %d extra checkpoint entries, e.g. %s"
             % (name, len(result.unexpected_keys), result.unexpected_keys[:3]))


def _match_conv_kernels(net, state: dict, name: str) -> None:
    """Rebuild convolutions whose kernel size differs from the checkpoint's.

    The released gs_net.pth has a 3x3 shortcut convolution where the released code builds
    a 1x1 one. Same channels and stride, "same" padding, so the output size is unchanged.
    """
    import torch

    modules = dict(net.named_modules())
    for key, value in state.items():
        if not key.endswith(".weight") or value.dim() != 4:
            continue
        conv = modules.get(key[: -len(".weight")])
        if not isinstance(conv, torch.nn.Conv2d):
            continue
        shape = tuple(value.shape)
        if shape == tuple(conv.weight.shape) or shape[:2] != tuple(conv.weight.shape[:2]):
            continue
        kernel = shape[2:]
        new = torch.nn.Conv2d(conv.in_channels, conv.out_channels, kernel, stride=conv.stride,
                              padding=(kernel[0] // 2, kernel[1] // 2), dilation=conv.dilation,
                              groups=conv.groups, bias=conv.bias is not None)
        new = new.to(conv.weight.device)
        parent_name, _, child = key[: -len(".weight")].rpartition(".")
        setattr(modules[parent_name] if parent_name else net, child, new)
        _log("%s: %s uses a %dx%d kernel in the checkpoint, %dx%d in the code; using the checkpoint's"
             % (name, key[: -len(".weight")], kernel[0], kernel[1], conv.kernel_size[0], conv.kernel_size[1]))


def load_config(df_root: Path) -> dict:
    """Upstream nuScenes config, set up for single-frame inference on one set of six images."""
    import yaml

    with open(str(Path(df_root) / "configs" / "nuscenes" / "main.yaml"), "r") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["num_cams"] = len(cfg["data"]["cameras"])
    cfg["model"]["mode"] = "eval"
    cfg["model"]["novel_view_mode"] = "SF"
    cfg["model"]["weights_init"] = False   # no ImageNet download; the checkpoint has every weight
    cfg["training"]["batch_size"] = 1
    if tuple(cfg["data"]["cameras"]) != CAMERAS:
        raise RuntimeError("DrivingForward camera order changed upstream: %s" % cfg["data"]["cameras"])
    return cfg


class DrivingForwardBackend:
    name = "drivingforward"

    def __init__(self, df_root: str, weights: str, device: str = "cuda", fp16: bool = False,
                 min_footprint: float = 0.5, min_opacity: float = 0.0, zfar: float = 200.0,
                 edge_threshold: float = 0.08, road_memory: float = 12.0, road_fill: float = 0.6,
                 max_view_angle: float = 78.0):
        import torch

        from . import df_scene

        self.torch = torch
        self.device = torch.device(device)
        self.fp16 = fp16
        self.min_footprint = min_footprint
        self.min_opacity = min_opacity
        self.zfar = zfar
        self.edge_threshold = float(edge_threshold)
        self.road_memory = float(road_memory)
        self.road_fill = float(road_fill)
        self.max_view_angle = float(max_view_angle)
        self._scene = df_scene
        self.memory = df_scene.GroundMemory(radius=self.road_memory) if self.road_memory > 0 else None
        self._builds = 0

        df_root = Path(df_root)
        _prepare_imports(df_root)
        from models.gaussian import GaussianNetwork, depth2pc, getProjectionMatrix, rotate_sh
        from network import DepthNetwork
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

        self._depth2pc = depth2pc
        self._rotate_sh = rotate_sh
        self._projection = getProjectionMatrix
        self._RasterSettings = GaussianRasterizationSettings
        self._Rasterizer = GaussianRasterizer

        cfg = load_config(df_root)
        self.height = int(cfg["training"]["height"])
        self.width = int(cfg["training"]["width"])
        self.min_depth = float(cfg["training"]["min_depth"])
        self.max_depth = float(cfg["training"]["max_depth"])
        self.focal_scale = float(cfg["training"]["focal_length_scale"])
        self.fusion_scale = int(cfg["model"]["fusion_level"]) + 1

        self.depth_net = DepthNetwork(cfg).to(self.device).eval()
        self.gs_net = GaussianNetwork(rgb_dim=3, depth_dim=1).to(self.device).eval()
        weights = Path(weights)
        _load_strict(self.depth_net, weights / "depth_net.pth", "depth_net")
        _load_strict(self.gs_net, weights / "gs_net.pth", "gs_net")

        # Per-camera masks of the car's own body (1 = usable pixel), as upstream loads them.
        from PIL import Image
        resample = getattr(Image, "LANCZOS", None) or Image.ANTIALIAS
        masks = []
        for cam in CAMERAS:
            mask = Image.open(str(df_root / "dataset" / "nuscenes_mask" / ("%s_mask.png" % cam))).convert("L")
            masks.append(np.asarray(mask.resize((self.width, self.height), resample), dtype=np.float32) / 255.0)
        self.mask = torch.from_numpy(np.stack(masks))[None, :, None].to(self.device)   # [1, 6, 1, H, W]
        _log("ready: %dx%d input, weights from %s" % (self.width, self.height, weights))
        if self.device.type == "cuda":
            major, minor = torch.cuda.get_device_capability(self.device)
            _log("GPU: %s (compute capability %d.%d), torch %s, CUDA %s"
                 % (torch.cuda.get_device_name(self.device), major, minor, torch.__version__, torch.version.cuda))
            if (major, minor) > (8, 6):
                _log("warning: torch %s was built for GPUs up to compute capability 8.6 (RTX 30 / A6000); "
                     "this card is newer and may fail inside CUDA libraries" % torch.__version__)

    def describe(self) -> dict:
        return {"backend": self.name, "input_size": [self.width, self.height], "fp16": self.fp16,
                "min_footprint": self.min_footprint, "edge_threshold": self.edge_threshold,
                "road_memory": self.road_memory, "road_fill": self.road_fill,
                "max_view_angle": self.max_view_angle}

    def build(self, images: np.ndarray, K: np.ndarray, cam2ego: np.ndarray,
              ego2global: Optional[np.ndarray] = None, stamp_us: Optional[int] = None) -> dict:
        """Gaussians in the car frame. The car's pose and the time are needed for road memory."""
        torch = self.torch
        F = torch.nn.functional
        n, h, w, _ = images.shape
        if (n, h, w) != (len(CAMERAS), self.height, self.width):
            raise ValueError("expected %d images of %dx%d, got %d of %dx%d"
                             % (len(CAMERAS), self.width, self.height, n, w, h))
        dev = self.device
        with torch.no_grad():
            img = torch.from_numpy(np.ascontiguousarray(images)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            K4 = torch.eye(4, device=dev).repeat(n, 1, 1)
            K4[:, :3, :3] = torch.from_numpy(np.asarray(K, dtype=np.float32)).to(dev)
            cam2ego = np.asarray(cam2ego, dtype=np.float64)
            c2e = torch.from_numpy(cam2ego.astype(np.float32)).to(dev)
            e2c = torch.from_numpy(np.linalg.inv(cam2ego).astype(np.float32)).to(dev)
            K_fusion = K4.clone()
            K_fusion[:, :2, :] /= 2 ** self.fusion_scale

            inputs = {
                ("color_aug", 0, 0): img[None],
                "mask": self.mask,
                ("K", self.fusion_scale): K_fusion[None],
                ("inv_K", self.fusion_scale): torch.linalg.pinv(K_fusion)[None],
                "extrinsics": c2e[None],
                "extrinsics_inv": e2c[None],
            }
            with torch.cuda.amp.autocast(enabled=self.fp16):
                out = self.depth_net(inputs)
                disp = torch.cat([out[("cam", c)][("disp", 0)] for c in range(n)]).float()
                feats = [torch.cat([out[("cam", c)][("img_feat", 0, 0)][i] for c in range(n)]) for i in range(3)]

                # Same as DrivingForwardModel.to_depth: the network predicts depth for a camera
                # with a focal length of `focal_scale` pixels; rescale to the real one.
                disp = F.interpolate(disp, [h, w], mode="bilinear", align_corners=False)
                min_disp, max_disp = 1.0 / self.max_depth, 1.0 / self.min_depth
                depth = 1.0 / (min_disp + (max_disp - min_disp) * disp)
                depth = depth * K4[:, 0, 0].view(n, 1, 1, 1) / self.focal_scale

                rot, scale, opacity, sh = self.gs_net(img, depth, feats)
            rot, scale, opacity, sh = rot.float(), scale.float(), opacity.float(), sh.float()

            xyz = self._depth2pc(depth, e2c, K4)                                   # [6, HW, 3] ego frame
            # Spherical harmonics are predicted in each camera's frame; turn them into the
            # ego frame. sh is [6, HW, 1, 1, 3, 25], so the rotations need one singleton axis
            # per middle dimension (the same shape upstream builds, here for all six cameras).
            sh = self._rotate_sh(sh, c2e[:, :3, :3].reshape(n, 1, 1, 1, 1, 3, 3))

            flat_depth = depth.reshape(n, -1)
            rot = rot.permute(0, 2, 3, 1).reshape(n, -1, 4)
            scale = scale.permute(0, 2, 3, 1).reshape(n, -1, 3)
            opacity = opacity.permute(0, 2, 3, 1).reshape(n, -1, 1)
            sh = sh.reshape(n, h * w, 3, -1).permute(0, 1, 3, 2)                   # [6, HW, 25, 3]

            if self.min_footprint > 0:
                # The network caps every Gaussian at 1 cm, which is enough from the camera that
                # saw it but leaves gaps from a new viewpoint. Keep each one at least a fraction
                # of the size of the pixel it came from.
                footprint = flat_depth / K4[:, 0, 0].view(n, 1)
                scale = torch.maximum(scale, (self.min_footprint * footprint)[..., None])

            road = self._scene.near_ground(xyz)
            spacing, facing = self._scene.surface_shape(xyz.reshape(n, h, w, 3), c2e[:, :3, 3])
            spacing, facing = spacing.reshape(n, -1), facing.reshape(n, -1)
            if self.road_fill > 0:
                # A camera sees the road at a shallow angle, so neighbouring road pixels land
                # 10-20 cm apart while each Gaussian is about 1 cm: from above, the road falls
                # apart into thin lines. Make road Gaussians wide enough to meet their neighbours.
                fill = (self.road_fill * spacing).clamp_max(0.4)
                fill = torch.where(road, fill, torch.zeros_like(fill))
                scale = torch.maximum(scale, fill[..., None])

            keep = (flat_depth > 0) & (self.mask.reshape(n, -1) > 0.5)
            if self.min_opacity > 0:
                keep &= opacity[..., 0] >= self.min_opacity
            edges = 0
            if self.edge_threshold > 0:
                # Pixels on an object's outline get a depth between the object and what is
                # behind it, and show up from a new viewpoint as streaks in mid-air. Drop them,
                # except on the road, where a steep depth change is just the shallow view angle.
                streak = self._scene.depth_edge_mask(depth, self.edge_threshold).reshape(n, -1)
                streak &= ~road
                edges = int((streak & keep).sum())
                keep &= ~streak
            grazing = 0
            if self.max_view_angle > 0:
                # Walls and vehicles a camera saw almost edge-on are smeared over many metres
                # per pixel; from the chase camera they become curtains of stripes. Drop them
                # and leave the hole to the repaint. The road is exempt: it is always grazing.
                steep = (facing < float(np.cos(np.radians(self.max_view_angle)))) & ~road
                grazing = int((steep & keep).sum())
                keep &= ~steep
            scene = {
                "xyz": xyz[keep].contiguous(),
                "rot": rot[keep].contiguous(),
                "scale": scale[keep].contiguous(),
                "opacity": opacity[keep].contiguous(),
                "sh": sh[keep].contiguous(),
            }
            remembered = 0
            if self.memory is not None and ego2global is not None and stamp_us is not None:
                extra = self.memory.update(scene, ego2global, stamp_us)
                if extra is not None:
                    remembered = int(extra["xyz"].shape[0])
                    scene = {k: torch.cat([scene[k], extra[k]]) for k in self._scene.KEYS}
            if self._builds % 50 == 0:
                _log("scene %d: %d Gaussians, dropped %d at depth edges and %d seen edge-on, "
                     "%d remembered road" % (self._builds, scene["xyz"].shape[0], edges, grazing, remembered))
            self._builds += 1
            return scene

    def _rasterize(self, scene: dict, settings, shs=None, colors=None):
        xyz = scene["xyz"]
        rasterizer = self._Rasterizer(raster_settings=settings)
        out = rasterizer(means3D=xyz, means2D=self.torch.zeros_like(xyz), shs=shs, colors_precomp=colors,
                         opacities=scene["opacity"], scales=scene["scale"], rotations=scene["rot"],
                         cov3D_precomp=None)
        return out[0]

    def render(self, scene: dict, cam2scene: np.ndarray, K: np.ndarray, width: int, height: int):
        torch = self.torch
        dev = self.device
        with torch.no_grad():
            scene2cam = np.linalg.inv(np.asarray(cam2scene, dtype=np.float64))
            view = torch.from_numpy(scene2cam.astype(np.float32)).to(dev)
            # The rasterizer multiplies row vectors, hence the transposes (as upstream does).
            world_view = view.transpose(0, 1)
            projection = self._projection(znear=0.01, zfar=self.zfar, K=K, h=height, w=width).transpose(0, 1).to(dev)
            settings = self._RasterSettings(
                image_height=int(height), image_width=int(width),
                tanfovx=float(width / (2.0 * K[0, 0])), tanfovy=float(height / (2.0 * K[1, 1])),
                bg=torch.zeros(3, device=dev), scale_modifier=1.0,
                viewmatrix=world_view, projmatrix=world_view @ projection, sh_degree=3,
                campos=world_view.inverse()[3, :3], prefiltered=False, debug=False, antialiasing=False,
            )
            color = self._rasterize(scene, settings, shs=scene["sh"])

            # Second pass with constant "colours" (1, camera depth, 0): over a black background
            # the first channel comes out as coverage and the second as coverage-weighted depth.
            xyz = scene["xyz"]
            z = (xyz * view[2, :3]).sum(dim=1) + view[2, 3]
            aux = torch.stack([torch.ones_like(z), z, torch.zeros_like(z)], dim=1)
            aux = self._rasterize(scene, settings, colors=aux)
            alpha = aux[0].clamp(0, 1)
            depth = torch.where(alpha > 1e-3, aux[1] / alpha.clamp_min(1e-3), torch.zeros_like(alpha))
            rgb = (color / alpha.clamp_min(1e-3)).clamp(0, 1)                      # undo the black background

            rgb = (rgb.permute(1, 2, 0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
            alpha = (alpha * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
            return rgb, alpha, depth.cpu().numpy().astype(np.float32)
