"""CPU stand-in for the CUDA Gaussian rasterizer, with the same interface and conventions.

The real ``diff_gaussian_rasterization`` extension only builds with CUDA. This one draws
every Gaussian as a single pixel (nearest wins), but it reads the camera exactly as the
CUDA code does, so a wrong transpose, field of view or camera position shows up as a
failed assertion or a shifted picture:

* points are row vectors: ``p_view = [x y z 1] @ viewmatrix``, ``p_clip = [x y z 1] @ projmatrix``
* pixel = ((ndc + 1) * size - 1) / 2, so pixel centres sit at integer coordinates
* points with view depth <= 0.2 are culled
* colour from spherical harmonics starts with 0.2820948 * dc + 0.5
"""
from typing import NamedTuple

import torch

SH_C0 = 0.28209479177387814


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    prefiltered: bool
    debug: bool
    antialiasing: bool


class GaussianRasterizer:
    def __init__(self, raster_settings: GaussianRasterizationSettings):
        self.raster_settings = raster_settings

    def __call__(self, means3D, means2D, opacities, shs=None, colors_precomp=None, scales=None,
                 rotations=None, cov3D_precomp=None):
        s = self.raster_settings
        if (shs is None) == (colors_precomp is None):
            raise Exception("Please provide excatly one of either SHs or precomputed colors!")
        n = means3D.shape[0]
        assert means2D.shape == means3D.shape and opacities.shape == (n, 1)
        assert scales.shape == (n, 3) and rotations.shape == (n, 4)
        height, width = s.image_height, s.image_width

        hom = torch.cat([means3D, torch.ones(n, 1)], dim=1)
        p_view = hom @ s.viewmatrix
        p_clip = hom @ s.projmatrix
        assert torch.allclose(p_view[:, 3], torch.ones(n), atol=1e-4), "viewmatrix is not a transposed rigid pose"

        # The settings describe one camera three times over; they must agree.
        view_inv = torch.inverse(s.viewmatrix)
        assert torch.allclose(view_inv[3, :3], s.campos, atol=1e-3), "campos is not the camera centre"
        proj = view_inv @ s.projmatrix                       # projection alone, row-vector form
        assert abs(float(proj[0, 0]) - 1.0 / s.tanfovx) < 1e-3 * abs(float(proj[0, 0])), "tanfovx disagrees"
        assert abs(float(proj[1, 1]) - 1.0 / s.tanfovy) < 1e-3 * abs(float(proj[1, 1])), "tanfovy disagrees"

        w = 1.0 / (p_clip[:, 3] + 1e-7)
        px = ((p_clip[:, 0] * w + 1.0) * width - 1.0) * 0.5
        py = ((p_clip[:, 1] * w + 1.0) * height - 1.0) * 0.5
        depth = p_view[:, 2]
        ix, iy = torch.round(px).long(), torch.round(py).long()
        visible = (depth > 0.2) & (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)

        if colors_precomp is not None:
            colors = colors_precomp
        else:
            assert shs.shape[0] == n and shs.shape[2] == 3 and shs.shape[1] >= (s.sh_degree + 1) ** 2
            colors = (SH_C0 * shs[:, 0, :] + 0.5).clamp_min(0)

        order = torch.argsort(depth[visible], descending=True)          # far first, near overwrites
        flat = (iy[visible] * width + ix[visible])[order]
        image = s.bg.reshape(3, 1).repeat(1, height * width)
        image[:, flat] = colors[visible][order].t()
        inv_depth = torch.zeros(height * width)
        inv_depth[flat] = 1.0 / depth[visible][order]
        radii = visible.int()
        return image.reshape(3, height, width), radii, inv_depth.reshape(1, height, width)
