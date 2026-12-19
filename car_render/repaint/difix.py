"""One-step diffusion repaint of the rough chase view (Difix), plus CPU stand-ins.

Difix is NVIDIA's single-step image-to-image model for cleaning up renders of
imperfect 3D reconstructions. Its weights are under NVIDIA's non-commercial licence.
"""
from __future__ import annotations

import sys
from typing import Optional

import cv2
import numpy as np

from .. import paths


class PassthroughRepainter:
    """No repaint: shows exactly what the splats and the hole filling produced."""

    name = "none"
    uses_reference = False

    def __call__(self, image: np.ndarray, reference: Optional[np.ndarray] = None) -> np.ndarray:
        return image


class FakeRepainter:
    """Cheap CPU filter with frame-to-frame noise, for exercising the pipeline without a GPU."""

    name = "fake"
    uses_reference = False

    def __init__(self, noise: float = 6.0, seed: int = 0):
        self.noise = noise
        self._rng = np.random.RandomState(seed)

    def __call__(self, image: np.ndarray, reference: Optional[np.ndarray] = None) -> np.ndarray:
        smooth = cv2.bilateralFilter(image, 5, 40, 3)
        grain = cv2.GaussianBlur(self._rng.normal(0, self.noise, image.shape).astype(np.float32), (0, 0), 1.5)
        return np.clip(smooth.astype(np.float32) + grain, 0, 255).astype(np.uint8)


class DifixRepainter:
    """nvidia/difix (image only) or nvidia/difix_ref (image + a real photo as reference)."""

    def __init__(self, with_reference: bool = False, device: str = "cuda", fp16: bool = False,
                 prompt: str = "remove degradation", timestep: int = 199, compile_unet: bool = False):
        import torch
        from PIL import Image

        if str(paths.DIFIX_SRC) not in sys.path:
            sys.path.insert(0, str(paths.DIFIX_SRC))
        from pipeline_difix import DifixPipeline

        self.name = "difix_ref" if with_reference else "difix"
        self.uses_reference = with_reference
        self._torch = torch
        self._Image = Image
        if not 1 <= int(timestep) <= 999:
            raise ValueError("repaint strength (Difix timestep) must be 1-999, got %r" % timestep)
        self._timestep = int(timestep)
        kwargs = {"trust_remote_code": True}
        if fp16:
            kwargs["torch_dtype"] = torch.float16
        self.pipe = DifixPipeline.from_pretrained("nvidia/" + self.name, **kwargs).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        if compile_unet:
            self.pipe.unet = torch.compile(self.pipe.unet, mode="reduce-overhead")
        # The prompt never changes, so run the text encoder once instead of every frame.
        with torch.no_grad():
            self._prompt_embeds = self.pipe.encode_prompt(prompt, device, 1, False)[0]

    def __call__(self, image: np.ndarray, reference: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image.shape[:2]
        if h % 8 or w % 8:
            raise ValueError("Difix needs image sides divisible by 8, got %dx%d" % (w, h))
        ref = None
        if self.uses_reference:
            if reference is None:
                raise ValueError("difix_ref needs a reference image")
            if reference.shape[:2] != (h, w):
                reference = cv2.resize(reference, (w, h), interpolation=cv2.INTER_AREA)
            ref = self._Image.fromarray(reference)
        with self._torch.no_grad():
            result = self.pipe(
                prompt=None, prompt_embeds=self._prompt_embeds, image=self._Image.fromarray(image), ref_image=ref,
                height=h, width=w, num_inference_steps=1, timesteps=[self._timestep], guidance_scale=0.0,
                output_type="np",
            ).images[0]
        return np.clip(result * 255.0 + 0.5, 0, 255).astype(np.uint8)


def make_repainter(kind: str, **options):
    """kind: 'difix', 'difix_ref', 'none' or 'fake'."""
    if kind == "none":
        return PassthroughRepainter()
    if kind == "fake":
        return FakeRepainter()
    if kind in ("difix", "difix_ref"):
        return DifixRepainter(with_reference=(kind == "difix_ref"), **options)
    raise ValueError("unknown repaint model %r (expected difix, difix_ref, none or fake)" % kind)
