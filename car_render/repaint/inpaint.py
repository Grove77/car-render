"""Invent the parts of the chase view that no camera saw.

The 3D render has holes: behind and above objects, next to and under the car, parts of
the sky. ``HoleInpainter`` hands exactly those pixels to a Stable Diffusion inpainting
model, which paints something plausible given the rest of the picture. Pixels the cameras
did see are returned unchanged.

What it paints is made up, and it would be made up differently in every frame. To keep
a video steady, what was invented for the previous frame is kept and moved to where it
belongs now; the model is only asked for areas that have newly come into view. Kept
pixels are copied, never sent through the model again: doing that every frame (even
lightly) wrecks the picture within a few frames.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

MODELS = {
    "sd15": "stable-diffusion-v1-5/stable-diffusion-inpainting",
    "sdxl": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
}
PROMPT = "wide photo of a city street, asphalt road, lane markings, kerb, buildings, trees, sky, daylight"
NEGATIVE = ("blurry, smooth, fog, cartoon, painting, text, watermark, distorted, deformed, people, "
            "car interior, dashboard, windshield, mirror, screen, frame, border")


class _Layer:
    """The picture of one model run, and where each pixel of the current view lies in it.

    Following the camera by updating that lookup, instead of moving the picture itself
    every frame, means the picture is resampled once however many frames have passed.
    """

    def __init__(self, image: np.ndarray, owns: np.ndarray):
        h, w = owns.shape
        self.image = image
        self.owns = owns.astype(np.uint8)                   # the pixels this run invented
        self.map_x, self.map_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.valid = np.ones((h, w), np.uint8)              # lookup unbroken since the run

    def follow(self, map_x: np.ndarray, map_y: np.ndarray, carried: np.ndarray) -> None:
        """The view moved: ``map_x, map_y`` say where each pixel was in the previous frame."""
        edge = cv2.BORDER_REPLICATE
        self.valid = cv2.remap(self.valid, map_x, map_y, cv2.INTER_NEAREST, borderMode=edge) & carried
        self.map_x = cv2.remap(self.map_x, map_x, map_y, cv2.INTER_LINEAR, borderMode=edge)
        self.map_y = cv2.remap(self.map_y, map_x, map_y, cv2.INTER_LINEAR, borderMode=edge)

    def covers(self) -> np.ndarray:
        """Pixels of the current view that this run invented."""
        owned = cv2.remap(self.owns, self.map_x, self.map_y, cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return (owned & self.valid) > 0

    def sample(self) -> np.ndarray:
        return cv2.remap(self.image, self.map_x, self.map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


class HoleInpainter:
    def __init__(self, model: str = "sd15", device: Optional[str] = None, steps: int = 20, keep: bool = True,
                 guidance: float = 6.0, prompt: str = PROMPT, negative: str = NEGATIVE, seed: int = 0,
                 grow: int = 3, overlap: int = 16, min_new: float = 0.01, max_layers: int = 32, pipe=None):
        """
        model      'sd15', 'sdxl' or a Hugging Face repository with an inpainting pipeline
        device     'cuda' or 'cpu'; None picks the GPU when there is one
        steps      denoising steps
        keep       keep the previous frame's invention and only add to it. False invents
                   everything from scratch in every frame: sharper stills, flickering video.
        grow       pixels by which holes are widened, to repaint the ragged rim of the render
        overlap    pixels of kept invention next to a new area that are invented again with it,
                   so that the model has room to paint more than a sliver
        min_new    share of the frame that must be waiting to be invented before the model is
                   run; until then those pixels show the plain fill
        max_layers how many model runs' pictures are remembered at full sharpness. Older
                   inventions stay, but soften with every frame.
        pipe       an already loaded pipeline (tests)
        """
        self.max_layers = int(max_layers)
        self.name = model if model in MODELS else model.split("/")[-1]
        self.steps, self.keep, self.guidance = int(steps), bool(keep), float(guidance)
        self.prompt, self.negative, self.seed = prompt, negative, int(seed)
        self.grow, self.overlap, self.min_new = int(grow), int(overlap), float(min_new)
        # SDXL inpainting ignores the picture under the mask at strength 1 and goes grey.
        self.strength = 0.99 if "xl" in self.name.lower() else 1.0
        self.runs = 0                  # how often the model has been run
        self.reset()
        if pipe is None:
            pipe = self._load(MODELS.get(model, model), device)
        self.pipe = pipe

    def reset(self) -> None:
        """Forget the previous frame (the camera jumped somewhere else)."""
        self._last = None              # previous frame: the render with its holes and their rim painted
        self._pending = None           # its pixels that hold no invention: plain fill, or the car
        self._layers = []              # the picture of each model run whose invention is still in view

    @staticmethod
    def _load(repo: str, device: str):
        import torch
        from diffusers import AutoPipelineForInpainting

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        half = str(device).startswith("cuda")
        kwargs = {"torch_dtype": torch.float16 if half else torch.float32, "variant": "fp16"}
        if "xl" not in repo.lower():
            kwargs.update(safety_checker=None, requires_safety_checker=False)
        pipe = AutoPipelineForInpainting.from_pretrained(repo, **kwargs).to(device)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def __call__(self, image: np.ndarray, hole: np.ndarray,
                 flow: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
                 protect: Optional[np.ndarray] = None) -> np.ndarray:
        """
        image     uint8 [H, W, 3], holes already filled with something neutral
        hole      bool [H, W], True where the model may paint
        flow      (map_x, map_y, usable) from ``TemporalBlender.flow_from_previous``: where each
                  pixel was in the previous frame. None: nothing is carried over.
        protect   bool [H, W], pixels that must come back exactly as given (the drawn car)
        """
        h, w = image.shape[:2]
        if h % 8 or w % 8:
            raise ValueError("inpainting needs image sides divisible by 8, got %dx%d" % (w, h))
        if protect is not None:
            hole = hole & ~protect

        # Split the holes into what the previous frame already has an invention for, and
        # what is new (or was left waiting last time).
        painted, new = image, hole
        if self.keep and flow is not None and self._last is not None and self._last.shape == image.shape:
            map_x, map_y, usable = flow
            # Linear: this picture is moved again every frame, and cubic resampling applied
            # over and over amplifies its own overshoot into noise.
            before = cv2.remap(self._last, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            waiting = cv2.remap(self._pending.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_REPLICATE) > 0
            carried = usable & ~waiting
            new = hole & ~carried
            # Carried over along the rim of the holes too; otherwise the ragged edge of the
            # render, which was painted over when the area was invented, shows up again.
            near = (self._grown(hole, self.grow) > 0) & carried
            if protect is not None:
                near &= ~protect
            # `before` has been resampled once per frame since it was painted, which blurs
            # it. Where a model run's own picture is still around, take it from there instead.
            alive = []
            for layer in self._layers:
                layer.follow(map_x, map_y, carried)
                use = layer.covers() & near
                if use.any():
                    before[use] = layer.sample()[use]
                    alive.append(layer)
            self._layers = alive[-self.max_layers:] if self.max_layers > 0 else []
            painted = image.copy()
            painted[near] = before[near]

        if new.any() and (new is hole or new.sum() >= self.min_new * new.size):
            region = self._grown(new, self.grow)
            if new is not hole and self.overlap > 0:
                region |= self._grown(new, self.overlap) & hole.astype(np.uint8)
            if protect is not None:
                region[protect] = 0
            result = self._run(painted, region)
            self.runs += 1
            # Only the region itself is taken from the model (with a soft edge). The rest of
            # its output is a slightly degraded copy of the input and is thrown away.
            weight = cv2.GaussianBlur(region.astype(np.float32), (0, 0), 2.0) * region
            weight[new] = 1.0
            painted = self._mix(painted, result, weight)
            if self.keep and self.max_layers > 0:
                self._layers.append(_Layer(painted, weight >= 0.5))
            new = np.zeros_like(hole)

        # Around the holes the result fades into the render over a few pixels; everything
        # further away is returned untouched.
        blend = cv2.GaussianBlur(self._grown(hole, self.grow).astype(np.float32), (0, 0), max(self.grow, 1))
        blend[hole] = 1.0
        if protect is not None:
            blend[protect] = 0.0
        out = self._mix(image, painted, blend)
        # Remembered is the picture before that fade, so the rim does not wash out a little
        # more with every frame. Protected pixels (the drawn car) must not be carried over:
        # the road that comes out from under the car is new, not a copy of the car.
        self._last, self._pending = painted, (new if protect is None else new | protect)
        return out

    @staticmethod
    def _grown(region: np.ndarray, by: int) -> np.ndarray:
        """The region widened by ``by`` pixels, as a 0/1 uint8 mask."""
        mask = region.astype(np.uint8)
        if by > 0:
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * by + 1, 2 * by + 1)))
        return mask

    @staticmethod
    def _mix(base: np.ndarray, other: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """base where weight is 0, other where it is 1. Exact at both ends."""
        if base is other:
            return base
        mixed = base.astype(np.float32) + weight[..., None] * (other.astype(np.float32) - base.astype(np.float32))
        return np.clip(mixed + 0.5, 0, 255).astype(np.uint8)

    def _run(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        import torch
        from PIL import Image

        h, w = image.shape[:2]
        generator = torch.Generator(device="cpu").manual_seed(self.seed + self.runs)
        with torch.no_grad():
            result = self.pipe(
                prompt=self.prompt, negative_prompt=self.negative,
                image=Image.fromarray(image), mask_image=Image.fromarray(mask * 255),
                height=h, width=w, strength=self.strength, num_inference_steps=self.steps,
                guidance_scale=self.guidance, generator=generator, output_type="np",
            ).images[0]
        return np.clip(result * 255.0 + 0.5, 0, 255).astype(np.uint8)
