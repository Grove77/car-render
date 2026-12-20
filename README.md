# car-render

A third-person "chase" view of a car, drawn from its own cameras, in the spirit of the
[Tesla FSD v15 reality view](https://goremy.ai/blog/articles/tesla-fsd-v15-reality-view-ai-generated-video):
no game engine and no hand-built 3D assets for the surroundings. Two pretrained models do the work.

```
six cameras ──> DrivingForward ──> render from a virtual ──> fill holes, ──> Difix one-step ──> steady ──> browser
 (nuScenes)     3D Gaussians       camera behind the car     add the car     repaint            frames     (WebSocket)
```

1. **[DrivingForward](https://github.com/fangzhou2000/DrivingForward)** turns one set of six camera images into
   a 3D scene (Gaussian splats) in a single pass.
2. That scene is rendered from a camera 7.5 m behind and 2.4 m above the car. The cameras never saw the world
   from there, so the picture has holes and smears.
3. Holes are filled with a sky gradient and neighbouring road, and a simple car model is drawn in
   (the car cannot see itself).
4. **[Difix](https://github.com/nv-tlabs/Difix3D)**, a one-step diffusion model trained to repair exactly this
   kind of render, repaints the frame. It invents what is missing, so expect hallucinations.
5. Each frame is blended with the previous one, moved to where it belongs now, to reduce flicker.

Optionally (`--inpaint sd15`), a Stable Diffusion inpainting model replaces the blurred fill of step 3: it
invents the areas no camera saw. What it invented is kept from frame to frame and moved with the scene; only
areas that newly come into view are invented. See `car_render/repaint/inpaint.py`.

## Status

| Part | State |
| --- | --- |
| Camera feed, chase camera, hole fill, car, frame steadying, worker process, live server, viewer, offline clip script | Run and tested on this PC with synthetic data |
| `infra/bootstrap.sh`, DrivingForward wrapper, Difix (`--repaint difix`), offline clip script | Run on a rented RTX GPU with the real weights and nuScenes mini |
| `--repaint difix_ref` | Fails on the GPU machine, cause not yet found |
| Inpainting of unseen areas (`--inpaint`) | `sd15` run on this PC's CPU on single stills and a simulated camera move. **Not yet run on the GPU or on a real drive**; `sdxl` never run |
| Live server on the GPU machine | **Not yet run** |
| Picture quality | Recognisable but soft; large parts of the chase view are not seen by any camera |

## Try it on this PC (no GPU, no downloads)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements\dev.txt
.venv\Scripts\python -m pytest tests
.venv\Scripts\python scripts\local_demo.py          # then open http://localhost:8000
```

![local demo](docs/local-demo.png)

The demo uses a synthetic recording of a painted road and a flat-road CPU stand-in for the 3D model, so it
shows the plumbing, not the picture the real models give. It runs at about 1 frame per second because the
stand-in is slow.

## Cloud

The local RTX 2070 (8 GB) is too small for this, so the real pipeline runs on a rented GPU.

**Machine.** One RTX A6000 (48 GB) or RTX 3090 (24 GB) on RunPod, Lambda or Vast.ai, started from the image
`nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04`, with 60 GB of disk. DrivingForward is tied to PyTorch 1.12 and
CUDA 11.3, which do not support RTX 40/50-series cards, so do not pick a 4090.

**Setup.**

```bash
apt-get update && apt-get install -y git        # the base image has no git
git clone https://github.com/Grove77/car-render.git && cd car-render
NUSCENES_TERMS_ACCEPTED=1 bash infra/bootstrap.sh
```

The script builds two Python 3.8 environments (`envs/splat` for DrivingForward, `envs/repaint` for everything
else), downloads the DrivingForward and Difix weights and, only if you set `NUSCENES_TERMS_ACCEPTED=1`, the
4 GB nuScenes mini set. Set it only after registering at [nuscenes.org](https://www.nuscenes.org/nuscenes) and
accepting the [terms of use](https://www.nuscenes.org/terms-of-use).

**Step 1: offline proof.** Render 20 seconds as slowly as it takes and look at the result before anything else:

```bash
envs/repaint/bin/python scripts/offline_clip.py --scene 0 --seconds 20 --out runs/proof
```

`runs/proof/clip.mp4` is a 2x2 grid: front camera, raw 3D render, holes filled plus car, final frame.
Compare repaint settings without running the 3D model again:

```bash
envs/repaint/bin/python scripts/offline_clip.py --out runs/proof --reuse-renders --repaint difix_ref --tag ref
envs/repaint/bin/python scripts/offline_clip.py --out runs/proof --reuse-renders --repaint none --tag raw
```

This is the quality gate from the plan. If the final frame is not recognisably the street in the front
camera, tuning speed is pointless and the fallback is fine-tuning Difix on chase-view pairs.

**Step 2: live.**

```bash
envs/repaint/bin/python -m car_render.serve.server --scene 0 --fp16
```

The server listens on localhost only. From this PC, open a tunnel and then the page:

```powershell
ssh -L 8000:localhost:8000 <user>@<machine>
# browse to http://localhost:8000
```

The page shows frames per second, how far the picture lags behind the cameras, and the time each stage takes.

## Settings worth knowing

| Option | Effect |
| --- | --- |
| `--repaint difix` / `difix_ref` / `none` | Difix alone, Difix with the front camera as a reference image, or no repaint |
| `--min-footprint 0.5` | Minimum size of each Gaussian relative to its source pixel. Raise it if the chase view is speckled with gaps, set 0 for the model's output as is |
| `--edge-threshold 0.08` | Drops 3D points where depth jumps between neighbouring pixels. These sit on object outlines and show up as streaks from the chase view. Lower removes more, 0 keeps everything |
| `--road-memory 12` | Remembers the road within this many metres of the car, to fill the area next to and under the car that no camera sees. 0 turns it off |
| `--road-fill 0.6` | Grows road points towards their neighbours so the road looks solid from above. 0 turns it off |
| `--max-view-angle 78` | Drops surfaces other than the road that their camera saw nearly edge-on, which smear into stripes. 0 keeps them |
| `--repaint-strength 199` | Difix timestep: how large a correction its single step makes. It was trained at 199; higher values are experimental |
| `--inpaint sd15` / `sdxl` / `none` | A Stable Diffusion inpainting model invents the parts no camera saw, instead of the blurred fill. What it paints is made up. Off by default, and meant for offline clips: it runs a 20-step diffusion model, which is far too slow for the live view |
| `--inpaint-fresh` | Invent the unseen parts again in every frame. Sharper stills, but the invented parts change from frame to frame |
| `--inpaint-steps 20`, `--inpaint-prompt "..."` | Denoising steps, and a description of what the invented parts should show |
| `--temporal-keep 0.65` | How much of the previous frame is kept where frames agree. 0 turns steadying off |
| `--fp16`, `--compile` | Half precision and `torch.compile` for the repaint model |
| `--width 512 --height 288` | Output size. Difix cost grows with pixel count |
| `--chase-back`, `--chase-up`, `--hfov` | Where the virtual camera sits |
| `--feed-hz 10` | How often a new camera set goes to the 3D model. The view camera keeps moving in between |
| `--update-every N` (offline) | Rebuild the 3D scene only every N frames |

## Layout

```
car_render/
  geometry.py          poses, camera maths, the chase camera
  feeds/               CameraFeed interface, nuScenes reader, replay clock
  splat/               worker process (own Python env) that builds and renders the 3D scene
    df_model.py        DrivingForward wrapper
    ipm_backend.py     CPU flat-road stand-in used by tests and the local demo
  compose/             hole fill, car sprite, frame steadying
  repaint/difix.py     Difix wrapper
  repaint/inpaint.py   optional Stable Diffusion inpainting of the areas no camera saw
  pipeline.py          frame composer and the live two-thread pipeline
  serve/               WebSocket server and the viewer page
scripts/               offline_clip.py, local_demo.py
infra/bootstrap.sh     cloud machine setup
tests/                 CPU tests, including a synthetic dataset in nuScenes format
third_party/           DrivingForward and Difix3D as git submodules
```

Conventions: the car frame has x forward, y left, z up, with the road at z = 0. Cameras are OpenCV style
(x right, y down, z forward). A pose named `a2b` maps points from frame a to frame b.

To use another source of footage (Tesla dashcam clips, say), implement `CameraFeed` in `car_render/feeds/base.py`.
It needs camera calibration and the car's pose over time, which dashcam clips do not ship with, and
DrivingForward was trained only on the nuScenes camera layout.

## Licences

Both models and the dataset restrict commercial use. This is a research prototype.

- DrivingForward: MIT. Its pretrained weights were trained on nuScenes.
- Difix weights (`nvidia/difix`, `nvidia/difix_ref`): NVIDIA licence, non-commercial use only.
- nuScenes: CC BY-NC-SA 4.0, non-commercial, registration required.
- Inpainting models, downloaded on first use of `--inpaint`: `stable-diffusion-v1-5/stable-diffusion-inpainting`
  (CreativeML OpenRAIL-M, about 2 GB) and `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` (OpenRAIL++, about 7 GB).
