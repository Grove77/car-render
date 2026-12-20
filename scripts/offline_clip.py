"""Render a recorded scene to a side-by-side video, frame by frame, as slowly as it takes.

    python scripts/offline_clip.py --scene 0 --seconds 20 --out runs/proof

This is the quality check that comes before any live work: it shows what the
pipeline produces when speed is not a concern. The video is a 2x2 grid:

    front camera        | chase view straight from the 3D model (holes in black)
    holes filled + car  | final frame after the repaint

The raw 3D renders are kept in <out>/renders, so repaint settings can be compared
without running the 3D model again:

    python scripts/offline_clip.py --out runs/proof --reuse-renders --repaint difix_ref --tag ref
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import car_render  # noqa: E402,F401  before NumPy: it limits BLAS threads (see car_render/__init__.py)
import cv2  # noqa: E402
import imageio  # noqa: E402
import numpy as np  # noqa: E402

from car_render.serve.server import add_pipeline_args, make_composer, make_feed, make_splat  # noqa: E402
from car_render.splat.client import SplatRender  # noqa: E402


def label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.putText(out, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save_render(path: Path, render: SplatRender, cam2global: np.ndarray, front: np.ndarray) -> None:
    np.savez_compressed(
        str(path), rgb=render.rgb, alpha=(render.alpha * 255 + 0.5).astype(np.uint8),
        depth=render.depth.astype(np.float16), cam2global=cam2global, front=front,
        meta=np.array([render.seq, render.stamp_us, render.oldest_us], dtype=np.int64),
        ms=np.array([render.build_ms, render.render_ms], dtype=np.float64))


def load_render(path: Path):
    with np.load(str(path)) as data:
        seq, stamp_us, oldest_us = (int(v) for v in data["meta"])
        build_ms, render_ms = (float(v) for v in data["ms"])
        render = SplatRender(rgb=data["rgb"], alpha=data["alpha"].astype(np.float32) / 255.0,
                             depth=data["depth"].astype(np.float32), seq=seq, stamp_us=stamp_us,
                             oldest_us=oldest_us, build_ms=build_ms, render_ms=render_ms, dropped=0)
        return render, data["cam2global"], data["front"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_pipeline_args(parser)
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--start", type=float, default=0.0, help="seconds into the scene")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--update-every", type=int, default=1,
                        help="rebuild the 3D scene every N frames and only move the camera in between")
    parser.add_argument("--reuse-renders", action="store_true",
                        help="skip the 3D model and use the renders saved by an earlier run with the same --out")
    parser.add_argument("--tag", default="", help="suffix for the output file names")
    parser.add_argument("--stills", type=int, default=6, help="how many single frames to save as PNG")
    args = parser.parse_args(argv)

    out = Path(args.out)
    renders_dir = out / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    suffix = ("_" + args.tag) if args.tag else ""

    if args.reuse_renders:
        saved = sorted(renders_dir.glob("frame_*.npz"))
        if not saved:
            raise SystemExit("no saved renders in %s: run once without --reuse-renders first" % renders_dir)
        with np.load(str(saved[0])) as data:
            height, width = data["rgb"].shape[:2]
        if (width, height) != (args.width, args.height):
            print("saved renders are %dx%d: using that size instead of %dx%d" % (width, height, args.width, args.height))
            args.width, args.height = width, height
        count, feed, splat = len(saved), None, None

    composer = make_composer(args)
    chase = composer.chase
    size = (chase.width, chase.height)
    splat_ms = {"build": [], "render": []}

    if not args.reuse_renders:
        feed = make_feed(args)
        start_us = feed.start_us + int(args.start * 1e6)
        count = int(min(args.seconds, (feed.end_us - start_us) / 1e6) * args.fps)
        if count <= 0:
            raise SystemExit("--start is past the end of the scene (%.1f s long)" % feed.duration_s)
        print("scene %s (%.1f s): %s" % (feed.name, feed.duration_s, feed.description))
        splat = make_splat(args)

    video_path = out / ("clip%s.mp4" % suffix)
    writer = imageio.get_writer(str(video_path), fps=args.fps, codec="libx264", quality=8)
    still_every = max(count // max(args.stills, 1), 1)
    filled_label = "holes filled + car"
    if composer.inpainter is not None:
        filled_label = "holes invented (%s) + car" % composer.inpainter.name
    coverage = []
    began = time.time()
    try:
        for i in range(count):
            render_path = renders_dir / ("frame_%05d.npz" % i)
            if args.reuse_renders:
                render, cam2global, front = load_render(render_path)
            else:
                t_us = start_us + int(i * 1e6 / args.fps)
                rig = feed.load_rig(t_us)
                if i % args.update_every == 0:
                    splat.update(rig, wait=True)
                cam2global = chase.cam2global(feed.ego_pose_at(t_us))
                render = splat.render(cam2global, chase.K, chase.width, chase.height)
                front = cv2.resize(rig.images[0], size, interpolation=cv2.INTER_AREA)
                save_render(render_path, render, cam2global, front)
            splat_ms["build"].append(render.build_ms)
            splat_ms["render"].append(render.render_ms)

            frame = composer.compose(render, cam2global, front)
            coverage.append(frame.coverage)
            grid = np.vstack([
                np.hstack([label(front, "front camera"), label(frame.raw, "3D model, chase view")]),
                np.hstack([label(frame.filled, filled_label),
                           label(frame.final, "final (%s)" % composer.repainter.name)]),
            ])
            writer.append_data(grid)
            if i % still_every == 0:
                imageio.imwrite(str(out / ("frame_%05d%s.png" % (i, suffix))), grid)
            if i % 10 == 0:
                print("frame %d/%d  seen by cameras %.0f%%" % (i + 1, count, 100 * frame.coverage), flush=True)
    finally:
        writer.close()
        if splat is not None:
            splat.close()

    stages = composer.timer.averages()
    stages["scene_build"] = round(float(np.mean(splat_ms["build"])), 1)
    stages["scene_render"] = round(float(np.mean(splat_ms["render"])), 1)
    summary = {
        "frames": count,
        "fps": args.fps,
        "backend": args.backend,
        "repaint": composer.repainter.name,
        "inpaint": composer.inpainter.name if composer.inpainter is not None else "none",
        "inpaint_model_runs": composer.inpainter.runs if composer.inpainter is not None else 0,
        "reused_renders": args.reuse_renders,
        "mean_share_seen_by_cameras": round(float(np.mean(coverage)), 3),
        "mean_ms_per_stage": stages,
        "wall_seconds": round(time.time() - began, 1),
    }
    (out / ("summary%s.json" % suffix)).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("video: %s" % video_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
