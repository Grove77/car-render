"""Turn a scene's six camera image sequences into one video, laid out as on the car.

    python scripts/camera_grid.py --scene 0 --out runs/cameras.mp4

    front-left | front | front-right
    back-left  | back  | back-right

nuScenes stores each camera as separate JPEGs (about 12 per second), not as video.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import car_render  # noqa: E402,F401  before NumPy (see car_render/__init__.py)
import imageio  # noqa: E402
import numpy as np  # noqa: E402

from car_render import paths  # noqa: E402
from car_render.feeds import CAMERAS, NuScenesFeed  # noqa: E402

LAYOUT = (("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"),
          ("CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataroot", default=str(paths.NUSCENES_ROOT), help="nuScenes folder")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--scene", default="0", help="scene index or name, e.g. 0 or scene-0061")
    parser.add_argument("--out", required=True, help="output .mp4")
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--width", type=int, default=640, help="width of each camera tile")
    args = parser.parse_args(argv)

    scene = int(args.scene) if args.scene.isdigit() else args.scene
    feed = NuScenesFeed(args.dataroot, scene=scene, version=args.version)
    # nuScenes cameras are 16:9. Video encoders want both sides divisible by 16.
    size = (args.width // 16 * 16, int(round(args.width * 9 / 16 / 8)) * 8)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print("%s: %.1f s, %d x %d per camera -> %s" % (feed.name, feed.duration_s, size[0], size[1], out))

    writer = imageio.get_writer(str(out), fps=args.fps, codec="libx264", quality=8)
    step_us = int(1e6 / args.fps)
    frames = 0
    for t_us in range(feed.start_us, feed.end_us + 1, step_us):
        rig = feed.load_rig(t_us, size=size)
        by_name = dict(zip(CAMERAS, rig.images))
        writer.append_data(np.vstack([np.hstack([by_name[c] for c in row]) for row in LAYOUT]))
        frames += 1
    writer.close()
    print("wrote %d frames" % frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())
