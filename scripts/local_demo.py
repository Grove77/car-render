"""See the whole pipeline run on this computer, with no GPU, no dataset and no model weights.

    python scripts/local_demo.py            # live view at http://localhost:8000
    python scripts/local_demo.py --clip     # write runs/local_demo/clip.mp4 instead

It uses a synthetic six-camera recording of a painted flat road and a simple CPU
stand-in for the 3D model (the road is reconstructed, nothing else would be). The
picture is only a placeholder: what this shows is the plumbing - camera feed, worker
process, chase camera, hole filling, the car, frame steadying, streaming.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "scripts")]

import car_render  # noqa: E402,F401  before NumPy (see car_render/__init__.py)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", action="store_true", help="write a video instead of serving a live view")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seconds", type=float, default=12.0, help="length of the synthetic recording")
    args = parser.parse_args()

    import fake_nuscenes

    data = ROOT / "runs" / "local_demo" / "nuscenes"
    if not (data / "v1.0-mini" / "scene.json").exists():
        print("writing a %.0f s synthetic recording to %s ..." % (args.seconds, data))
        fake_nuscenes.write_dataset(data, seconds=args.seconds)
    common = ["--dataroot", str(data), "--backend", "ipm", "--repaint", "fake"]
    if args.clip:
        import offline_clip
        return offline_clip.main(common + ["--out", str(ROOT / "runs" / "local_demo"), "--seconds", str(args.seconds)])
    from car_render.serve import server
    print("open http://localhost:%d  (Ctrl+C to stop)" % args.port)
    return server.main(common + ["--port", str(args.port)])


if __name__ == "__main__":
    sys.exit(main())
