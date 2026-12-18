"""Chase-camera video of a KITTI raw drive with ground-truth tracks (fetch it first with lidar3d.fetch).

    python -m lidar3d.render_drive --drive-dir data/raw/2011_09_26/2011_09_26_drive_0015_sync
"""

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .render import encode_gif, encode_video
from .sequence import RawDrive
from .viz.drive import DriveRenderer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive-dir", default="data/raw/2011_09_26/2011_09_26_drive_0015_sync")
    parser.add_argument("--out", default="media")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed relative to the 10 Hz recording")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--no-inset", action="store_true")
    parser.add_argument("--gif-start", type=float, default=14.0, help="seconds into the drive")
    parser.add_argument("--gif-seconds", type=float, default=8.0)
    parser.add_argument("--gif-fps", type=int, default=10)
    parser.add_argument("--gif-width", type=int, default=960)
    args = parser.parse_args(argv)

    drive_dir = Path(args.drive_dir)
    if not (drive_dir / "velodyne_points").is_dir():
        raise SystemExit(f"no drive at {drive_dir}; run `pixi run fetch-sequence` first")
    drive = RawDrive(drive_dir)
    name = drive_dir.name.removesuffix("_sync")
    title = f"KITTI raw  \u00b7  {name}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    duration = (len(drive) - 1) / 10.0 / args.speed

    def frames(renderer, start, seconds, fps):
        count = int(round(seconds * fps))
        for k in tqdm(range(count), desc="drive", leave=False, disable=None):
            seconds_in = start + k / fps
            t = seconds_in * 10.0 * args.speed
            yield renderer.render(t, sway_phase=2 * np.pi * seconds_in / duration)

    video = out / f"{name}.mp4"
    renderer = DriveRenderer(drive, args.width, args.height, inset=not args.no_inset, title=title)
    encode_video(frames(renderer, 0.0, duration, args.fps), video, (args.width, args.height), args.fps)
    print(f"wrote {video} ({duration:.1f} s)")

    gif = out / f"{name}.gif"
    gif_size = (args.gif_width, int(round(args.gif_width * args.height / args.width / 2)) * 2)
    renderer = DriveRenderer(drive, *gif_size, inset=not args.no_inset, title=title, antialiased=False)
    gif_seconds = min(args.gif_seconds, duration - args.gif_start)
    encode_gif(frames(renderer, args.gif_start, gif_seconds, args.gif_fps), gif, gif_size, args.gif_fps)
    print(f"wrote {gif} ({gif.stat().st_size / 1e6:.1f} MB, {gif_seconds:.1f} s)")


if __name__ == "__main__":
    main()
