"""Render the demo media for one frame: orbiting LiDAR view (mp4 + gif) and a camera projection PNG.

    python -m lidar3d.render --root data/sample --frame 000000
    python -m lidar3d.render --detections runs/refine/val_detections   # overlay predictions
"""

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .boxes import box_corners
from .kitti import KittiObjectDataset, read_objects
from .viz.camera_view import render_camera_figure
from .viz.orbit import OrbitCamera, OrbitRenderer


def corners_in_velodyne(calib, boxes):
    if len(boxes) == 0:
        return np.zeros((0, 8, 3))
    return calib.rect_to_velo(box_corners(boxes).reshape(-1, 3)).reshape(-1, 8, 3)


def find_ffmpeg():
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH (run through `pixi run render` or install ffmpeg)")
    return ffmpeg


def encode_video(frames_iter, path, size, fps):
    command = [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for frame in frames_iter:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed while encoding the video")


def encode_gif(frames_iter, path, size, fps, colors=48):
    """Palette-optimized GIF straight from raw frames (no dithering: point clouds compress badly)."""
    command = [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-filter_complex",
               f"split[a][b];[a]palettegen=max_colors={colors}:stats_mode=full[p];[b][p]paletteuse=dither=none",
               str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for frame in frames_iter:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed while encoding the gif")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/sample")
    parser.add_argument("--frame", default="000000")
    parser.add_argument("--detections", default=None, help="directory of KITTI-format predictions")
    parser.add_argument("--out", default="media")
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--color-by", choices=("height", "intensity"), default="height")
    parser.add_argument("--gif-width", type=int, default=960)
    parser.add_argument("--gif-fps", type=int, default=12)
    parser.add_argument("--gif-seconds", type=float, default=8.0)
    parser.add_argument("--still-only", action="store_true", help="skip the animation")
    args = parser.parse_args(argv)

    kitti = KittiObjectDataset(args.root)
    frame = kitti.frame(args.frame)
    gt = frame.objects.of_class("Car", "Van")
    pred_boxes = None
    if args.detections:
        pred_boxes = read_objects(Path(args.detections) / f"{args.frame}.txt").of_class("Car").boxes
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    still = out / f"{args.frame}_camera.png"
    render_camera_figure(still, kitti.image(args.frame), frame.points, frame.calib, gt.boxes, pred_boxes,
                         title=f"frame {args.frame}  \u00b7  LiDAR projected into the camera, bird's-eye view below")
    print(f"wrote {still}")
    if args.still_only:
        return

    points = frame.points
    points = points[(np.abs(points[:, 0]) < 70) & (np.abs(points[:, 1]) < 45)]
    caption = f"frame {args.frame}\n{len(frame.points):,} LiDAR points  \u00b7  {len(gt)} cars"
    gt_corners = corners_in_velodyne(frame.calib, gt.boxes)
    target = np.array([14.0, 0.0, -1.0])
    if len(gt_corners):
        target[:2] = np.clip(gt_corners.reshape(-1, 3)[:, :2].mean(0), [8, -6], [24, 6])
    pred_corners = None if pred_boxes is None else corners_in_velodyne(frame.calib, pred_boxes)

    def make_renderer(width, height, antialiased):
        camera = OrbitCamera(target=target, width=width, height=height)
        renderer = OrbitRenderer(points, gt_corners, pred_corners, color_by=args.color_by, camera=camera,
                                 caption=caption, antialiased=antialiased)
        return camera, renderer

    def full_orbit(camera, renderer, num_frames):
        for i in tqdm(range(num_frames), desc="orbit", leave=False, disable=None):
            phase = i / num_frames
            camera.elevation = np.radians(27 + 7 * np.sin(2 * np.pi * phase))
            camera.distance = 38 + 4 * np.cos(2 * np.pi * phase)
            yield renderer.render(np.pi + 2 * np.pi * phase)

    def swing(camera, renderer, num_frames):
        for i in tqdm(range(num_frames), desc="gif", leave=False, disable=None):
            phase = i / num_frames
            camera.elevation = np.radians(31 + 5 * np.cos(2 * np.pi * phase))
            camera.distance = 45.0
            yield renderer.render(1.18 * np.pi + 0.6 * np.sin(2 * np.pi * phase))

    video = out / f"{args.frame}_orbit.mp4"
    camera, renderer = make_renderer(args.width, args.height, antialiased=True)
    encode_video(full_orbit(camera, renderer, int(round(args.seconds * args.fps))), video,
                 (args.width, args.height), args.fps)
    print(f"wrote {video}")

    gif = out / f"{args.frame}_orbit.gif"
    gif_size = (args.gif_width, int(round(args.gif_width * args.height / args.width / 2)) * 2)
    camera, renderer = make_renderer(*gif_size, antialiased=False)
    encode_gif(swing(camera, renderer, int(round(args.gif_seconds * args.gif_fps))), gif, gif_size, args.gif_fps)
    print(f"wrote {gif} ({gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
