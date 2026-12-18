"""Chase-camera rendering of a KITTI raw drive: world-frame sweeps, tracked boxes with trails, camera inset."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch

from ..boxes import BOX_EDGES
from ..sequence import tracklet_corners
from .orbit import clip_segments_near
from .style import BACKGROUND, ICE, MUTED, TEXT, glow_lines, normalize

TRACK_COLORS = ["#ff9f43", "#3ddc84", "#ff6b9d", "#c792ea", "#ffd166", "#ff5f56", "#ff8fab", "#f15bb5",
                "#bdb2ff", "#fca311", "#ffb4a2", "#e0aaff"]
EGO_BOX = np.array([-0.8, 0.0, -1.73, 4.0, 1.7, 1.5, 0.0])  # rough outline of the recording car, velodyne frame


def track_color(track_id):
    return TRACK_COLORS[(track_id * 7) % len(TRACK_COLORS)]


class LookAtCamera:
    def __init__(self, width=1920, height=1080, fov_deg=55.0):
        self.width, self.height = width, height
        self.focal = 0.5 * width / np.tan(np.radians(fov_deg) / 2)
        self.rotation, self.eye = np.eye(3), np.zeros(3)

    def look(self, eye, target, up=(0.0, 0.0, 1.0)):
        forward = target - eye
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        self.rotation = np.stack([right, np.cross(forward, right), forward])
        self.eye = np.asarray(eye, dtype=np.float64)

    def to_camera(self, points):
        return (points - self.eye) @ self.rotation.T

    def to_pixels(self, cam):
        depth = np.where(cam[:, 2] > 1e-3, cam[:, 2], 1e-3)
        return np.stack([self.focal * cam[:, 0] / depth + self.width / 2,
                         self.focal * cam[:, 1] / depth + self.height / 2], 1)

    def segments(self, a, b, near=0.5):
        a, b, keep = clip_segments_near(self.to_camera(a), self.to_camera(b), near)
        return np.stack([self.to_pixels(a[keep]), self.to_pixels(b[keep])], 1), keep


def smooth(values, sigma):
    """Gaussian smoothing along axis 0 with edge padding."""
    radius = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate([np.repeat(values[:1], radius, 0), values, np.repeat(values[-1:], radius, 0)])
    return np.stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(values.shape[1])], 1)


class DriveRenderer:
    def __init__(self, drive, width=1920, height=1080, inset=True, trail_frames=20, antialiased=True,
                 title="KITTI raw"):
        self.drive = drive
        self.camera = LookAtCamera(width, height)
        self.inset = inset
        self.trail_frames = trail_frames
        self.antialiased = antialiased
        self.title = title
        poses = drive.velo_poses
        heading = np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0]))
        self.ego_position = poses[:, :3, 3]
        self.camera_track = smooth(np.column_stack([self.ego_position, heading]), sigma=6.0)
        self.world_boxes = self._world_boxes()

    def _world_boxes(self):
        """{track_id: {frame_index: world box (x, y, z, l, w, h, yaw)}} plus labels."""
        boxes = {}
        for i in range(len(self.drive)):
            pose = self.drive.velo_poses[i]
            yaw = np.arctan2(pose[1, 0], pose[0, 0])
            ids, labels, local = self.drive.boxes(i)
            for track_id, box in zip(ids, local):
                world = box.copy()
                world[:3] = pose[:3, :3] @ box[:3] + pose[:3, 3]
                world[6] = box[6] + yaw
                boxes.setdefault(int(track_id), {})[i] = world
        return boxes

    def _box_at(self, frames, t):
        lo, hi = int(np.floor(t)), int(np.ceil(t))
        if lo in frames and hi in frames:
            a, b = frames[lo], frames[hi]
            w = t - lo
            box = a + w * (b - a)
            box[6] = a[6] + w * ((b[6] - a[6] + np.pi) % (2 * np.pi) - np.pi)
            return box
        nearest = int(round(t))
        return frames.get(nearest)

    def _interp_track(self, t):
        lo = int(np.clip(np.floor(t), 0, len(self.camera_track) - 1))
        hi = min(lo + 1, len(self.camera_track) - 1)
        w = np.clip(t - lo, 0, 1)
        return self.camera_track[lo] + w * (self.camera_track[hi] - self.camera_track[lo])

    def render(self, t, sway_phase=0.0):
        """t: fractional LiDAR frame index (sweeps switch at 10 Hz, camera and boxes move continuously)."""
        cam = self.camera
        x, y, z, heading = self._interp_track(t)
        forward = np.array([np.cos(heading), np.sin(heading), 0.0])
        left = np.array([-forward[1], forward[0], 0.0])
        ego = np.array([x, y, z])
        eye = ego - 24.0 * forward + (13.0 + 2.0 * np.cos(sway_phase)) * np.array([0, 0, 1.0]) \
            + 7.0 * np.sin(sway_phase) * left
        cam.look(eye, ego + 22.0 * forward + np.array([0, 0, -1.5]))
        scale = cam.width / 1920
        ui = max(scale, 0.7)

        fig = plt.figure(figsize=(cam.width / 100, cam.height / 100), dpi=100, facecolor=BACKGROUND)
        ax = fig.add_axes([0, 0, 1, 1], facecolor=BACKGROUND)
        ax.set_xlim(0, cam.width)
        ax.set_ylim(cam.height, 0)
        ax.axis("off")

        index = int(np.clip(round(t), 0, len(self.drive) - 1))
        pose = self.drive.velo_poses[index]
        sweep = self.drive.velodyne(index)
        sweep = sweep[np.hypot(sweep[:, 0], sweep[:, 1]) < 85]
        world = sweep[:, :3] @ pose[:3, :3].T + pose[:3, 3]
        height = world[:, 2] - (pose[2, 3] - 1.73)
        camera_points = cam.to_camera(world)
        uv = cam.to_pixels(camera_points)
        depth = camera_points[:, 2]
        visible = (depth > 0.5) & (uv[:, 0] > -20) & (uv[:, 0] < cam.width + 20) & (uv[:, 1] > -20) & (uv[:, 1] < cam.height + 20)
        order = np.flatnonzero(visible)[np.argsort(-depth[visible])]
        colors = ICE(normalize(height[order], -0.3, 3.5))
        colors[:, 3] = np.clip(1.25 - depth[order] / 110.0, 0.3, 1.0)
        sizes = np.clip(300.0 / depth[order], 0.3, 4.0) * scale ** 2 * 1.4
        ax.scatter(uv[order, 0], uv[order, 1], s=sizes, c=colors, linewidths=0, zorder=2, antialiased=self.antialiased)

        ego_box = EGO_BOX.copy()
        ego_corners = tracklet_corners(ego_box)[0] @ pose[:3, :3].T + pose[:3, 3]
        segs, _ = cam.segments(ego_corners[BOX_EDGES[:, 0]], ego_corners[BOX_EDGES[:, 1]])
        glow_lines(ax, segs, "#e6edf3", width=1.6 * ui, glow=6 * ui, alpha=0.75, zorder=9)

        visible_tracks = []
        for track_id, frames in self.world_boxes.items():
            box = self._box_at(frames, t)
            if box is None:
                continue
            color = track_color(track_id)
            visible_tracks.append(track_id)
            history = [frames[k][:3] for k in range(int(np.floor(t)) - self.trail_frames, int(np.floor(t)) + 1) if k in frames]
            if len(history) >= 2:
                points = np.vstack(history + [box[:3]])
                points[:, 2] += 0.05
                trail, keep = cam.segments(points[:-1], points[1:])
                alphas = np.linspace(0.0, 0.85, len(points) - 1)[keep]
                if len(trail):
                    rgba = np.tile(matplotlib.colors.to_rgba(color), (len(trail), 1))
                    rgba[:, 3] = alphas
                    ax.add_collection(LineCollection(trail, colors=rgba, linewidths=3.0 * ui, capstyle="round", zorder=8))
            corners = tracklet_corners(box)[0]
            segs, _ = cam.segments(corners[BOX_EDGES[:, 0]], corners[BOX_EDGES[:, 1]])
            glow_lines(ax, segs, color, width=1.9 * ui, glow=7 * ui)
            front = np.array([corners[4:8].mean(0), corners[[4, 7]].mean(0)])
            segs, _ = cam.segments(front[:1], front[1:])
            glow_lines(ax, segs, color, width=1.9 * ui, glow=7 * ui)

        pad = 36 * ui
        backdrop = dict(boxstyle="round,pad=0.55", facecolor=BACKGROUND, edgecolor="none", alpha=0.72)
        speed = np.linalg.norm(self.ego_position[min(index + 1, len(self.drive) - 1)] - self.ego_position[max(index - 1, 0)]) \
            / (0.1 * (min(index + 1, len(self.drive) - 1) - max(index - 1, 0)))
        caption = f"{self.title}\nframe {index:3d} / {len(self.drive)}  \u00b7  {speed * 3.6:3.0f} km/h  \u00b7  {len(visible_tracks)} tracked objects"
        ax.text(pad, pad, caption, color=TEXT, fontsize=15 * ui, va="top", ha="left", bbox=backdrop, zorder=20, linespacing=1.5)
        ax.text(pad, cam.height - pad, "ground-truth tracks  \u00b7  color = track id  \u00b7  trail = last 2 s",
                color=MUTED, fontsize=12 * ui, va="bottom", ha="left", bbox=backdrop, zorder=20)

        if self.inset:
            self._draw_inset(fig, index, t, ui)

        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return frame

    def _draw_inset(self, fig, index, t, ui):
        image = self.drive.image(index)
        if image is None:
            return
        height, width = image.shape[:2]
        inset_width = 0.34
        inset_height = inset_width * height / width * fig.get_figwidth() / fig.get_figheight()
        margin = 0.018
        left, bottom = 1 - inset_width - margin, 1 - inset_height - margin * fig.get_figwidth() / fig.get_figheight()
        frame_ax = fig.add_axes([left, bottom, inset_width, inset_height])
        frame_ax.imshow((image * 0.85).astype(np.uint8), interpolation="lanczos")
        frame_ax.set_xlim(0, width)
        frame_ax.set_ylim(height, 0)
        frame_ax.axis("off")
        ids, _, boxes = self.drive.boxes(index)
        for track_id, box in zip(ids, boxes):
            corners = tracklet_corners(box)[0]
            if (corners[:, 0] < 1.0).any():
                continue
            uv, _ = self.drive.project(corners)
            segments = np.stack([uv[BOX_EDGES[:, 0]], uv[BOX_EDGES[:, 1]]], 1)
            glow_lines(frame_ax, segments, track_color(int(track_id)), width=1.5 * ui, glow=4 * ui)
        fig.patches.append(FancyBboxPatch((left, bottom), inset_width, inset_height, boxstyle="round,pad=0.003",
                                          transform=fig.transFigure, fill=False, edgecolor="#30363d", linewidth=1.5 * ui,
                                          zorder=30))
