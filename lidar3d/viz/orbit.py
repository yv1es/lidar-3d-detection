"""Orbiting perspective view of a LiDAR sweep with 3D boxes, rasterized with matplotlib."""

from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..boxes import BOX_EDGES
from ..boxes import box_corners
from .style import BACKGROUND, GT_COLOR, ICE, MUTED, PRED_COLOR, TEXT, glow_lines, normalize

EGO_BOX = np.array([[-0.8, 0.0, 0.0, 1.5, 1.7, 4.0, 0.0]])  # rough KITTI car outline below the sensor


@dataclass
class OrbitCamera:
    target: np.ndarray
    distance: float = 38.0
    elevation: float = np.radians(28)
    fov: float = np.radians(50)
    width: int = 1920
    height: int = 1080

    def view(self, azimuth):
        """World (velodyne: x fwd, y left, z up) -> camera (x right, y down, z forward)."""
        direction = np.array([
            np.cos(self.elevation) * np.cos(azimuth),
            np.cos(self.elevation) * np.sin(azimuth),
            np.sin(self.elevation),
        ])
        eye = self.target + self.distance * direction
        forward = self.target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rotation = np.stack([right, down, forward])
        return rotation, eye

    def project(self, points, azimuth):
        rotation, eye = self.view(azimuth)
        cam = (points - eye) @ rotation.T
        focal = 0.5 * self.width / np.tan(0.5 * self.fov)
        depth = cam[:, 2]
        safe = np.where(depth > 1e-3, depth, 1e-3)
        uv = np.stack([focal * cam[:, 0] / safe + 0.5 * self.width,
                       focal * cam[:, 1] / safe + 0.5 * self.height], 1)
        return uv, depth


def clip_segments_near(a, b, near=0.5):
    """Clip camera-space segments (S, 3) against the plane z = near. Returns clipped a, b, keep."""
    keep = (a[:, 2] > near) | (b[:, 2] > near)
    t = np.clip((near - a[:, 2]) / np.where(np.abs(b[:, 2] - a[:, 2]) < 1e-9, 1e-9, b[:, 2] - a[:, 2]), 0, 1)
    a_new = np.where((a[:, 2] < near)[:, None], a + t[:, None] * (b - a), a)
    b_new = np.where((b[:, 2] < near)[:, None], a + t[:, None] * (b - a), b)
    return a_new, b_new, keep


def box_segments(camera, corners_world, azimuth):
    """Corners (N, 8, 3) in world -> screen segments (S, 2, 2)."""
    if len(corners_world) == 0:
        return np.zeros((0, 2, 2))
    rotation, eye = camera.view(azimuth)
    cam = (corners_world.reshape(-1, 3) - eye) @ rotation.T
    cam = cam.reshape(-1, 8, 3)
    a = cam[:, BOX_EDGES[:, 0]].reshape(-1, 3)
    b = cam[:, BOX_EDGES[:, 1]].reshape(-1, 3)
    a, b, keep = clip_segments_near(a, b)
    focal = 0.5 * camera.width / np.tan(0.5 * camera.fov)
    to_px = lambda p: np.stack([focal * p[:, 0] / p[:, 2] + camera.width / 2,
                                focal * p[:, 1] / p[:, 2] + camera.height / 2], 1)
    return np.stack([to_px(a[keep]), to_px(b[keep])], 1)


def heading_segments(camera, corners_world, azimuth):
    """Heading tick on the floor of each box: bottom center to the middle of the front bottom edge."""
    if len(corners_world) == 0:
        return np.zeros((0, 2, 2))
    bottom = corners_world[:, 4:8].mean(1)
    front = corners_world[:, [4, 7]].mean(1)
    uv0, d0 = camera.project(bottom, azimuth)
    uv1, d1 = camera.project(front, azimuth)
    keep = (d0 > 0.5) & (d1 > 0.5)
    return np.stack([uv0[keep], uv1[keep]], 1)


def ground_rings(center, z, radii=(10, 20, 30, 40, 50), samples=240):
    angles = np.linspace(0, 2 * np.pi, samples)
    return [np.stack([center[0] + r * np.cos(angles), center[1] + r * np.sin(angles), np.full(samples, z)], 1)
            for r in radii]


class OrbitRenderer:
    def __init__(self, points, gt_corners, pred_corners=None, color_by="height", camera=None,
                 caption=None, dpi=100, antialiased=True):
        self.points = points
        self.gt_corners = gt_corners
        self.pred_corners = np.zeros((0, 8, 3)) if pred_corners is None else pred_corners
        self.camera = camera
        self.caption = caption
        self.dpi = dpi
        self.antialiased = antialiased
        if color_by == "intensity":
            self.values = normalize(np.sqrt(points[:, 3]), 0.0, 0.85)
        else:
            self.values = normalize(points[:, 2], -2.2, 1.8)
        self.ground_z = float(np.percentile(points[:, 2], 8))
        ego = box_corners(EGO_BOX)[0]  # rect-style box, convert axes to velodyne below
        self.ego_corners = np.stack([ego[:, 0], ego[:, 2], -ego[:, 1] + self.ground_z], 1)[None]

    def render(self, azimuth, path=None):
        cam = self.camera
        fig = plt.figure(figsize=(cam.width / self.dpi, cam.height / self.dpi), dpi=self.dpi, facecolor=BACKGROUND)
        ax = fig.add_axes([0, 0, 1, 1], facecolor=BACKGROUND)
        ax.set_xlim(0, cam.width)
        ax.set_ylim(cam.height, 0)
        ax.axis("off")

        for ring in ground_rings(np.zeros(2), self.ground_z):
            uv, depth = cam.project(ring, azimuth)
            visible = depth > 0.5
            uv = np.where(visible[:, None], uv, np.nan)
            ax.plot(uv[:, 0], uv[:, 1], color=MUTED, lw=0.6, alpha=0.25, zorder=1)

        uv, depth = cam.project(self.points[:, :3], azimuth)
        margin = 40
        visible = (depth > 0.5) & (uv[:, 0] > -margin) & (uv[:, 0] < cam.width + margin) \
            & (uv[:, 1] > -margin) & (uv[:, 1] < cam.height + margin)
        order = np.flatnonzero(visible)[np.argsort(-depth[visible])]
        scale = cam.width / 1920
        ui = max(scale, 0.7)
        sizes = np.clip(260.0 / depth[order], 0.25, 5.0) * scale ** 2 * 1.4
        fog = np.clip(1.15 - depth[order] / 110.0, 0.35, 1.0)
        colors = ICE(self.values[order])
        colors[:, 3] = fog
        ax.scatter(uv[order, 0], uv[order, 1], s=sizes, c=colors, linewidths=0, zorder=2,
                   antialiased=self.antialiased)

        glow_lines(ax, box_segments(cam, self.ego_corners, azimuth), "#8b949e", width=1.2 * ui,
                   glow=4 * ui, alpha=0.6, zorder=9)
        glow_lines(ax, box_segments(cam, self.gt_corners, azimuth), GT_COLOR, width=1.8 * ui, glow=7 * ui)
        glow_lines(ax, heading_segments(cam, self.gt_corners, azimuth), GT_COLOR, width=1.8 * ui, glow=7 * ui)
        glow_lines(ax, box_segments(cam, self.pred_corners, azimuth), PRED_COLOR, width=1.8 * ui, glow=7 * ui, zorder=11)

        pad = 36 * ui
        backdrop = dict(boxstyle="round,pad=0.55", facecolor=BACKGROUND, edgecolor="none", alpha=0.72)
        if self.caption:
            ax.text(pad, pad, self.caption, color=TEXT, fontsize=15 * ui, va="top", ha="left",
                    alpha=0.95, bbox=backdrop, zorder=20, linespacing=1.5)
        legend = [("ground truth", GT_COLOR)] + ([("prediction", PRED_COLOR)] if len(self.pred_corners) else [])
        for i, (label, color) in enumerate(legend):
            y = cam.height - pad - i * 30 * ui
            ax.text(pad, y, "\u2014\u2014", color=color, fontsize=13 * ui, va="center", weight="bold",
                    bbox=backdrop, zorder=20)
            ax.text(pad + 44 * ui, y, label, color=TEXT, fontsize=13 * ui, va="center", zorder=21)

        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        if path is not None:
            fig.savefig(path, facecolor=BACKGROUND)
        plt.close(fig)
        return frame
