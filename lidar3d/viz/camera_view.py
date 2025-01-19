"""LiDAR-to-camera projection: depth-colored points and 3D boxes over the camera image, plus a BEV."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..boxes import BOX_EDGES, box_corners
from ..kitti import camera_fov_mask
from .style import BACKGROUND, GT_COLOR, ICE, MUTED, PRED_COLOR, TEXT, glow_lines, normalize

DEPTH_MAP = plt.get_cmap("cool")


def project_box_edges(calib, boxes, near=0.3):
    """Image-space segments (S, 2, 2) of the 12 box edges, clipped at the camera near plane."""
    if len(boxes) == 0:
        return np.zeros((0, 2, 2))
    corners = box_corners(boxes)
    a = corners[:, BOX_EDGES[:, 0]].reshape(-1, 3)
    b = corners[:, BOX_EDGES[:, 1]].reshape(-1, 3)
    keep = (a[:, 2] > near) | (b[:, 2] > near)
    t = np.clip((near - a[:, 2]) / np.where(np.abs(b[:, 2] - a[:, 2]) < 1e-9, 1e-9, b[:, 2] - a[:, 2]), 0, 1)
    a_clip = np.where((a[:, 2] < near)[:, None], a + t[:, None] * (b - a), a)
    b_clip = np.where((b[:, 2] < near)[:, None], a + t[:, None] * (b - a), b)
    uv_a, _ = calib.rect_to_image(a_clip[keep])
    uv_b, _ = calib.rect_to_image(b_clip[keep])
    return np.stack([uv_a, uv_b], 1)


def draw_camera_panel(ax, image, points_rect, calib, gt_boxes, pred_boxes=None, max_depth=60.0):
    height, width = image.shape[:2]
    ax.imshow((image * 0.62).astype(np.uint8), interpolation="lanczos")
    in_view = camera_fov_mask(points_rect, calib, image.shape)
    uv, depth = calib.rect_to_image(points_rect[in_view])
    order = np.argsort(-depth)
    colors = DEPTH_MAP(normalize(depth[order], 3.0, max_depth))
    ax.scatter(uv[order, 0], uv[order, 1], s=np.clip(14.0 / depth[order], 0.6, 2.2) * 1.5, c=colors,
               linewidths=0, alpha=0.85, zorder=2)
    glow_lines(ax, project_box_edges(calib, gt_boxes), GT_COLOR, width=2.0, glow=7)
    if pred_boxes is not None and len(pred_boxes):
        glow_lines(ax, project_box_edges(calib, pred_boxes), PRED_COLOR, width=2.0, glow=7, zorder=11)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")


def draw_bev_panel(ax, points_velo, calib, gt_boxes, pred_boxes=None, x_range=(0, 64), y_range=(-12, 12)):
    """Bird's-eye view with forward pointing right, cropped to the region in front of the car."""
    pts = points_velo
    keep = (pts[:, 0] > x_range[0]) & (pts[:, 0] < x_range[1]) & (pts[:, 1] > y_range[0]) & (pts[:, 1] < y_range[1])
    pts = pts[keep]
    order = np.argsort(pts[:, 2])
    ax.scatter(pts[order, 0], pts[order, 1], s=1.1, c=ICE(0.15 + 0.85 * normalize(pts[order, 2], -2.2, 1.8)), linewidths=0)

    def footprints(boxes):
        if len(boxes) == 0:
            return np.zeros((0, 2, 2))
        corners = box_corners(boxes)[:, 4:8]
        velo = calib.rect_to_velo(corners.reshape(-1, 3)).reshape(-1, 4, 3)[..., :2]
        edges = np.stack([velo, np.roll(velo, -1, axis=1)], 2).reshape(-1, 2, 2)
        front = np.stack([velo.mean(1), velo[:, [0, 3]].mean(1)], 1)
        return np.concatenate([edges, front])

    glow_lines(ax, footprints(gt_boxes), GT_COLOR, width=1.6, glow=6)
    if pred_boxes is not None and len(pred_boxes):
        glow_lines(ax, footprints(pred_boxes), PRED_COLOR, width=1.6, glow=6, zorder=11)
    for r in range(10, x_range[1] + 1, 10):
        ax.axvline(r, color=MUTED, lw=0.5, alpha=0.25, zorder=0)
        ax.text(r, y_range[0] + 0.4, f"{r} m", color=MUTED, fontsize=9, ha="center", va="bottom")
    ax.set_xlim(*x_range)
    ax.set_ylim(*y_range)
    ax.set_aspect("equal")
    ax.axis("off")


def render_camera_figure(path, image, points_velo, calib, gt_boxes, pred_boxes=None, title=None):
    height, width = image.shape[:2]
    fig_width = 16.0
    image_height = fig_width * height / width
    bev_height = fig_width * 24 / 64
    header = 0.55
    fig = plt.figure(figsize=(fig_width, image_height + bev_height + header + 0.25), facecolor=BACKGROUND)
    total = image_height + bev_height + header + 0.25
    ax_cam = fig.add_axes([0, (bev_height + 0.25) / total, 1, image_height / total])
    ax_bev = fig.add_axes([0, 0, 1, bev_height / total], facecolor=BACKGROUND)
    points_rect = calib.velo_to_rect(points_velo)
    draw_camera_panel(ax_cam, image, points_rect, calib, gt_boxes, pred_boxes)
    draw_bev_panel(ax_bev, points_velo, calib, gt_boxes, pred_boxes)

    y = 1 - 0.5 * header / total
    if title:
        fig.text(0.012, y, title, color=TEXT, fontsize=13, va="center")
    entries = [("ground truth", GT_COLOR)] + ([("prediction", PRED_COLOR)] if pred_boxes is not None and len(pred_boxes) else [])
    x = 0.988
    for label, color in reversed(entries):
        fig.text(x, y, label, color=TEXT, fontsize=11, va="center", ha="right")
        x -= 0.0062 * len(label) + 0.004
        fig.text(x, y, "\u2014\u2014", color=color, fontsize=11, va="center", ha="right", weight="bold")
        x -= 0.03
    depth_bar = fig.add_axes([x - 0.13, y - 0.12 * header / total, 0.12, 0.3 * header / total])
    depth_bar.imshow(DEPTH_MAP(np.linspace(0, 1, 256))[None], aspect="auto", extent=(3, 60, 0, 1))
    depth_bar.set_yticks([])
    depth_bar.set_xticks([3, 20, 40, 60], ["3", "20", "40", "60 m"], color=MUTED, fontsize=8)
    depth_bar.tick_params(length=0, pad=2)
    for spine in depth_bar.spines.values():
        spine.set_visible(False)
    fig.text(x - 0.135, y, "point depth", color=MUTED, fontsize=9, va="center", ha="right")
    fig.savefig(path, dpi=120, facecolor=BACKGROUND)
    plt.close(fig)
