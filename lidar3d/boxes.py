"""3D boxes in the KITTI rectified camera frame: (x, y, z, h, w, l, ry).

x right, y down, z forward. (x, y, z) is the bottom-face center, ry the yaw around y.
"""

import numpy as np

BOX_EDGES = np.array(
    [[0, 1], [1, 2], [2, 3], [3, 0],
     [4, 5], [5, 6], [6, 7], [7, 4],
     [0, 4], [1, 5], [2, 6], [3, 7]]
)


def yaw_matrix(ry):
    c, s = np.cos(ry), np.sin(ry)
    zeros, ones = np.zeros_like(c), np.ones_like(c)
    return np.stack(
        [np.stack([c, zeros, s], -1),
         np.stack([zeros, ones, zeros], -1),
         np.stack([-s, zeros, c], -1)],
        -2,
    )


def box_corners(boxes):
    """(N, 7) -> (N, 8, 3). Corners 0-3 form the top face, 4-7 the bottom face."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    h, w, l = boxes[:, 3:4], boxes[:, 4:5], boxes[:, 5:6]
    x = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * 0.5 * l
    y = np.array([-1, -1, -1, -1, 0, 0, 0, 0]) * h
    z = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * 0.5 * w
    local = np.stack([x, y, z], -1)
    return local @ yaw_matrix(boxes[:, 6]).transpose(0, 2, 1) + boxes[:, None, :3]


def bev_corners(boxes):
    """(N, 7) -> (N, 4, 2) footprint in the (x, z) ground plane."""
    return box_corners(boxes)[:, :4][..., [0, 2]]


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _inside_convex(points, polygon):
    """points (P, K, 2), polygon (P, 4, 2) -> (P, K) bool."""
    edges = np.roll(polygon, -1, axis=1) - polygon
    rel = points[:, :, None, :] - polygon[:, None, :, :]
    side = _cross2(edges[:, None, :, :], rel)
    return np.all(side >= -1e-9, axis=-1) | np.all(side <= 1e-9, axis=-1)


def _edge_intersections(poly_a, poly_b):
    """All 16 edge-edge intersections of two quads -> points (P, 16, 2), valid (P, 16)."""
    a0 = poly_a[:, :, None, :]
    a1 = np.roll(poly_a, -1, axis=1)[:, :, None, :]
    b0 = poly_b[:, None, :, :]
    b1 = np.roll(poly_b, -1, axis=1)[:, None, :, :]
    da, db = a1 - a0, b1 - b0
    denom = _cross2(da, db)
    parallel = np.abs(denom) < 1e-12
    denom = np.where(parallel, 1.0, denom)
    t = _cross2(b0 - a0, db) / denom
    u = _cross2(b0 - a0, da) / denom
    valid = ~parallel & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    points = a0 + t[..., None] * da
    return points.reshape(len(poly_a), 16, 2), valid.reshape(len(poly_a), 16)


def convex_intersection_area(poly_a, poly_b):
    """Pairwise intersection area of convex quads (P, 4, 2) x (P, 4, 2) -> (P,)."""
    cross_points, cross_valid = _edge_intersections(poly_a, poly_b)
    points = np.concatenate([poly_a, poly_b, cross_points], axis=1)
    valid = np.concatenate(
        [_inside_convex(poly_a, poly_b), _inside_convex(poly_b, poly_a), cross_valid], axis=1
    )
    count = valid.sum(1)
    center = (points * valid[..., None]).sum(1) / np.maximum(count, 1)[:, None]
    angle = np.arctan2(points[..., 1] - center[:, None, 1], points[..., 0] - center[:, None, 0])
    angle = np.where(valid, angle, np.inf)
    order = np.argsort(angle, axis=1)
    points = np.take_along_axis(points, order[..., None], axis=1)
    valid = np.take_along_axis(valid, order, axis=1)
    # pad invalid slots with the first valid vertex so they add zero area
    points = np.where(valid[..., None], points, points[:, :1])
    area = 0.5 * np.abs(_cross2(points, np.roll(points, -1, axis=1)).sum(1))
    return np.where(count >= 3, area, 0.0)


def _pairwise_bev_overlap(boxes_a, boxes_b):
    n, m = len(boxes_a), len(boxes_b)
    if n == 0 or m == 0:
        return np.zeros((n, m))
    ca, cb = bev_corners(boxes_a), bev_corners(boxes_b)
    ia, ib = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    ia, ib = ia.reshape(-1), ib.reshape(-1)
    # cheap circle test before the exact polygon clip
    radius_a = 0.5 * np.hypot(boxes_a[:, 4], boxes_a[:, 5])
    radius_b = 0.5 * np.hypot(boxes_b[:, 4], boxes_b[:, 5])
    dist = np.hypot(boxes_a[ia, 0] - boxes_b[ib, 0], boxes_a[ia, 2] - boxes_b[ib, 2])
    near = dist < radius_a[ia] + radius_b[ib]
    overlap = np.zeros(n * m)
    if near.any():
        overlap[near] = convex_intersection_area(ca[ia[near]], cb[ib[near]])
    return overlap.reshape(n, m)


def iou_bev(boxes_a, boxes_b):
    boxes_a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 7)
    boxes_b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 7)
    overlap = _pairwise_bev_overlap(boxes_a, boxes_b)
    area_a = boxes_a[:, 4] * boxes_a[:, 5]
    area_b = boxes_b[:, 4] * boxes_b[:, 5]
    union = area_a[:, None] + area_b[None, :] - overlap
    return overlap / np.maximum(union, 1e-9)


def iou_3d(boxes_a, boxes_b):
    boxes_a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 7)
    boxes_b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 7)
    overlap = _pairwise_bev_overlap(boxes_a, boxes_b)
    top_a, bottom_a = boxes_a[:, 1] - boxes_a[:, 3], boxes_a[:, 1]
    top_b, bottom_b = boxes_b[:, 1] - boxes_b[:, 3], boxes_b[:, 1]
    height = np.minimum(bottom_a[:, None], bottom_b[None]) - np.maximum(top_a[:, None], top_b[None])
    intersection = overlap * np.clip(height, 0, None)
    volume_a = boxes_a[:, 3] * boxes_a[:, 4] * boxes_a[:, 5]
    volume_b = boxes_b[:, 3] * boxes_b[:, 4] * boxes_b[:, 5]
    union = volume_a[:, None] + volume_b[None, :] - intersection
    return intersection / np.maximum(union, 1e-9)


def enlarge(boxes, margin):
    """Grow every face outward by `margin` meters (bottom center moves down by margin)."""
    boxes = np.array(boxes, dtype=np.float64).reshape(-1, 7)
    boxes[:, 1] += margin
    boxes[:, 3:6] += 2 * margin
    return boxes


def to_box_frame(points, box):
    """Express points (N, 3) in a box-aligned frame: origin at bottom center, x along length."""
    return (points - box[:3]) @ yaw_matrix(box[6])


def points_in_box(points, box):
    local = to_box_frame(points, box)
    h, w, l = box[3:6]
    return (
        (np.abs(local[:, 0]) <= l / 2)
        & (np.abs(local[:, 2]) <= w / 2)
        & (local[:, 1] <= 0)
        & (local[:, 1] >= -h)
    )
