import numpy as np
import pytest

from lidar3d.boxes import box_corners, convex_intersection_area, iou_3d, iou_bev, points_in_box


def car(x=0.0, y=1.6, z=10.0, ry=0.0, h=1.5, w=1.6, l=4.0):
    return np.array([x, y, z, h, w, l, ry])


def test_corners_extent_and_bottom_face():
    corners = box_corners(car(ry=0.3)[None])[0]
    assert corners.shape == (8, 3)
    assert np.allclose(corners[4:, 1], 1.6) and np.allclose(corners[:4, 1], 0.1)
    assert np.allclose(corners.mean(0), [0.0, 0.85, 10.0])
    assert np.isclose(np.linalg.norm(corners[0] - corners[1]), 4.0)
    assert np.isclose(np.linalg.norm(corners[1] - corners[2]), 1.6)


def test_identical_boxes_have_unit_iou():
    boxes = np.stack([car(ry=a) for a in np.linspace(-3, 3, 7)])
    assert np.allclose(np.diag(iou_3d(boxes, boxes)), 1.0)
    assert np.allclose(np.diag(iou_bev(boxes, boxes)), 1.0)


def test_shifted_box_iou_is_analytic():
    a, b = car(), car(x=1.0, ry=np.pi / 2)  # length along x, shifted half width
    assert np.isclose(iou_3d(car()[None], car(x=1.0)[None])[0, 0], 3 / 5)
    # crossing boxes: 4.0 x 1.6 footprints at right angles, offset 1 m along x
    assert np.isclose(iou_bev(a[None], b[None])[0, 0], (1.6 * 1.6) / (2 * 6.4 - 1.6 * 1.6))


def test_vertical_offset_reduces_only_3d_iou():
    a, b = car(), car(y=1.6 + 0.75)
    assert np.isclose(iou_bev(a[None], b[None])[0, 0], 1.0)
    assert np.isclose(iou_3d(a[None], b[None])[0, 0], 0.75 / 2.25)


def test_rotation_by_pi_is_the_same_box():
    assert np.isclose(iou_3d(car(ry=0.4)[None], car(ry=0.4 + np.pi)[None])[0, 0], 1.0)


def test_disjoint_and_empty():
    assert iou_3d(car()[None], car(x=10)[None])[0, 0] == 0.0
    assert iou_3d(np.zeros((0, 7)), car()[None]).shape == (0, 1)


def test_rotated_square_intersection_matches_monte_carlo():
    rng = np.random.default_rng(0)
    a, b = car(ry=0.0), car(x=0.7, z=10.4, ry=0.6)
    samples = np.stack([rng.uniform(-3, 3, 400_000), np.full(400_000, 1.0), rng.uniform(7, 13, 400_000)], 1)
    both = points_in_box(samples, a) & points_in_box(samples, b)
    estimate = both.mean() * 36.0
    exact = iou_bev(a[None], b[None])[0, 0] * (2 * 6.4) / (1 + iou_bev(a[None], b[None])[0, 0])
    assert exact == pytest.approx(estimate, rel=0.02)


def test_convex_area_of_unit_squares():
    square = np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]], dtype=float)
    assert np.isclose(convex_intersection_area(square, square + 0.5)[0], 0.25)
    assert np.isclose(convex_intersection_area(square, square[:, ::-1])[0], 1.0)
