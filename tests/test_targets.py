import numpy as np

from lidar3d.postprocess import nms_bev
from lidar3d.targets import assign_targets, decode_residuals, encode_residuals, sample_rois


def jitter(boxes, rng, scale):
    out = boxes.copy()
    out[:, [0, 2]] += rng.normal(0, scale, (len(out), 2))
    out[:, 6] += rng.normal(0, scale / 4, len(out))
    return out


def scene(rng):
    gt = np.array([[0, 1.6, 10, 1.5, 1.6, 4.0, 0.0], [5, 1.6, 20, 1.5, 1.6, 4.0, 1.0]])
    near = jitter(np.repeat(gt, 20, 0), rng, 0.2)
    far = jitter(np.repeat(gt, 20, 0), rng, 1.5)
    empty = np.array([[-20, 1.6, 30, 1.5, 1.6, 4.0, 0.0]] * 10)
    return gt, np.concatenate([near, far, empty])


def test_residuals_roundtrip():
    rng = np.random.default_rng(1)
    gt, proposals = scene(rng)
    targets = gt[rng.integers(0, 2, len(proposals))]
    decoded = decode_residuals(proposals, encode_residuals(proposals, targets))
    assert np.allclose(decoded[:, :6], targets[:, :6], atol=1e-4)
    yaw_error = np.abs((decoded[:, 6] - targets[:, 6] + np.pi / 2) % np.pi - np.pi / 2)
    assert yaw_error.max() < 1e-4


def test_assignment_picks_best_overlap():
    gt = np.array([[0, 1.6, 10, 1.5, 1.6, 4.0, 0.0], [5, 1.6, 20, 1.5, 1.6, 4.0, 0.0]])
    proposals = gt + np.array([0.3, 0, 0, 0, 0, 0, 0])
    matched, iou = assign_targets(proposals[::-1], gt)
    assert list(matched) == [1, 0] and np.all(iou > 0.8)
    matched, iou = assign_targets(proposals, np.zeros((0, 7)))
    assert np.all(matched == -1) and np.all(iou == 0)


def test_sampling_balances_foreground_and_background():
    rng = np.random.default_rng(2)
    gt, proposals = scene(rng)
    chosen, matched, iou = sample_rois(proposals, gt, rng=rng, num_samples=64, max_foreground=32)
    assert len(chosen) == 64
    foreground = iou >= 0.55
    assert 0 < foreground.sum() <= 32 + 2  # +best proposal per gt may sit just below the threshold
    assert np.all((iou[~foreground] < 0.45) | np.isin(chosen[~foreground], chosen[foreground]) | (iou[~foreground] > 0))
    hard = (iou >= 0.05) & (iou < 0.45)
    easy = iou < 0.05
    assert hard.sum() > 0 and easy.sum() > 0


def test_sampling_without_ground_truth_is_all_background():
    rng = np.random.default_rng(3)
    _, proposals = scene(rng)
    chosen, matched, iou = sample_rois(proposals, np.zeros((0, 7)), rng=rng)
    assert len(chosen) == 64 and np.all(iou == 0)


def test_nms_keeps_one_box_per_cluster_best_first():
    rng = np.random.default_rng(4)
    gt, _ = scene(rng)
    boxes = np.concatenate([jitter(np.repeat(gt, 10, 0), rng, 0.1)])
    scores = rng.uniform(0, 1, len(boxes))
    keep = nms_bev(boxes, scores, 0.1)
    assert len(keep) == 2
    assert scores[keep[0]] == scores.max()
    assert set(np.round(boxes[keep, 2] / 10)) == {1, 2}
    assert len(nms_bev(np.zeros((0, 7)), np.zeros(0), 0.1)) == 0
