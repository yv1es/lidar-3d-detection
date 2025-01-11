"""KITTI-style detection metrics: proposal recall and 40-point interpolated AP per difficulty."""

import numpy as np

from .boxes import iou_3d, iou_bev

DIFFICULTIES = {
    "easy": dict(min_height=40, max_occlusion=0, max_truncation=0.15),
    "moderate": dict(min_height=25, max_occlusion=1, max_truncation=0.30),
    "hard": dict(min_height=25, max_occlusion=2, max_truncation=0.50),
}
SIMILAR_CLASSES = {"Car": ("Van",), "Pedestrian": ("Person_sitting",)}


def recall(pred_boxes, gt_boxes, iou_threshold=0.5):
    """Fraction of gt boxes covered by at least one prediction with 3D IoU >= threshold."""
    if len(gt_boxes) == 0:
        return float("nan")
    if len(pred_boxes) == 0:
        return 0.0
    return float((iou_3d(pred_boxes, gt_boxes).max(0) >= iou_threshold).mean())


def _gt_status(gt, class_name, difficulty):
    """1 = counts, 0 = ignored (similar class or too hard), -1 = unrelated."""
    rules = DIFFICULTIES[difficulty]
    height = gt.rects[:, 3] - gt.rects[:, 1]
    hard_enough = (
        (gt.occluded <= rules["max_occlusion"])
        & (gt.truncated <= rules["max_truncation"])
        & (height > rules["min_height"])
    )
    target = gt.names == class_name
    similar = np.isin(gt.names, SIMILAR_CLASSES.get(class_name, ()))
    return np.where(target & hard_enough, 1, np.where(target | similar, 0, -1))


def _match_frame(gt, det, class_name, difficulty, iou_threshold, metric):
    status = _gt_status(gt, class_name, difficulty)
    det = det.of_class(class_name)
    det_height = det.rects[:, 3] - det.rects[:, 1]
    det_ignored = det_height <= DIFFICULTIES[difficulty]["min_height"]
    candidates = np.flatnonzero(status >= 0)
    order = np.argsort(-det.scores, kind="stable")

    overlap = np.zeros((len(det), len(candidates)))
    if len(det) and len(candidates):
        overlap = (iou_3d if metric == "3d" else iou_bev)(det.boxes, gt.boxes[candidates])

    taken = np.zeros(len(candidates), dtype=bool)
    scores, hits = [], []
    for d in order:
        free = np.where(taken, -1.0, overlap[d]) if len(candidates) else np.zeros(0)
        best = int(free.argmax()) if len(free) else -1
        if best >= 0 and free[best] >= iou_threshold:
            taken[best] = True
            if status[candidates[best]] == 1:
                scores.append(det.scores[d])
                hits.append(True)
        elif not det_ignored[d]:
            scores.append(det.scores[d])
            hits.append(False)
    return scores, hits, int((status == 1).sum())


def average_precision(gt_list, det_list, class_name="Car", difficulty="moderate", iou_threshold=0.7,
                      metric="3d", num_recall_points=40):
    """AP over a list of frames. gt_list / det_list hold `kitti.Objects` per frame."""
    all_scores, all_hits, num_gt = [], [], 0
    for gt, det in zip(gt_list, det_list):
        scores, hits, count = _match_frame(gt, det, class_name, difficulty, iou_threshold, metric)
        all_scores += scores
        all_hits += hits
        num_gt += count
    if num_gt == 0:
        return float("nan")
    if not all_scores:
        return 0.0
    order = np.argsort(-np.asarray(all_scores), kind="stable")
    hits = np.asarray(all_hits)[order]
    true_positives = np.cumsum(hits)
    precision = true_positives / np.arange(1, len(hits) + 1)
    recalls = true_positives / num_gt
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    sample_points = np.linspace(1 / num_recall_points, 1, num_recall_points)
    ap = 0.0
    for r in sample_points:
        reached = np.flatnonzero(recalls >= r - 1e-12)
        ap += envelope[reached[0]] if len(reached) else 0.0
    return ap / num_recall_points


def evaluate(gt_list, det_list, class_name="Car", iou_threshold=0.7):
    results = {}
    for metric in ("3d", "bev"):
        for difficulty in DIFFICULTIES:
            ap = average_precision(gt_list, det_list, class_name, difficulty, iou_threshold, metric)
            results[f"ap_{metric}_{difficulty}"] = 100.0 * ap
    return results
