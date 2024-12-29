import numpy as np

from .boxes import iou_bev
from .targets import decode_residuals


def nms_bev(boxes, scores, iou_threshold):
    """Greedy non-maximum suppression on bird's-eye-view IoU. Returns kept indices, best first."""
    boxes, scores = np.asarray(boxes).reshape(-1, 7), np.asarray(scores).reshape(-1)
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(-scores, kind="stable")
    overlap = iou_bev(boxes[order], boxes[order])
    suppressed = np.zeros(len(order), dtype=bool)
    keep = []
    for i in range(len(order)):
        if suppressed[i]:
            continue
        keep.append(order[i])
        suppressed |= overlap[i] >= iou_threshold
    return np.array(keep, dtype=int)


def final_detections(proposals, residuals, logits, score_threshold=0.3, nms_threshold=0.1):
    boxes = decode_residuals(proposals, residuals)
    scores = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
    confident = scores >= score_threshold
    boxes, scores = boxes[confident], scores[confident]
    keep = nms_bev(boxes, scores, nms_threshold)
    return boxes[keep], scores[keep]
