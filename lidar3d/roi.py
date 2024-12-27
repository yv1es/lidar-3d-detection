import numpy as np

from .boxes import enlarge, to_box_frame


def pool_rois(points, features, proposals, margin=1.0, num_points=512, rng=None):
    """Gather a fixed-size point set inside every (enlarged) proposal.

    points (N, 3) rect coordinates, features (N, C), proposals (K, 7).
    Points are expressed in each proposal's own frame (bottom center origin, x along length).
    Returns keep (K,) bool for proposals with at least one point, and pooled (K', num_points, 3 + C).
    """
    rng = rng or np.random.default_rng()
    proposals = np.asarray(proposals, dtype=np.float64).reshape(-1, 7)
    grown = enlarge(proposals, margin)
    keep = np.zeros(len(proposals), dtype=bool)
    pooled = []
    radius = 0.5 * np.hypot(grown[:, 4], grown[:, 5])
    for i, box in enumerate(grown):
        near = np.flatnonzero(
            (np.abs(points[:, 0] - box[0]) <= radius[i]) & (np.abs(points[:, 2] - box[2]) <= radius[i])
        )
        local = to_box_frame(points[near], box)
        h, w, l = box[3:6]
        inside = (
            (np.abs(local[:, 0]) <= l / 2) & (np.abs(local[:, 2]) <= w / 2)
            & (local[:, 1] <= 0) & (local[:, 1] >= -h)
        )
        hits = near[inside]
        if len(hits) == 0:
            continue
        keep[i] = True
        choice = rng.choice(len(hits), num_points, replace=len(hits) < num_points)
        hits = hits[choice]
        canonical = to_box_frame(points[hits], proposals[i])
        pooled.append(np.concatenate([canonical, features[hits]], axis=1))
    channels = 3 + features.shape[1]
    pooled = np.stack(pooled).astype(np.float32) if pooled else np.zeros((0, num_points, channels), np.float32)
    return keep, pooled
