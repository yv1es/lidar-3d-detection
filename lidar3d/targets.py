import numpy as np

from .boxes import iou_3d


def wrap_angle(angle, period=2 * np.pi):
    return (angle + period / 2) % period - period / 2


def encode_residuals(proposals, targets):
    """Targets relative to proposals: center offset in the proposal frame, log size ratio, yaw delta.

    The yaw delta lives in [-pi/2, pi/2): a box flipped by pi is the same box.
    """
    proposals, targets = np.asarray(proposals).reshape(-1, 7), np.asarray(targets).reshape(-1, 7)
    offset = targets[:, :3] - proposals[:, :3]
    c, s = np.cos(proposals[:, 6]), np.sin(proposals[:, 6])
    dx = c * offset[:, 0] - s * offset[:, 2]
    dz = s * offset[:, 0] + c * offset[:, 2]
    size = np.log(targets[:, 3:6] / proposals[:, 3:6])
    dyaw = wrap_angle(targets[:, 6] - proposals[:, 6], np.pi)
    return np.concatenate([np.stack([dx, offset[:, 1], dz], 1), size, dyaw[:, None]], 1).astype(np.float32)


def decode_residuals(proposals, residuals):
    proposals, residuals = np.asarray(proposals).reshape(-1, 7), np.asarray(residuals).reshape(-1, 7)
    c, s = np.cos(proposals[:, 6]), np.sin(proposals[:, 6])
    x = proposals[:, 0] + c * residuals[:, 0] + s * residuals[:, 2]
    z = proposals[:, 2] - s * residuals[:, 0] + c * residuals[:, 2]
    y = proposals[:, 1] + residuals[:, 1]
    size = proposals[:, 3:6] * np.exp(np.clip(residuals[:, 3:6], -3, 3))
    yaw = wrap_angle(proposals[:, 6] + residuals[:, 6])
    return np.concatenate([np.stack([x, y, z], 1), size, yaw[:, None]], 1)


def assign_targets(proposals, gt_boxes):
    """Match every proposal to the ground truth box it overlaps most.

    Returns matched gt index (K,) and its 3D IoU (K,). Without ground truth: index -1, IoU 0.
    """
    if len(gt_boxes) == 0:
        return np.full(len(proposals), -1), np.zeros(len(proposals))
    iou = iou_3d(proposals, gt_boxes)
    matched = iou.argmax(1)
    return matched, iou[np.arange(len(proposals)), matched]


def _draw(pool, count, rng):
    return rng.choice(pool, count, replace=len(pool) < count) if count > 0 else np.zeros(0, int)


def sample_rois(proposals, gt_boxes, rng=None, num_samples=64, max_foreground=32, hard_ratio=0.5,
                fg_iou=0.55, bg_iou=0.45, hard_bg_iou=0.05):
    """Pick a fixed training batch of proposals per frame, balancing foreground and background.

    Foreground: IoU >= fg_iou, plus the best proposal of each gt box so every object is seen.
    Background: IoU < bg_iou, split into hard (>= hard_bg_iou) and easy, mixed by hard_ratio.
    Returns sampled proposal indices, their matched gt index and IoU.
    """
    rng = rng or np.random.default_rng()
    matched, iou = assign_targets(proposals, gt_boxes)

    foreground = iou >= fg_iou
    if len(gt_boxes):
        pairwise = iou_3d(proposals, gt_boxes)
        best = pairwise.argmax(0)
        has_overlap = pairwise[best, np.arange(len(gt_boxes))] > 0
        foreground[best[has_overlap]] = True
        matched[best[has_overlap]] = np.flatnonzero(has_overlap)
        iou[best[has_overlap]] = pairwise[best[has_overlap], np.flatnonzero(has_overlap)]
    fg = np.flatnonzero(foreground)
    hard = np.flatnonzero(~foreground & (iou < bg_iou) & (iou >= hard_bg_iou))
    easy = np.flatnonzero(~foreground & (iou < hard_bg_iou))

    if len(hard) + len(easy) == 0:
        num_fg = num_samples
    else:
        num_fg = min(len(fg), max_foreground) if len(fg) else 0
    num_bg = num_samples - num_fg

    if len(hard) and len(easy):
        num_hard = int(round(num_bg * hard_ratio))
        bg = np.concatenate([_draw(hard, num_hard, rng), _draw(easy, num_bg - num_hard, rng)])
    else:
        bg = _draw(hard if len(hard) else easy, num_bg, rng)

    if len(fg) == 0 and len(bg) == 0:
        chosen = _draw(np.arange(len(proposals)), num_samples, rng)
    else:
        chosen = np.concatenate([_draw(fg, num_fg, rng) if len(fg) else np.zeros(0, int), bg]).astype(int)
    return chosen, matched[chosen], iou[chosen]
