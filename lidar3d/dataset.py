import numpy as np
import torch
from torch.utils.data import Dataset

from .kitti import KittiObjectDataset, camera_fov_mask
from .proposals import make_proposal_source
from .roi import pool_rois
from .targets import assign_targets, encode_residuals, sample_rois


def point_features(points_velo, points_rect):
    intensity = points_velo[:, 3:4]
    distance = np.linalg.norm(points_rect, axis=1, keepdims=True) / 70.0 - 0.5
    return np.concatenate([intensity, distance], axis=1).astype(np.float32)


class RoiDataset(Dataset):
    """One item per frame: proposals pooled into ROIs, with targets for training and evaluation."""

    def __init__(self, root, split, config, train=False, seed=0):
        self.kitti = KittiObjectDataset(root, split)
        self.config = config
        self.train = train
        self.class_name = config.get("class_name", "Car")
        self.proposals = make_proposal_source(root, config)
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.kitti)

    def _rng(self, index):
        if self.train:
            return np.random.default_rng((self.seed, self.epoch, index))
        return np.random.default_rng((self.seed, index))

    def __getitem__(self, index):
        cfg = self.config
        rng = self._rng(index)
        frame = self.kitti.frame(index)
        points_rect = frame.points_rect()
        points_velo = frame.points
        if cfg.get("camera_fov_only", True):
            in_view = camera_fov_mask(points_rect, frame.calib, frame.image_shape)
            points_rect, points_velo = points_rect[in_view], points_velo[in_view]
        features = point_features(points_velo, points_rect)
        gt_boxes = frame.objects.of_class(self.class_name).boxes

        proposals, scores = self.proposals(frame, rng=rng, gt_boxes=gt_boxes, points_rect=points_rect)
        if len(proposals) > cfg.get("max_proposals", 300):
            top = np.argsort(-scores, kind="stable")[: cfg["max_proposals"]]
            proposals, scores = proposals[top], scores[top]

        if self.train:
            chosen, matched, iou = sample_rois(
                proposals, gt_boxes, rng=rng, num_samples=cfg["rois_per_frame"],
                max_foreground=cfg["max_foreground"], hard_ratio=cfg["hard_ratio"],
                fg_iou=cfg["fg_iou"], bg_iou=cfg["bg_iou"], hard_bg_iou=cfg["hard_bg_iou"],
            )
            proposals, scores = proposals[chosen], scores[chosen]
        else:
            matched, iou = assign_targets(proposals, gt_boxes)

        keep, inputs = pool_rois(points_rect, features, proposals, cfg["roi_margin"], cfg["roi_points"], rng)
        if self.train and not keep.all():
            # rare: a sampled background box was empty; reuse a non-empty ROI to keep the batch size
            fill = np.flatnonzero(keep)
            if len(fill) == 0:
                return self[(index + 1) % len(self)]
            source = rng.choice(fill, (~keep).sum())
            proposals[~keep], matched[~keep], iou[~keep] = proposals[source], matched[source], iou[source]
            keep, inputs = pool_rois(points_rect, features, proposals, cfg["roi_margin"], cfg["roi_points"], rng)
        proposals, matched, iou = proposals[keep], matched[keep], iou[keep]

        assigned = gt_boxes[np.maximum(matched, 0)] if len(gt_boxes) else proposals
        return {
            "frame_id": frame.frame_id,
            "inputs": inputs,
            "proposals": proposals.astype(np.float32),
            "targets": encode_residuals(proposals, assigned),
            "iou": iou.astype(np.float32),
        }


def collate_rois(batch):
    """Every ROI is an independent sample: concatenate along the ROI axis, remember the frame."""
    out = {
        "frame_ids": [item["frame_id"] for item in batch],
        "frame_index": torch.cat([torch.full((len(item["iou"]),), i) for i, item in enumerate(batch)]),
    }
    for key in ("inputs", "proposals", "targets", "iou"):
        out[key] = torch.from_numpy(np.concatenate([item[key] for item in batch]))
    return out
