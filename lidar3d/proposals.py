"""Where the first-stage proposals come from.

`FileProposals` reads KITTI-format detection files written by any first-stage detector.
`JitteredProposals` fakes a first stage from the labels (noisy copies of every gt box plus
random background boxes), so the refinement stage can be trained without one. Its proposals
leak the labels, so AP measured on them is only a sanity check.
"""

from pathlib import Path

import numpy as np

from .kitti import read_objects

MEAN_CAR_SIZE = np.array([1.53, 1.63, 3.88])  # h, w, l


class FileProposals:
    def __init__(self, directory, class_name="Car"):
        self.directory = Path(directory)
        self.class_name = class_name

    def __call__(self, frame, rng=None, **_):
        objects = read_objects(self.directory / f"{frame.frame_id}.txt").of_class(self.class_name)
        return objects.boxes, objects.scores


class JitteredProposals:
    def __init__(self, per_object=24, num_background=96, center_noise=0.6, size_noise=0.12, yaw_noise=0.35):
        self.per_object = per_object
        self.num_background = num_background
        self.center_noise = center_noise
        self.size_noise = size_noise
        self.yaw_noise = yaw_noise

    def __call__(self, frame, rng=None, gt_boxes=None, points_rect=None):
        rng = rng or np.random.default_rng()
        gt_boxes = frame.objects.of_class("Car").boxes if gt_boxes is None else gt_boxes
        points_rect = frame.points_rect() if points_rect is None else points_rect

        noisy = np.repeat(gt_boxes, self.per_object, axis=0)
        if len(noisy):
            scale = rng.uniform(0.2, 1.0, (len(noisy), 1))
            noisy[:, [0, 2]] += rng.normal(0, self.center_noise, (len(noisy), 2)) * scale
            noisy[:, 1] += rng.normal(0, 0.15, len(noisy))
            noisy[:, 3:6] *= np.exp(rng.normal(0, self.size_noise, (len(noisy), 3)))
            noisy[:, 6] += rng.normal(0, self.yaw_noise, len(noisy)) * scale[:, 0]

        anchors = points_rect[rng.choice(len(points_rect), self.num_background)]
        background = np.zeros((self.num_background, 7))
        background[:, [0, 2]] = anchors[:, [0, 2]]
        background[:, 1] = anchors[:, 1] + rng.uniform(0.0, 1.5, self.num_background)
        background[:, 3:6] = MEAN_CAR_SIZE * np.exp(rng.normal(0, 0.1, (self.num_background, 3)))
        background[:, 6] = rng.uniform(-np.pi, np.pi, self.num_background)

        boxes = np.concatenate([noisy, background])
        scores = np.concatenate([np.ones(len(noisy)), np.zeros(len(background))])
        return boxes, scores


def make_proposal_source(root, config):
    directory = config.get("proposal_dir")
    if directory:
        path = Path(directory)
        path = path if path.is_absolute() else Path(root) / path
        if path.is_dir():
            return FileProposals(path)
    return JitteredProposals(**config.get("jitter", {}))
