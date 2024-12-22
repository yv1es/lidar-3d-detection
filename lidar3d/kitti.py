"""Readers and writers for the KITTI object layout.

root/
  ImageSets/{train,val,test}.txt   frame ids, one per line (optional)
  velodyne/<id>.bin                float32 (N, 4): x, y, z, intensity
  label_2/<id>.txt                 ground truth
  calib/<id>.txt                   P2, R0_rect, Tr_velo_to_cam
  image_2/<id>.png                 left color camera
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .boxes import box_corners


@dataclass
class Calibration:
    P2: np.ndarray
    R0: np.ndarray
    velo_to_cam: np.ndarray

    @classmethod
    def from_file(cls, path):
        values = {}
        for line in Path(path).read_text().splitlines():
            if ":" in line:
                key, rest = line.split(":", 1)
                values[key.strip()] = np.array(rest.split(), dtype=np.float64)
        return cls(
            P2=values["P2"].reshape(3, 4),
            R0=values["R0_rect"].reshape(3, 3),
            velo_to_cam=values["Tr_velo_to_cam"].reshape(3, 4),
        )

    def velo_to_rect(self, points):
        homogeneous = np.hstack([points[:, :3], np.ones((len(points), 1))])
        return homogeneous @ self.velo_to_cam.T @ self.R0.T

    def rect_to_velo(self, points):
        rotation, translation = self.velo_to_cam[:, :3], self.velo_to_cam[:, 3]
        cam = points @ np.linalg.inv(self.R0).T
        return (cam - translation) @ rotation

    def rect_to_image(self, points):
        """(N, 3) rect -> pixel coordinates (N, 2) and depth (N,)."""
        homogeneous = np.hstack([points, np.ones((len(points), 1))]) @ self.P2.T
        depth = homogeneous[:, 2]
        return homogeneous[:, :2] / np.where(np.abs(depth) < 1e-6, 1e-6, depth)[:, None], depth

    def boxes_to_image_rects(self, boxes, image_shape=None):
        """Tight 2D boxes (N, 4) [x1, y1, x2, y2] around the projected 3D corners."""
        if len(boxes) == 0:
            return np.zeros((0, 4))
        corners = box_corners(boxes)
        uv, _ = self.rect_to_image(corners.reshape(-1, 3))
        uv = uv.reshape(-1, 8, 2)
        rects = np.concatenate([uv.min(1), uv.max(1)], axis=1)
        if image_shape is not None:
            height, width = image_shape[:2]
            rects[:, [0, 2]] = rects[:, [0, 2]].clip(0, width - 1)
            rects[:, [1, 3]] = rects[:, [1, 3]].clip(0, height - 1)
        return rects


@dataclass
class Objects:
    """Parsed label or detection file. Boxes are (x, y, z, h, w, l, ry) in rect coordinates."""

    names: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype="<U16"))
    truncated: np.ndarray = field(default_factory=lambda: np.zeros(0))
    occluded: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    alpha: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rects: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    scores: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __len__(self):
        return len(self.names)

    def select(self, mask):
        return Objects(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))

    def of_class(self, *names):
        return self.select(np.isin(self.names, names))


def read_objects(path):
    path = Path(path)
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    if not rows:
        return Objects()
    names = np.array([r[0] for r in rows])
    values = np.array([[float(v) for v in r[1:]] for r in rows])
    h, w, l = values[:, 7], values[:, 8], values[:, 9]
    boxes = np.stack([values[:, 10], values[:, 11], values[:, 12], h, w, l, values[:, 13]], 1)
    scores = values[:, 14] if values.shape[1] > 14 else np.ones(len(rows))
    return Objects(
        names=names,
        truncated=values[:, 0],
        occluded=values[:, 1].astype(int),
        alpha=values[:, 2],
        rects=values[:, 3:7],
        boxes=boxes,
        scores=scores,
    )


def write_detections(path, boxes, scores, calib, image_shape=None, name="Car"):
    boxes = np.asarray(boxes).reshape(-1, 7)
    rects = calib.boxes_to_image_rects(boxes, image_shape)
    lines = []
    for box, score, rect in zip(boxes, np.asarray(scores).reshape(-1), rects):
        x, y, z, h, w, l, ry = box
        alpha = ry - np.arctan2(x, z)
        lines.append(
            f"{name} -1 -1 {alpha:.4f} {rect[0]:.2f} {rect[1]:.2f} {rect[2]:.2f} {rect[3]:.2f} "
            f"{h:.4f} {w:.4f} {l:.4f} {x:.4f} {y:.4f} {z:.4f} {ry:.4f} {score:.4f}"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


@dataclass
class Frame:
    frame_id: str
    points: np.ndarray  # (N, 4) velodyne x, y, z, intensity
    calib: Calibration
    objects: Objects
    image_shape: tuple

    def points_rect(self):
        return self.calib.velo_to_rect(self.points)


class KittiObjectDataset:
    def __init__(self, root, split=None):
        self.root = Path(root)
        if not (self.root / "velodyne").is_dir():
            raise FileNotFoundError(f"no KITTI object layout under {self.root} (missing velodyne/)")
        split_file = self.root / "ImageSets" / f"{split}.txt"
        if split and split_file.exists():
            self.frame_ids = split_file.read_text().split()
        else:
            self.frame_ids = sorted(p.stem for p in (self.root / "velodyne").glob("*.bin"))

    def __len__(self):
        return len(self.frame_ids)

    def velodyne(self, frame_id):
        return np.fromfile(self.root / "velodyne" / f"{frame_id}.bin", dtype=np.float32).reshape(-1, 4)

    def calib(self, frame_id):
        return Calibration.from_file(self.root / "calib" / f"{frame_id}.txt")

    def objects(self, frame_id):
        return read_objects(self.root / "label_2" / f"{frame_id}.txt")

    def image(self, frame_id):
        from PIL import Image

        return np.asarray(Image.open(self.root / "image_2" / f"{frame_id}.png").convert("RGB"))

    def image_shape(self, frame_id):
        path = self.root / "image_2" / f"{frame_id}.png"
        if not path.exists():
            return (375, 1242)
        from PIL import Image

        width, height = Image.open(path).size
        return (height, width)

    def frame(self, index_or_id):
        frame_id = self.frame_ids[index_or_id] if isinstance(index_or_id, int) else index_or_id
        return Frame(
            frame_id=frame_id,
            points=self.velodyne(frame_id),
            calib=self.calib(frame_id),
            objects=self.objects(frame_id),
            image_shape=self.image_shape(frame_id),
        )


def camera_fov_mask(points_rect, calib, image_shape):
    uv, depth = calib.rect_to_image(points_rect)
    height, width = image_shape[:2]
    return (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
