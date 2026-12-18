"""KITTI raw drives: LiDAR sweeps, camera frames, GPS/IMU ego poses and tracklet annotations.

Tracklet boxes are (x, y, z, l, w, h, yaw) in the velodyne frame with z at the bottom face.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EARTH_RADIUS = 6378137.0


def _read_calib(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        key, _, rest = line.partition(":")
        try:
            values[key] = np.array(rest.split(), dtype=np.float64)
        except ValueError:
            pass
    return values


def _rigid(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(rotation).reshape(3, 3)
    transform[:3, 3] = translation
    return transform


def oxts_poses(oxts):
    """GPS/IMU rows (N, 30) -> IMU poses (N, 4, 4) in a local metric frame anchored at the first row."""
    lat, lon, alt, roll, pitch, yaw = (oxts[:, i] for i in range(6))
    scale = np.cos(np.radians(lat[0]))
    x = scale * np.radians(lon) * EARTH_RADIUS
    y = scale * EARTH_RADIUS * np.log(np.tan(np.radians(90 + lat) / 2))
    poses = []
    for i in range(len(oxts)):
        cr, sr, cp, sp, cy, sy = np.cos(roll[i]), np.sin(roll[i]), np.cos(pitch[i]), np.sin(pitch[i]), np.cos(yaw[i]), np.sin(yaw[i])
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        poses.append(_rigid(rz @ ry @ rx, [x[i], y[i], alt[i]]))
    poses = np.stack(poses)
    return np.linalg.inv(poses[0]) @ poses


@dataclass
class Track:
    track_id: int
    label: str
    size: np.ndarray  # l, w, h
    first_frame: int
    poses: np.ndarray  # (n, 4): x, y, z, yaw in the velodyne frame of each frame

    def box_at(self, frame):
        i = frame - self.first_frame
        if not 0 <= i < len(self.poses):
            return None
        x, y, z, yaw = self.poses[i]
        return np.array([x, y, z, *self.size, yaw])


def read_tracklets(path):
    tracks = []
    for track_id, item in enumerate(ET.parse(path).getroot().find("tracklets").findall("item")):
        poses = [[float(p.find(k).text) for k in ("tx", "ty", "tz", "rz")] for p in item.find("poses").findall("item")]
        tracks.append(Track(
            track_id=track_id,
            label=item.find("objectType").text,
            size=np.array([float(item.find(k).text) for k in ("l", "w", "h")]),
            first_frame=int(item.find("first_frame").text),
            poses=np.array(poses).reshape(-1, 4),
        ))
    return tracks


def tracklet_corners(boxes):
    """(N, 7) velodyne boxes -> (N, 8, 3) corners, top face 0-3, bottom 4-7, front face 0, 3, 4, 7."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    l, w, h = boxes[:, 3:4], boxes[:, 4:5], boxes[:, 5:6]
    x = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * 0.5 * l
    y = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * 0.5 * w
    z = np.array([1, 1, 1, 1, 0, 0, 0, 0]) * h
    c, s = np.cos(boxes[:, 6:7]), np.sin(boxes[:, 6:7])
    return np.stack([c * x - s * y, s * x + c * y, z], -1) + boxes[:, None, :3]


class RawDrive:
    def __init__(self, drive_dir):
        self.dir = Path(drive_dir)
        calib_dir = self.dir.parent
        velo_cam = _read_calib(calib_dir / "calib_velo_to_cam.txt")
        imu_velo = _read_calib(calib_dir / "calib_imu_to_velo.txt")
        cam = _read_calib(calib_dir / "calib_cam_to_cam.txt")
        self.velo_to_cam0 = _rigid(velo_cam["R"], velo_cam["T"])
        self.imu_to_velo = _rigid(imu_velo["R"], imu_velo["T"])
        rect = np.eye(4)
        rect[:3, :3] = cam["R_rect_00"].reshape(3, 3)
        self.velo_to_image = cam["P_rect_02"].reshape(3, 4) @ rect @ self.velo_to_cam0

        self.frames = sorted(int(p.stem) for p in (self.dir / "velodyne_points" / "data").glob("*.bin"))
        oxts = np.array([np.loadtxt(self.dir / "oxts" / "data" / f"{i:010d}.txt") for i in self.frames])
        imu_poses = oxts_poses(oxts)
        self.velo_poses = imu_poses @ np.linalg.inv(self.imu_to_velo)
        tracklet_file = self.dir / "tracklet_labels.xml"
        self.tracks = read_tracklets(tracklet_file) if tracklet_file.exists() else []

    def __len__(self):
        return len(self.frames)

    def velodyne(self, i):
        return np.fromfile(self.dir / "velodyne_points" / "data" / f"{self.frames[i]:010d}.bin", np.float32).reshape(-1, 4)

    def image(self, i):
        from PIL import Image

        path = self.dir / "image_02" / "data" / f"{self.frames[i]:010d}.png"
        return np.asarray(Image.open(path).convert("RGB")) if path.exists() else None

    def boxes(self, i):
        """Track ids, labels and velodyne-frame boxes (K, 7) visible in frame i."""
        ids, labels, boxes = [], [], []
        for track in self.tracks:
            box = track.box_at(self.frames[i])
            if box is not None:
                ids.append(track.track_id)
                labels.append(track.label)
                boxes.append(box)
        return np.array(ids, dtype=int), labels, np.array(boxes).reshape(-1, 7)

    def project(self, points_velo):
        homogeneous = np.hstack([points_velo, np.ones((len(points_velo), 1))]) @ self.velo_to_image.T
        depth = homogeneous[:, 2]
        return homogeneous[:, :2] / np.where(np.abs(depth) < 1e-6, 1e-6, depth)[:, None], depth
