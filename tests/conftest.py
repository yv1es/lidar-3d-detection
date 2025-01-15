import numpy as np
import pytest

from lidar3d.boxes import box_corners

CALIB = """P0: 721.5 0 609.6 0 0 721.5 172.9 0 0 0 1 0
P1: 721.5 0 609.6 -387.6 0 721.5 172.9 0 0 0 1 0
P2: 721.5 0 609.6 44.9 0 721.5 172.9 0.2 0 0 1 0.003
P3: 721.5 0 609.6 -339.5 0 721.5 172.9 2.2 0 0 1 0.005
R0_rect: 1 0 0 0 1 0 0 0 1
Tr_velo_to_cam: 0 -1 0 0 0 0 -1 -0.08 1 0 0 -0.27
"""


def sample_box_surface(box, count, rng):
    corners = box_corners(box[None])[0]
    lo, hi = corners.min(0), corners.max(0)
    points = rng.uniform(lo, hi, (count * 4, 3))
    from lidar3d.boxes import points_in_box

    return points[points_in_box(points, box)][:count]


def write_synthetic_kitti(root, num_frames=3, seed=0):
    """Flat ground + a few car-sized point blobs, in the KITTI object layout (rect == cam frame)."""
    rng = np.random.default_rng(seed)
    for sub in ("velodyne", "label_2", "calib"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    for i in range(num_frames):
        frame_id = f"{i:06d}"
        boxes = []
        for _ in range(3):
            boxes.append([rng.uniform(-8, 8), 1.65, rng.uniform(8, 35), 1.5, 1.6, 3.9, rng.uniform(-np.pi, np.pi)])
        boxes = np.array(boxes)
        ground = np.stack([rng.uniform(-15, 15, 6000), np.full(6000, 1.7), rng.uniform(2, 45, 6000)], 1)
        cars = np.concatenate([sample_box_surface(b, 400, rng) for b in boxes])
        rect = np.concatenate([ground, cars])
        # Tr_velo_to_cam above maps velo (x, y, z) -> cam (-y, -z - 0.08, x - 0.27)
        velo = np.stack([rect[:, 2] + 0.27, -rect[:, 0], -(rect[:, 1] + 0.08)], 1)
        cloud = np.concatenate([velo, rng.uniform(0, 1, (len(velo), 1))], 1).astype(np.float32)
        cloud.tofile(root / "velodyne" / f"{frame_id}.bin")
        (root / "calib" / f"{frame_id}.txt").write_text(CALIB)
        rows = [
            f"Car 0.00 0 0.0 500 150 600 230 {b[3]:.2f} {b[4]:.2f} {b[5]:.2f} {b[0]:.2f} {b[1]:.2f} {b[2]:.2f} {b[6]:.2f}"
            for b in boxes
        ]
        (root / "label_2" / f"{frame_id}.txt").write_text("\n".join(rows) + "\n")
    return root


@pytest.fixture
def synthetic_kitti(tmp_path):
    return write_synthetic_kitti(tmp_path / "kitti")
