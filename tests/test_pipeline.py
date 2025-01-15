import numpy as np
import yaml

from lidar3d.dataset import RoiDataset, collate_rois
from lidar3d.evaluate import average_precision, recall
from lidar3d.kitti import KittiObjectDataset, Objects, read_objects, write_detections
from lidar3d.roi import pool_rois
from lidar3d import train


def config():
    return yaml.safe_load(open("configs/refine.yaml"))


def test_frame_roundtrip(synthetic_kitti):
    kitti = KittiObjectDataset(synthetic_kitti)
    frame = kitti.frame(0)
    rect = frame.points_rect()
    assert np.allclose(frame.calib.rect_to_velo(rect), frame.points[:, :3], atol=1e-4)
    assert len(frame.objects) == 3


def test_roi_pool_is_canonical(synthetic_kitti):
    frame = KittiObjectDataset(synthetic_kitti).frame(0)
    rect = frame.points_rect()
    boxes = frame.objects.boxes
    keep, pooled = pool_rois(rect, np.zeros((len(rect), 1)), boxes, margin=0.0, num_points=64)
    assert keep.all() and pooled.shape == (3, 64, 4)
    assert np.all(np.abs(pooled[..., 0]) <= 1.95 + 1e-5) and np.all(np.abs(pooled[..., 2]) <= 0.8 + 1e-5)
    empty = np.array([[0, 1.6, -50, 1.5, 1.6, 3.9, 0]])
    keep, pooled = pool_rois(rect, np.zeros((len(rect), 1)), empty)
    assert not keep.any() and pooled.shape[0] == 0


def test_detection_files_and_ap(synthetic_kitti, tmp_path):
    kitti = KittiObjectDataset(synthetic_kitti)
    gts, dets = [], []
    for frame_id in kitti.frame_ids:
        gt = kitti.objects(frame_id)
        path = tmp_path / f"{frame_id}.txt"
        noisy = gt.boxes.copy()
        noisy[0, 0] += 3.0  # one miss per frame
        write_detections(path, noisy, np.array([0.5, 0.8, 0.7]), kitti.calib(frame_id))
        gts.append(gt)
        dets.append(read_objects(path))
    gts = [Objects(**{**g.__dict__, "rects": np.tile([500, 150, 600, 230], (len(g), 1))}) for g in gts]
    ap = average_precision(gts, dets, difficulty="moderate")
    assert np.isclose(ap, 26 / 40)  # recall caps at 2/3 with perfect precision
    assert recall(dets[0].boxes, gts[0].boxes) == 2 / 3


def test_dataset_and_short_training_run(synthetic_kitti, tmp_path):
    cfg = config()
    data_cfg = {**cfg["data"], "camera_fov_only": False, "roi_points": 128, "rois_per_frame": 16, "max_foreground": 8}
    batch = collate_rois([RoiDataset(synthetic_kitti, "train", data_cfg, train=True)[i] for i in range(2)])
    assert batch["inputs"].shape == (32, 128, 5) and batch["frame_index"].tolist() == [0] * 16 + [1] * 16

    train.main([
        "--max-steps", "2", "--device", "cpu",
        f"data.root={synthetic_kitti}", "data.camera_fov_only=false", "data.roi_points=128",
        "data.rois_per_frame=16", "data.max_foreground=8", "train.epochs=1", "train.workers=0",
        "train.batch_frames=2", f"train.output_dir={tmp_path / 'run'}",
    ])
    assert (tmp_path / "run" / "last.pt").exists()
    assert len(list((tmp_path / "run" / "val_detections").glob("*.txt"))) == 3
