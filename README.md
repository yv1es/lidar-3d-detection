<h1 align="center">LiDAR 3D Vehicle Detection</h1>

<p align="center">
  <img src="media/2011_09_26_drive_0015.gif" alt="Chase camera following the recording car through a KITTI drive with tracked 3D boxes" width="100%">
</p>

A two-stage 3D object detector for cars in KITTI-style LiDAR scans. A first stage proposes rough
3D boxes; this repo is the second stage. It pools the points inside each enlarged proposal, moves them
into the proposal's own frame, encodes them with PointNet++ set abstraction plus self-attention, and
predicts a confidence and a box correction for every proposal. Training assigns targets by 3D IoU and
samples balanced foreground / hard / easy background ROIs. Inference ends with bird's-eye-view NMS, and
evaluation reports proposal recall and KITTI-style AP. The PointNet++ ops (farthest point sampling, ball
query, grouping) are written in plain PyTorch, so nothing has to be compiled and it runs on CPU or GPU.

## Install

```bash
git clone https://github.com/yv1es/lidar-3d-detection && cd lidar-3d-detection
pixi install
```

## Quick start

```bash
pixi run render   # orbit animation + camera projection of the bundled sample frames -> media/
pixi run test     # IoU, NMS, target assignment, PointNet++ ops, model forward/backward, a short training run
```

<p align="center">
  <img src="media/000000_orbit.gif" alt="Orbiting view of a KITTI LiDAR sweep with 3D car boxes" width="100%">
</p>

<p align="center">
  <img src="media/000000_camera.png" alt="LiDAR points and 3D boxes projected into the camera image, with a bird's-eye view" width="100%">
</p>

The camera panel projects every LiDAR point that falls into the image (colored by depth) and draws the
3D boxes through the camera calibration. The bird's-eye view below shows the same boxes with a heading tick.
Both renders show **ground truth only**: no trained weights come with this repo. Pass
`--detections <dir>` to `python -m lidar3d.render` to draw predictions in orange.

<p align="center">
  <img src="media/000001_camera.png" alt="Second sample frame" width="100%">
</p>

## Driving sequence

The video on top follows the recording car through 25 s of a KITTI raw drive. Each LiDAR sweep is placed in
a world frame using the GPS/IMU poses, the camera chases the car on a smoothed path, and every annotated
object keeps one color per track id with a trail of its last two seconds. The inset shows the left camera
with the same boxes projected into it. These are the dataset's ground-truth tracklets, not detections.

```bash
pixi run fetch-sequence   # ~0.7 GB: LiDAR, left camera, GPS/IMU, tracklets, calibration -> data/raw/
pixi run render-drive     # 1080p mp4 + gif -> media/
```

The downloader opens the drive archive remotely and pulls only the members it needs with HTTP range
requests, so the other three cameras are never downloaded.

## Training

Point the trainer at a KITTI object `training/` folder:

```
kitti/
  velodyne/  label_2/  calib/  image_2/
  ImageSets/train.txt, val.txt      # optional, otherwise every frame is used
  proposals/<id>.txt                # first-stage boxes in KITTI result format (with scores)
```

```bash
pixi run train data.root=/path/to/kitti
pixi run train data.root=/path/to/kitti train.batch_frames=4 model.attention_heads=0   # any config key
```

Settings live in [`configs/refine.yaml`](configs/refine.yaml). Every epoch writes `last.pt`, KITTI-format
validation detections and a line in `metrics.jsonl`: proposal recall, recall after refinement, and
AP<sub>3D</sub> / AP<sub>BEV</sub> at IoU 0.7 (40 recall points, easy / moderate / hard).

Without a `proposals/` folder the trainer makes up a first stage from the labels: noisy copies of every
car plus random boxes in the background. That is enough to train and debug the refinement stage, but the
proposals are built from the labels, so validation AP measured on them is only a sanity check.

## How it works

| Step | Module |
| --- | --- |
| KITTI layout reader, calibration (velodyne -> rect -> image), result writer | [`kitti.py`](lidar3d/kitti.py) |
| Box corners, exact rotated BEV / 3D IoU (vectorized convex clipping), points in box | [`boxes.py`](lidar3d/boxes.py) |
| Proposals from files, or label jitter | [`proposals.py`](lidar3d/proposals.py) |
| Enlarge each proposal by 1 m, sample 512 points, express them in the box frame | [`roi.py`](lidar3d/roi.py) |
| IoU matching, fg / hard-bg / easy-bg sampling, residual encoding | [`targets.py`](lidar3d/targets.py) |
| FPS, ball query, grouping, set abstraction in plain PyTorch | [`pointnet2.py`](lidar3d/pointnet2.py) |
| Set abstraction + multi-head self-attention encoder, score and box heads | [`model.py`](lidar3d/model.py) |
| Smooth-L1 on foreground ROIs, BCE on confidently labeled ROIs | [`losses.py`](lidar3d/losses.py) |
| Decode, score threshold, BEV NMS | [`postprocess.py`](lidar3d/postprocess.py) |
| Recall, AP<sub>3D</sub> / AP<sub>BEV</sub> by difficulty | [`evaluate.py`](lidar3d/evaluate.py) |
| Orbit renderer and camera / BEV figure | [`viz/`](lidar3d/viz), [`render.py`](lidar3d/render.py) |
| KITTI raw drives: GPS/IMU poses, tracklets, downloader | [`sequence.py`](lidar3d/sequence.py), [`fetch.py`](lidar3d/fetch.py) |
| Chase-camera drive video | [`viz/drive.py`](lidar3d/viz/drive.py), [`render_drive.py`](lidar3d/render_drive.py) |

Boxes are `(x, y, z, h, w, l, ry)` in the rectified camera frame, with `(x, y, z)` at the center of the
bottom face, as in the KITTI labels. The network predicts the center offset in the proposal frame, the log
size ratio and the yaw change, which keeps the targets small and independent of where the car is.

## Data

`data/sample/` holds two frames from the [KITTI](https://www.cvlibs.net/datasets/kitti/) dataset (LiDAR sweep,
left color image, calibration, car annotations). The drive video uses `2011_09_26_drive_0015` from the
[KITTI raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php) with its tracklet annotations
(Geiger et al., "Vision meets Robotics: The KITTI Dataset", IJRR 2013). Both are licensed under
CC BY-NC-SA 3.0; the raw drive is downloaded on demand and not stored in the repo.

Began as a course project and extended.

## License

Code: MIT, see [LICENSE](LICENSE).
