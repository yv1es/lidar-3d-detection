import torch

from lidar3d.losses import RefinementLoss
from lidar3d.model import RefinementNet
from lidar3d.pointnet2 import ball_query, farthest_point_sample


def test_fps_spreads_points():
    xyz = torch.tensor([[[0.0, 0, 0], [0.1, 0, 0], [10, 0, 0], [0, 10, 0], [0.2, 0, 0]]])
    assert set(farthest_point_sample(xyz, 3)[0].tolist()) == {0, 2, 3}


def test_fps_matches_brute_force_property():
    torch.manual_seed(0)
    xyz = torch.randn(2, 300, 3)
    idx = farthest_point_sample(xyz, 16)
    assert all(len(set(row.tolist())) == 16 for row in idx)
    for b in range(2):
        chosen = xyz[b, idx[b]]
        for k in range(1, 16):
            dist_to_set = torch.cdist(xyz[b], chosen[:k]).min(1).values
            assert torch.isclose(dist_to_set[idx[b, k]], dist_to_set.max())


def test_ball_query_returns_in_radius_neighbors_in_index_order():
    xyz = torch.tensor([[[0.0, 0, 0], [5, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [9, 9, 9]]])
    centers = xyz[:, :1]
    idx = ball_query(xyz, centers, radius=0.5, num_neighbors=5)
    assert idx[0, 0].tolist() == [0, 2, 3, 0, 0]


def test_forward_backward_on_random_rois():
    torch.manual_seed(0)
    model = RefinementNet(in_channels=2, num_centers=(32, 8, None), radii=(0.5, 1.0, None),
                          num_neighbors=(16, 16, None), mlps=((16, 32), (32, 64), (64, 128)))
    inputs = torch.randn(10, 128, 5)
    residuals, logits = model(inputs)
    assert residuals.shape == (10, 7) and logits.shape == (10,)
    iou = torch.linspace(0, 0.9, 10)
    loss, parts = RefinementLoss()(residuals, logits, torch.randn(10, 7), iou)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert parts["reg"] > 0 and parts["cls"] > 0


def test_loss_ignores_gray_zone_and_background_regression():
    loss = RefinementLoss()
    residuals = torch.randn(4, 7, requires_grad=True)
    logits = torch.zeros(4, requires_grad=True)
    total, parts = loss(residuals, logits, torch.zeros(4, 7), torch.tensor([0.1, 0.2, 0.5, 0.52]))
    assert parts["reg"] == 0
    total.backward()
    assert torch.all(logits.grad[2:] == 0)
