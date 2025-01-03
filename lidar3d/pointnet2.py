"""PointNet++ set abstraction in plain PyTorch (no compiled CUDA extension)."""

import torch
import torch.nn as nn


def farthest_point_sample(xyz, num_samples):
    """xyz (B, N, 3) -> indices (B, num_samples). Starts from point 0 like the reference kernel."""
    batch, num_points, _ = xyz.shape
    indices = torch.zeros(batch, num_samples, dtype=torch.long, device=xyz.device)
    min_dist = torch.full((batch, num_points), float("inf"), device=xyz.device, dtype=xyz.dtype)
    farthest = torch.zeros(batch, dtype=torch.long, device=xyz.device)
    batch_index = torch.arange(batch, device=xyz.device)
    for i in range(num_samples):
        indices[:, i] = farthest
        newest = xyz[batch_index, farthest].unsqueeze(1)
        min_dist = torch.minimum(min_dist, ((xyz - newest) ** 2).sum(-1))
        farthest = min_dist.argmax(-1)
    return indices


def ball_query(xyz, centers, radius, num_neighbors):
    """First `num_neighbors` points (in index order) within `radius` of every center.

    xyz (B, N, 3), centers (B, S, 3) -> indices (B, S, num_neighbors). Short neighborhoods are
    padded with their first hit, matching the CUDA implementation. Every center taken from xyz
    has at least itself as a neighbor.
    """
    num_points = xyz.shape[1]
    sq_dist = torch.cdist(centers, xyz).square_()
    arange = torch.arange(num_points, device=xyz.device).expand_as(sq_dist)
    candidates = torch.where(sq_dist <= radius * radius, arange, num_points)
    k = min(num_neighbors, num_points)
    nearest_first = candidates.topk(k, dim=-1, largest=False).values
    first = nearest_first[..., :1]
    first = torch.where(first == num_points, sq_dist.argmin(-1, keepdim=True), first)
    nearest_first = torch.where(nearest_first == num_points, first, nearest_first)
    if k < num_neighbors:
        nearest_first = torch.cat([nearest_first, first.expand(-1, -1, num_neighbors - k)], -1)
    return nearest_first


def gather_points(values, indices):
    """values (B, N, C), indices (B, ...) -> (B, ..., C)."""
    batch = values.shape[0]
    flat = indices.reshape(batch, -1)
    gathered = torch.gather(values, 1, flat.unsqueeze(-1).expand(-1, -1, values.shape[-1]))
    return gathered.reshape(*indices.shape, values.shape[-1])


class SetAbstraction(nn.Module):
    """Sample centers with FPS, group neighbors by ball query, run a shared MLP, max-pool.

    num_centers=None groups the whole set into a single global feature.
    """

    def __init__(self, num_centers, radius, num_neighbors, in_channels, mlp, use_xyz=True):
        super().__init__()
        self.num_centers = num_centers
        self.radius = radius
        self.num_neighbors = num_neighbors
        self.use_xyz = use_xyz
        layers = []
        channels = in_channels + (3 if use_xyz else 0)
        for out_channels in mlp:
            layers += [
                nn.Conv2d(channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
            channels = out_channels
        self.mlp = nn.Sequential(*layers)
        self.out_channels = channels

    def forward(self, xyz, features):
        """xyz (B, N, 3), features (B, N, C) or None -> new_xyz (B, S, 3), new_features (B, S, C')."""
        if self.num_centers is None:
            new_xyz = xyz.new_zeros(xyz.shape[0], 1, 3)
            grouped_xyz = xyz.unsqueeze(1)
            grouped_features = None if features is None else features.unsqueeze(1)
        else:
            centers = farthest_point_sample(xyz.detach(), self.num_centers)
            new_xyz = gather_points(xyz, centers)
            neighbors = ball_query(xyz.detach(), new_xyz.detach(), self.radius, self.num_neighbors)
            grouped_xyz = gather_points(xyz, neighbors) - new_xyz.unsqueeze(2)
            grouped_features = None if features is None else gather_points(features, neighbors)

        parts = []
        if self.use_xyz:
            parts.append(grouped_xyz)
        if grouped_features is not None:
            parts.append(grouped_features)
        grouped = torch.cat(parts, -1).permute(0, 3, 1, 2)  # (B, C, S, K)
        new_features = self.mlp(grouped).max(-1).values.transpose(1, 2)
        return new_xyz, new_features.contiguous()
