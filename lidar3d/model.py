import torch
import torch.nn as nn
import torch.nn.functional as F

from .pointnet2 import SetAbstraction


class PointSelfAttention(nn.Module):
    """Multi-head self-attention across the sampled centers, residual + norm."""

    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, features):
        attended, _ = self.attention(features, features, features, need_weights=False)
        return F.relu(self.norm(features + attended))


def _head(in_channels, hidden, out_channels):
    layers = []
    for width in hidden:
        layers += [nn.Linear(in_channels, width), nn.ReLU(inplace=True)]
        in_channels = width
    layers.append(nn.Linear(in_channels, out_channels))
    return nn.Sequential(*layers)


class RefinementNet(nn.Module):
    """Second stage: scores and refines each proposal from the points pooled inside it.

    Input (R, P, 3 + C): canonical xyz followed by C point features, one row per ROI.
    Output: box residuals (R, 7) relative to the proposal and a confidence logit (R,).
    """

    def __init__(self, in_channels=2, num_centers=(128, 32, None), radii=(0.4, 0.8, None),
                 num_neighbors=(32, 32, None), mlps=((64, 64, 128), (128, 128, 256), (256, 256, 512)),
                 attention_heads=4, cls_fc=(256, 256), reg_fc=(256, 256)):
        super().__init__()
        self.in_channels = in_channels
        self.encoder = nn.ModuleList()
        self.attention = nn.ModuleList()
        channels = in_channels
        for centers, radius, neighbors, mlp in zip(num_centers, radii, num_neighbors, mlps):
            layer = SetAbstraction(centers, radius, neighbors, channels, list(mlp))
            self.encoder.append(layer)
            use_attention = centers is not None and attention_heads > 0
            self.attention.append(PointSelfAttention(layer.out_channels, attention_heads) if use_attention else nn.Identity())
            channels = layer.out_channels
        self.cls_head = _head(channels, cls_fc, 1)
        self.reg_head = _head(channels, reg_fc, 7)

    @classmethod
    def from_config(cls, config):
        return cls(**config)

    def forward(self, inputs):
        xyz = inputs[..., :3].contiguous()
        features = inputs[..., 3:].contiguous() if inputs.shape[-1] > 3 else None
        for layer, attention in zip(self.encoder, self.attention):
            xyz, features = layer(xyz, features)
            features = attention(features)
        global_features = features.squeeze(1)
        return self.reg_head(global_features), self.cls_head(global_features).squeeze(-1)
