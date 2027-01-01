"""Visibility: attention pooling in place of the ResNet's average pool (A8).

After layer4 each frame is a 3x3 map of 512 channels. The original averages the
9 positions equally, so a hand over the lower lip counts as much as the lips.
Attention pooling learns a weight per position from the features themselves:

    s   = 1x1 conv(x)            [N, 1, 3, 3]   score per position
    w   = softmax over the 9 positions
    out = avg(x) + sum((w - uniform) * x)

The 1x1 conv starts at zero, so s = 0, w equals softmax(0) = uniform exactly and
the correction term is exactly 0: out == average pool bit for bit. Gradients
still flow into the conv through the softmax, so training can move it.
"""

import torch
from torch import Tensor, nn


class AttentionPool2d(nn.Module):
    """x [N, C, H, W] -> [N, C]; equals AdaptiveAvgPool2d(1) at init."""

    def __init__(self, channels: int = 512):
        super().__init__()
        self.score = nn.Conv2d(channels, 1, kernel_size=1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def weights(self, x: Tensor) -> Tensor:
        """Pooling weights [N, 1, H*W] (sum to 1 per frame)."""
        s = self.score(x).flatten(2)                        # [N, 1, H*W]
        return torch.softmax(s, dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        w = self.weights(x)
        uniform = torch.softmax(torch.zeros_like(w), dim=-1)  # same op -> same bits as w at init
        delta = ((w - uniform) * x.flatten(2)).sum(-1)       # [N, C], exactly 0 at init
        return self.avgpool(x).flatten(1) + delta
