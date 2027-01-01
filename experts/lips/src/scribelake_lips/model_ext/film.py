"""Distance: FiLM (feature-wise scale and shift) per ResNet stage.

A far face gives a tiny, blurry mouth that the front end stretches to 88x88.
The network cannot tell "small mouth, upscaled" from "big mouth". FiLM tells it:
a small MLP reads the true face size (and optionally head yaw) of each frame and
outputs, for every channel c of a stage, a scale gamma_c and a shift beta_c:

    out[n, c, h, w] = x[n, c, h, w] * (1 + dgamma[n, c]) + beta[n, c]

The MLP's last layer starts at exactly zero, so dgamma = beta = 0 and
out == x bit for bit (x * 1.0 + 0.0 == x in floating point). Training moves it.
(FiLM: Perez et al., https://arxiv.org/abs/1709.07871.)

Size signal: our face detector keeps 4 key points (right eye, left eye, nose
tip, mouth centre), not mouth corners. So the size we feed is a face scale in
raw-video pixels, e.g. eye-to-mouth distance; any per-frame scalar works.
"""

from typing import Optional, Sequence

import torch
from torch import Tensor, nn

STAGE_CHANNELS = (64, 128, 256, 512)  # ResNet layer1..layer4 (A4..A7)
REFERENCE_PX = 64.0                   # size that maps to 0 after the log


def size_condition(face_px: Tensor, yaw_deg: Optional[Tensor] = None,
                   reference_px: float = REFERENCE_PX) -> Tensor:
    """Per-frame condition vector [..., 2]: log(size / reference), yaw / 90 (0 if unknown).

    face_px  [...] face scale in raw pixels (> 0), e.g. eye-to-mouth distance
    yaw_deg  [...] head turn in degrees, or None
    """
    size = torch.log(face_px.clamp_min(1.0) / reference_px)
    yaw = torch.zeros_like(size) if yaw_deg is None else yaw_deg / 90.0
    return torch.stack([size, yaw], dim=-1)


class StageFiLM(nn.Module):
    """cond [N, cond_dim] -> scale/shift for one stage; x [N, C, H, W] -> same shape."""

    def __init__(self, channels: int, cond_dim: int = 2, hidden: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(cond_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2 * channels))
        nn.init.zeros_(self.mlp[2].weight)  # switched off: dgamma = beta = 0
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        dgamma, beta = self.mlp(cond).chunk(2, dim=-1)     # [N, C] each
        return x * (1 + dgamma[:, :, None, None]) + beta[:, :, None, None]


class FiLMConditioner(nn.Module):
    """One StageFiLM after each of the 4 ResNet stages (A4..A7)."""

    def __init__(self, channels: Sequence[int] = STAGE_CHANNELS, cond_dim: int = 2,
                 hidden: int = 32):
        super().__init__()
        self.stages = nn.ModuleList(StageFiLM(c, cond_dim, hidden) for c in channels)

    def forward(self, stage: int, x: Tensor, cond: Tensor) -> Tensor:
        return self.stages[stage](x, cond)
