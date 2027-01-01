"""Visibility: a per-frame score q in [0, 1] ("how readable is this mouth?").

    front-end features [B, T, 512] -> LayerNorm -> Linear 512->64 -> SiLU -> Linear 64->1
    q = sigmoid(logit)                                        [B, T]

Uses:
  1. Inside the encoder: an additive attention bias on KEYS, per Conformer block i,
         scores[..., j] += gate_i * log(q_j)
     so frames with low q are looked at less. gate_i starts at exactly 0, so the
     bias is exactly 0 and the encoder output is unchanged (0 * finite = 0).
  2. As an output: per-frame lips trust for the records and the fusion model.

Training signal is free with synthetic damage: we know how much of the mouth we
covered / how small we made it (regression or BCE on q).
"""

import torch
from torch import Tensor, nn

Q_MIN = 1e-4  # keeps log(q) finite


class VisibilityHead(nn.Module):
    """[B, T, in_dim] -> q [B, T] in (0, 1); plus one gate per encoder block."""

    def __init__(self, in_dim: int = 512, hidden: int = 64, num_blocks: int = 12,
                 init_logit: float = 4.0):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[3].weight)
        nn.init.constant_(self.net[3].bias, init_logit)   # starts at q ~ 0.982 ("visible")
        self.gates = nn.Parameter(torch.zeros(num_blocks))  # switched off

    def forward(self, features: Tensor) -> Tensor:
        return torch.sigmoid(self.net(features).squeeze(-1))

    def key_bias(self, q: Tensor, block: int) -> Tensor:
        """Additive bias [B, 1, 1, T] for block `block` (0 at init)."""
        bias = self.gates[block] * torch.log(q.clamp_min(Q_MIN))
        return bias[:, None, None, :]
