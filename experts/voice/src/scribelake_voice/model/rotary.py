"""Rotary positions (RoPE): tell attention how far apart two frames are, by rotating vectors.

Whisper adds an "address" to each audio frame, and only ever saw addresses up to
30 s. Here queries and keys are rotated instead, by an angle that grows with the
frame number. A query-key score then depends only on the difference of the two
angles, so on the distance between the frames, and "0.2 s ago" looks the same at
second 5 and at second 85. This is a published method (Su et al., RoFormer), used
here so one encoder can read audio of any length.
"""

from typing import Tuple

import torch
from torch import Tensor


def rotary_angles(
    positions: Tensor, head_dim: int, mix: float = 1.0, base: float = 10000.0
) -> Tuple[Tensor, Tensor]:
    """Return (cos, sin) of the rotation angles, each [..., 1, time, head_dim / 2].

    positions holds the frame numbers, [time] or [batch, time]. They are passed in
    rather than counted here, so frames can be dropped and the kept ones still
    have their original times. The 1 in the shape stands for the heads, which all
    share the same angles.

    Every pair of numbers in a head turns at its own speed, from 1 radian per frame
    down to almost 1/base, so both short and long distances can be told apart. mix
    multiplies all angles: 0 = no rotation, 1 = full rotary positions.
    """
    assert head_dim % 2 == 0
    # Always float32: under autocast's 16 bits, frame 4500 and its neighbours
    # would round to the same number.
    with torch.autocast(positions.device.type, enabled=False):
        pair = torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device)
        speeds = base ** (-pair / head_dim)
        angles = positions.float()[..., None, :, None] * speeds * mix
        return angles.cos(), angles.sin()


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate x [batch, heads, time, head_dim] by the angles from rotary_angles.

    Number i of the first half and number i of the second half form one 2-D point.
    Turning it does not change its length, only where it points. cos and sin are
    float32, so 16-bit x is rotated in float32 and only the result is rounded back
    to x's dtype. A zero angle (cos 1, sin 0) returns exactly x.
    """
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1).to(x.dtype)


def ramp_mix(step: int, max_steps: int, ramp: float) -> float:
    """How much rotary to use at this training step, from 0 (none) to 1 (full).

    The pretrained weights expect the old addresses, so the switch is gradual: a
    straight line from 0 up to 1 over the first `ramp` share of max_steps, then 1.
    ramp = 0 is a hard swap. It depends on nothing but the step, so a resumed run
    gets the same values as one that never stopped.
    """
    if not 0 <= ramp <= 1:
        raise ValueError(f"ramp is a share of the training steps, from 0 to 1, not {ramp}")
    ramp_steps = round(ramp * max_steps)
    return 1.0 if step >= ramp_steps else step / ramp_steps
