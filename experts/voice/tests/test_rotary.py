"""Rotary positions on their own: the rotation, its number formats, and the gradual switch."""

import math

import pytest
import torch

from scribelake_voice.model.rotary import ramp_mix, rotary_angles, rotate

HEAD_DIM = 64  # base.en: 512 numbers / 8 heads
FRAME_90S = 4500  # one frame per 20 ms


def random_heads(time, dtype=torch.float32, seed=0):
    x = torch.randn(2, 8, time, HEAD_DIM, generator=torch.Generator().manual_seed(seed))
    return x.to(dtype)


def scores(q, k, q_at, k_at, mix=1.0):
    """q·k for every pair of frames, after rotating each to its own position."""
    q = rotate(q, *rotary_angles(q_at, HEAD_DIM, mix))
    k = rotate(k, *rotary_angles(k_at, HEAD_DIM, mix))
    return q @ k.transpose(-1, -2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_mix_zero_is_exactly_the_input(dtype):
    x = random_heads(50, dtype)
    y = rotate(x, *rotary_angles(torch.arange(50) + FRAME_90S, HEAD_DIM, mix=0.0))
    assert y.dtype == dtype and torch.equal(y, x)


def test_hand_computed_case():
    # 4 numbers = pairs (1, 3) and (2, 4), at speeds 1 and 1/100. Frame 1 with mix
    # pi/2 turns the first pair by a quarter circle and the second by pi/200.
    cos, sin = rotary_angles(torch.tensor([0, 1]), head_dim=4, mix=math.pi / 2)
    assert cos.shape == sin.shape == (1, 2, 2)
    x = torch.tensor([1.0, 2.0, 3.0, 4.0]).expand(1, 1, 2, 4)
    y = rotate(x, cos, sin)[0, 0]
    assert torch.equal(y[0], x[0, 0, 0])  # frame 0 never turns
    assert torch.allclose(y[1], torch.tensor([-3.0, 1.936924, 1.0, 4.030921]), atol=1e-5)


@pytest.mark.parametrize("shift", [1, 1000, FRAME_90S])
def test_same_shift_for_all_frames_leaves_scores_unchanged(shift):
    q, k, at = random_heads(100, seed=1), random_heads(100, seed=2), torch.arange(100)
    before, after = scores(q, k, at, at), scores(q, k, at + shift, at + shift)
    # An angle is frame x speed, rounded to float32: off by at most angle x 2^-24, and
    # no angle exceeds the frame number. A score uses two such angles, and turning a
    # pair by d moves the score by at most d x |q| x |k|. 1e-6 covers the sums
    # themselves. At 90 s this allows 0.00055, about as much as 1/2000 of a frame.
    allowed = 2 * (shift + 100) * 2**-24 + 1e-6
    size = q.norm(dim=-1)[..., :, None] * k.norm(dim=-1)[..., None, :]
    worst = ((after - before).abs() / size).max().item()
    print(f"shift {shift}: worst relative change {worst:.2e}, allowed {allowed:.2e}")
    assert worst < allowed


def test_scores_do_depend_on_distance():
    """Moving only the keys must change the scores, or the test above proves nothing."""
    q, k, at = random_heads(20, seed=1), random_heads(20, seed=2), torch.arange(20)
    assert (scores(q, k, at, at + 1) - scores(q, k, at, at)).abs().max() > 1.0


def test_length_of_vectors_is_preserved():
    x = random_heads(100)
    for mix in (0.3, 1.0):
        y = rotate(x, *rotary_angles(torch.arange(100) + FRAME_90S, HEAD_DIM, mix))
        assert not torch.allclose(x, y, atol=0.1)
        assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), rtol=1e-5)


def test_kept_frames_keep_their_original_times():
    """Dropping frames gives the same rotation as dropping them after rotating all."""
    x, kept = random_heads(100), torch.tensor([0, 7, 8, 99])
    all_frames = rotate(x, *rotary_angles(torch.arange(100), HEAD_DIM))
    assert torch.equal(rotate(x[:, :, kept], *rotary_angles(kept, HEAD_DIM)), all_frames[:, :, kept])
    # Each clip of a batch may keep different frames.
    per_clip = torch.tensor([[0, 7, 8, 99], [1, 2, 3, 50]])
    x2 = torch.stack([x[0][:, per_clip[0]], x[1][:, per_clip[1]]])
    y2 = rotate(x2, *rotary_angles(per_clip, HEAD_DIM))
    assert torch.equal(y2[0], all_frames[0][:, per_clip[0]])
    assert torch.equal(y2[1], all_frames[1][:, per_clip[1]])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_16_bit_input_is_rotated_in_float32(dtype):
    x, at = random_heads(50, dtype), torch.arange(50) + FRAME_90S
    cos, sin = rotary_angles(at, HEAD_DIM)
    with torch.autocast("cpu", dtype=dtype):
        cos_ac, sin_ac = rotary_angles(at, HEAD_DIM)
        y = rotate(x, cos_ac, sin_ac)
    assert cos_ac.dtype == sin_ac.dtype == torch.float32
    assert torch.equal(cos_ac, cos) and torch.equal(sin_ac, sin)
    assert y.dtype == dtype
    assert torch.equal(y, rotate(x.float(), cos, sin).to(dtype))  # rounded once, at the end


def test_ramp_rises_then_stays_at_one():
    values = [ramp_mix(step, max_steps=1000, ramp=0.3) for step in range(1100)]
    assert values[0] == 0.0
    assert values[150] == pytest.approx(0.5)
    assert values[299] < 1.0 and values[300] == 1.0  # the end of the ramp
    assert values[999] == 1.0 and values[1099] == 1.0  # the last step, and past it
    steps = [b - a for a, b in zip(values[:300], values[1:301])]
    assert max(steps) == pytest.approx(min(steps)) == pytest.approx(1 / 300)


def test_ramp_zero_is_a_hard_swap():
    assert [ramp_mix(step, 1000, ramp=0) for step in (0, 1, 999)] == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("ramp", [-0.1, 30])
def test_ramp_must_be_a_share(ramp):
    with pytest.raises(ValueError, match="share"):
        ramp_mix(0, 1000, ramp)
