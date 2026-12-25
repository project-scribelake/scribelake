"""Shapes and behaviour of the small building blocks (no weights needed)."""

import pytest
import torch

from scribelake_music.model.blocks import ConvBlock, SpecAugmentation


def test_conv_block_avg_pool_halves_time_and_freq():
    block = ConvBlock(1, 64).eval()
    out = block(torch.randn(2, 1, 100, 64), pool_size=(2, 2), pool_type="avg")
    assert out.shape == (2, 64, 50, 32)


def test_conv_block_pool_1x1_keeps_size():
    block = ConvBlock(8, 16).eval()
    assert block(torch.randn(1, 8, 31, 2), pool_size=(1, 1)).shape == (1, 16, 31, 2)


def test_pooling_modes():
    torch.manual_seed(0)
    block = ConvBlock(4, 8).eval()
    x = torch.randn(1, 4, 20, 16)
    with torch.no_grad():
        avg = block(x, pool_type="avg")
        mx = block(x, pool_type="max")
        both = block(x, pool_type="avg+max")
    assert avg.shape == mx.shape == both.shape == (1, 8, 10, 8)
    assert torch.allclose(both, avg + mx)
    assert (mx >= avg - 1e-6).all()  # the max of a window is never below its mean
    with pytest.raises(ValueError):
        block(x, pool_type="median")


def test_conv_block_has_no_conv_bias_and_reference_names():
    keys = set(ConvBlock(1, 64).state_dict())
    assert keys == {
        "conv1.weight", "conv2.weight",
        "bn1.weight", "bn1.bias", "bn1.running_mean", "bn1.running_var", "bn1.num_batches_tracked",
        "bn2.weight", "bn2.bias", "bn2.running_mean", "bn2.running_var", "bn2.num_batches_tracked",
    }


def test_spec_augment_only_in_training_and_has_no_weights():
    aug = SpecAugmentation()
    assert len(aug.state_dict()) == 0
    x = torch.randn(4, 1, 1001, 64) + 10  # +10 so no value is 0 by chance
    aug.eval()
    assert torch.equal(aug(x), x)
    aug.train()
    torch.manual_seed(0)
    y = aug(x)
    assert y.shape == x.shape
    assert (y == 0).any()  # some stripes were blanked
    assert not (x == 0).any()  # the input itself was not changed
    # Every value is either untouched or zero.
    assert ((y == x) | (y == 0)).all()
