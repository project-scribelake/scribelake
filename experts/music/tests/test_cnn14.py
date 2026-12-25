"""Our CNN14 (random weights): output shapes, parameter count, weight names."""

import pytest
import torch

from scribelake_music.model.cnn14 import (
    Cnn14, Cnn14DecisionLevelMax, count_parameters, interpolate, pad_framewise_output,
)

SR = 32000
# Settings of the released PANNs checkpoints.
REF_KWARGS = dict(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64,
                  fmin=50, fmax=14000, classes_num=527)


@pytest.fixture(scope="module")
def tagger():
    return Cnn14().eval()


@pytest.fixture(scope="module")
def framewise():
    return Cnn14DecisionLevelMax().eval()


@pytest.mark.parametrize("seconds,frames", [(1, 101), (10, 1001)])
def test_tagger_shapes(tagger, seconds, frames):
    with torch.no_grad():
        out = tagger(torch.randn(2, seconds * SR) * 0.1)
    assert set(out) == {"clipwise_output", "embedding"}
    assert out["clipwise_output"].shape == (2, 527)
    assert out["embedding"].shape == (2, 2048)
    assert ((out["clipwise_output"] >= 0) & (out["clipwise_output"] <= 1)).all()


@pytest.mark.parametrize("seconds,frames", [(1, 101), (10, 1001)])
def test_framewise_shapes(framewise, seconds, frames):
    with torch.no_grad():
        out = framewise(torch.randn(2, seconds * SR) * 0.1)
    assert set(out) == {"framewise_output", "clipwise_output", "embedding"}
    assert out["framewise_output"].shape == (2, frames, 527)
    assert out["clipwise_output"].shape == (2, 527)
    assert out["embedding"].shape == (2, 2048)
    # Clip score is the max over time of the frame scores.
    assert torch.allclose(out["clipwise_output"], out["framewise_output"].max(dim=1).values)


def test_interpolate_and_pad():
    x = torch.arange(6.0).reshape(1, 3, 2)  # 3 steps, 2 classes
    up = interpolate(x, 4)
    assert up.shape == (1, 12, 2)
    assert torch.equal(up[0, :4], x[0, :1].repeat(4, 1))
    padded = pad_framewise_output(up, 15)
    assert padded.shape == (1, 15, 2)
    assert torch.equal(padded[0, 12:], x[0, -1:].repeat(3, 1))


def test_parameter_counts(tagger, framewise):
    # Both versions have the same layers, so the same number of weights.
    assert count_parameters(tagger) == count_parameters(framewise) == 81_837_071
    # Frontend (STFT filters + mel matrix) is frozen, the rest is trainable.
    # The trainable part is the paper's "80.7 M parameters" for CNN14.
    frontend = 2 * 513 * 1024 + 513 * 64
    assert count_parameters(tagger, trainable_only=True) == 81_837_071 - frontend == 80_753_615


def test_training_mode_runs_specaugment_and_dropout(tagger):
    model = Cnn14().train()
    out = model(torch.randn(2, SR) * 0.1)
    out["clipwise_output"].sum().backward()
    assert model.conv_block1.conv1.weight.grad is not None
    assert model.spectrogram_extractor.stft.conv_real.weight.grad is None  # frozen


def _reference_models():
    models = pytest.importorskip("panns_inference.models")
    return models.Cnn14(**REF_KWARGS), models.Cnn14_DecisionLevelMax(**REF_KWARGS)


def test_state_dict_names_and_shapes_match_reference(tagger, framewise):
    ref_tagger, ref_framewise = _reference_models()
    for ours, ref in [(tagger, ref_tagger), (framewise, ref_framewise)]:
        a, b = ours.state_dict(), ref.state_dict()
        assert list(a) == list(b)
        for k in a:
            assert a[k].shape == b[k].shape, k
        assert count_parameters(ours) == count_parameters(ref)
