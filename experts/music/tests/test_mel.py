from pathlib import Path

import librosa
import numpy as np
import pytest
import torch
from torchlibrosa.stft import LogmelFilterBank, Spectrogram

from scribelake_music.model import mel as m

CKPT = Path(__file__).resolve().parents[1] / "data" / "weights" / "Cnn14_mAP=0.431.pth"


def _sine(seconds=1, freq=440.0):
    t = np.arange(int(seconds * m.SAMPLE_RATE)) / m.SAMPLE_RATE
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _noise(seconds=1):
    return (np.random.default_rng(0).standard_normal(int(seconds * m.SAMPLE_RATE)) * 0.1).astype(np.float32)


def _reference(x):
    """The original PANNs frontend (torchlibrosa), same settings as Cnn14."""
    spec = Spectrogram(n_fft=m.N_FFT, hop_length=m.HOP_LENGTH, win_length=m.WINDOW_SIZE, window="hann",
                       center=True, pad_mode="reflect", freeze_parameters=True)
    logmel = LogmelFilterBank(sr=m.SAMPLE_RATE, n_fft=m.N_FFT, n_mels=m.N_MELS, fmin=m.FMIN, fmax=m.FMAX,
                              ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True)
    with torch.no_grad():
        return logmel(spec(torch.from_numpy(x)[None]))


def test_mel_filters_match_librosa():
    ours = m.mel_filters()
    theirs = torch.from_numpy(
        librosa.filters.mel(sr=m.SAMPLE_RATE, n_fft=m.N_FFT, n_mels=m.N_MELS, fmin=m.FMIN, fmax=m.FMAX).T
    )
    assert ours.shape == (513, 64) and ours.dtype == torch.float32
    diff = (ours - theirs).abs().max().item()
    print("mel filter max diff", diff)
    assert diff < 1e-7


def test_stft_filters_match_torchlibrosa():
    ref = Spectrogram(n_fft=m.N_FFT, hop_length=m.HOP_LENGTH, win_length=m.WINDOW_SIZE, window="hann",
                      center=True, pad_mode="reflect", freeze_parameters=True).stft
    real, imag = m.stft_filters()
    d = max((real - ref.conv_real.weight).abs().max().item(), (imag - ref.conv_imag.weight).abs().max().item())
    print("stft filter max diff", d)
    assert d < 1e-6


@pytest.mark.parametrize("make", [_sine, _noise])
def test_log_mel_matches_torchlibrosa(make):
    x = make(1)
    ours = m.log_mel_spectrogram(x)
    theirs = _reference(x)
    assert ours.shape == theirs.shape == (1, 1, 101, 64)
    diff = (ours - theirs).abs().max().item()
    print(make.__name__, "log-mel max diff (dB)", diff)
    assert diff < 1e-3


@pytest.mark.parametrize("seconds,frames", [(1, 101), (10, 1001)])
def test_shapes(seconds, frames):
    x = torch.from_numpy(_noise(seconds))
    out = m.LogMelFrontend()(torch.stack([x, x]))
    assert out.shape == (2, 1, frames, 64)


def test_state_dict_keys_match_checkpoint_names():
    sd = m.LogMelFrontend().state_dict()
    assert {k: tuple(v.shape) for k, v in sd.items()} == {
        "spectrogram_extractor.stft.conv_real.weight": (513, 1, 1024),
        "spectrogram_extractor.stft.conv_imag.weight": (513, 1, 1024),
        "logmel_extractor.melW": (513, 64),
    }
    assert not any(p.requires_grad for p in m.LogMelFrontend().parameters())


@pytest.mark.skipif(not CKPT.exists(), reason="run scripts/download_weights.py first")
def test_frontend_matches_checkpoint_weights():
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)["model"]
    front = m.LogMelFrontend()
    ours = front.state_dict()
    for k in ours:
        diff = (ours[k] - sd[k]).abs().max().item()
        print(k, "max diff vs checkpoint", diff)
        assert diff < 1e-6
    front.load_state_dict({k: sd[k] for k in ours}, strict=True)
