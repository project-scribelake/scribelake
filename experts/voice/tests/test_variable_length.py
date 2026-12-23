"""Variable-length encoder: off = identical to OpenAI, on = any input length."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scribelake_voice.model.mel import N_SAMPLES, log_mel_spectrogram, pad_or_trim
from scribelake_voice.model.whisper import load_whisper

WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "weights" / "base.en.pt"
pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="base.en weights not downloaded")


@pytest.fixture(scope="module")
def encoder():
    return load_whisper(WEIGHTS).encoder


def tone_mel(seconds, hz=300.0):
    t = np.arange(int(seconds * 16000)) / 16000
    return log_mel_spectrogram((0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32))[None]


def test_off_by_default_and_rejects_other_lengths(encoder):
    assert encoder.variable_length is False
    with pytest.raises(AssertionError):
        encoder(tone_mel(5))


def test_flag_is_not_in_state_dict(encoder):
    assert not any("variable" in k for k in encoder.state_dict())


@torch.no_grad()
def test_exactly_30s_is_identical_with_flag_on_or_off(encoder):
    mel = log_mel_spectrogram(pad_or_trim(np.sin(np.arange(N_SAMPLES) / 20).astype(np.float32) * 0.3, N_SAMPLES))[None]
    off = encoder(mel)
    encoder.variable_length = True
    try:
        on = encoder(mel)
    finally:
        encoder.variable_length = False
    assert torch.equal(off, on)


@torch.no_grad()
@pytest.mark.parametrize("seconds", [2, 7, 30, 45, 60])
def test_any_length_gives_one_vector_per_20ms(encoder, seconds):
    encoder.variable_length = True
    try:
        mel = tone_mel(seconds)
        out = encoder(mel)
    finally:
        encoder.variable_length = False
    assert out.shape == (1, (mel.shape[-1] + 1) // 2, 512)
    assert torch.isfinite(out).all()
