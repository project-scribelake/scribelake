"""End-to-end parity: our full Whisper vs OpenAI's, with the real base.en weights."""

from pathlib import Path

import numpy as np
import pytest
import torch
import whisper as ref_whisper

from scribelake_voice.model.mel import N_SAMPLES, log_mel_spectrogram, pad_or_trim
from scribelake_voice.model.whisper import load_whisper

WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "weights" / "base.en.pt"

pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="base.en weights not downloaded")


@pytest.fixture(scope="module")
def models():
    ours = load_whisper(WEIGHTS)
    ref = ref_whisper.load_model("base.en", device="cpu", download_root=str(WEIGHTS.parent))
    return ours, ref


def test_strict_load_and_parameter_count(models):
    ours, _ = models
    assert sum(p.numel() for p in ours.parameters()) == 71_825_408


def test_state_dicts_are_identical(models):
    ours, ref = models
    a, b = ours.state_dict(), ref.state_dict()
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_end_to_end_logits_match_on_audio(models):
    ours, ref = models
    t = np.arange(5 * 16000) / 16000
    audio = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    mel = log_mel_spectrogram(pad_or_trim(audio, N_SAMPLES))[None]
    tokens = torch.tensor([[50257, 50362, 464, 2068]])  # sot, notimestamps, "The", " quick"
    with torch.no_grad():
        out_ours = ours(mel, tokens)
        out_ref = ref(mel, tokens)
    assert out_ours.shape == (1, 4, 51864)
    assert (out_ours - out_ref).abs().max() < 1e-3
    assert torch.equal(out_ours.argmax(-1), out_ref.argmax(-1))
