import numpy as np
import soundfile as sf
import torch
import whisper.audio as ref

from scribelake_voice.audio import load_audio
from scribelake_voice.model import mel as m


def _tones(seconds=5):
    t = np.arange(seconds * m.SAMPLE_RATE) / m.SAMPLE_RATE
    x = sum(np.sin(2 * np.pi * f * t) * a for f, a in [(220, 0.5), (880, 0.3), (3000, 0.1)])
    return x.astype(np.float32)


def _noise(seconds=5):
    return np.random.default_rng(0).standard_normal(seconds * m.SAMPLE_RATE).astype(np.float32) * 0.1


def test_mel_filters_match_reference():
    ours = m.mel_filters(80)
    theirs = ref.mel_filters("cpu", 80)
    assert ours.shape == (80, 201) and ours.dtype == torch.float32
    diff = (ours - theirs).abs().max().item()
    print("filter max diff", diff)
    assert torch.allclose(ours, theirs, atol=1e-6)


def test_log_mel_matches_reference():
    for x in (_tones(), _noise()):
        ours = m.log_mel_spectrogram(x)
        theirs = ref.log_mel_spectrogram(x)
        diff = (ours - theirs).abs().max().item()
        print("mel max diff", diff)
        assert ours.shape == theirs.shape
        assert diff < 1e-4


def test_pad_or_trim():
    assert m.log_mel_spectrogram(m.pad_or_trim(_tones(5))).shape == (80, m.N_FRAMES)
    assert m.log_mel_spectrogram(m.pad_or_trim(_tones(40))).shape == (80, m.N_FRAMES)
    assert m.pad_or_trim(np.zeros(10, np.float32)).shape == (m.N_SAMPLES,)
    assert m.pad_or_trim(torch.zeros(m.N_SAMPLES + 5)).shape == (m.N_SAMPLES,)
    assert isinstance(m.pad_or_trim(torch.zeros(3)), torch.Tensor)
    assert isinstance(m.pad_or_trim(np.zeros(3)), np.ndarray)


def test_with_load_audio(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, _tones(2), m.SAMPLE_RATE)
    audio = load_audio(p)
    out = m.log_mel_spectrogram(m.pad_or_trim(audio))
    assert out.shape == (80, m.N_FRAMES)
    assert torch.isfinite(out).all()
