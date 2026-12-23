import numpy as np
import pytest
import soundfile as sf

from scribelake_voice.audio import SAMPLE_RATE, load_audio


def write_tone(path, seconds=2.0, rate=44100, channels=2, freq=440.0):
    t = np.arange(int(seconds * rate)) / rate
    tone = 0.5 * np.sin(2 * np.pi * freq * t)
    data = np.stack([tone] * channels, axis=1) if channels > 1 else tone
    sf.write(path, data, rate)


def test_resamples_to_16k_mono_with_right_length(tmp_path):
    f = tmp_path / "tone.wav"
    write_tone(f, seconds=2.0, rate=44100, channels=2)
    audio = load_audio(f)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert abs(len(audio) - 2 * SAMPLE_RATE) <= 64


def test_upsamples_8k_input(tmp_path):
    f = tmp_path / "phone.wav"
    write_tone(f, seconds=1.0, rate=8000, channels=1)
    audio = load_audio(f)
    assert abs(len(audio) - SAMPLE_RATE) <= 64


def test_values_are_in_range_and_not_silent(tmp_path):
    f = tmp_path / "tone.wav"
    write_tone(f)
    audio = load_audio(f)
    assert np.abs(audio).max() <= 1.0
    assert np.abs(audio).max() > 0.3  # 0.5 amplitude tone survives


def test_tone_frequency_is_preserved(tmp_path):
    f = tmp_path / "tone.wav"
    write_tone(f, seconds=2.0, rate=44100, freq=440.0)
    audio = load_audio(f)
    spectrum = np.abs(np.fft.rfft(audio))
    peak_hz = np.argmax(spectrum) * SAMPLE_RATE / len(audio)
    assert abs(peak_hz - 440.0) < 2.0


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "nope.wav")


def test_non_audio_file_raises(tmp_path):
    f = tmp_path / "junk.wav"
    f.write_bytes(b"not audio at all")
    with pytest.raises(RuntimeError):
        load_audio(f)
