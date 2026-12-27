import subprocess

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


@pytest.mark.parametrize("kind", ["mp4", "ts"])  # .ts files count time in their own way
def test_from_start_keeps_the_time_before_the_sound(kind, tmp_path):
    """A video whose sound starts 2 s after its picture."""
    tone, video = tmp_path / "tone.wav", tmp_path / f"late.{kind}"
    write_tone(tone, seconds=3.0, rate=16000, channels=1)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=25:d=5", "-itsoffset", "2",
                    "-i", str(tone), "-c:v", "mpeg4", "-c:a", "aac", str(video)], check=True)
    audio = load_audio(video, from_start=True)
    assert abs(len(audio) - 5 * SAMPLE_RATE) < 0.1 * SAMPLE_RATE
    assert np.abs(audio[: int(1.9 * SAMPLE_RATE)]).max() < 0.01 and np.abs(audio[int(2.1 * SAMPLE_RATE) :]).max() > 0.3
    assert abs(len(load_audio(video)) - 3 * SAMPLE_RATE) < 0.2 * SAMPLE_RATE  # the default, as before
    assert np.array_equal(load_audio(tone, from_start=True), load_audio(tone))  # nothing to fill: the same samples


def test_from_start_keeps_a_gap_in_the_sound(tmp_path):
    video = tmp_path / "gap.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=4:r=16000", "-af", "aselect='not(between(t,1,3))'",
                    "-c:a", "flac", str(video)], check=True)
    audio = load_audio(video, from_start=True)
    assert abs(len(audio) - 4 * SAMPLE_RATE) < 0.1 * SAMPLE_RATE and len(load_audio(video)) < 2.2 * SAMPLE_RATE
    assert np.abs(audio[int(1.2 * SAMPLE_RATE) : int(2.8 * SAMPLE_RATE)]).max() < 0.01


def test_from_start_reads_the_sound_when_the_picture_is_unusable(tmp_path):
    """A recording cut out of a longer one: no full picture comes any more, so ffmpeg cannot use the picture."""
    whole, cut = tmp_path / "whole.ts", tmp_path / "cut.ts"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:r=25:d=9", "-f", "lavfi", "-i", "sine=d=9",
                    "-c:v", "mpeg2video", "-g", "1000", "-c:a", "aac", str(whole)], check=True)
    data = whole.read_bytes()
    cut.write_bytes(data[len(data) // 188 // 3 * 188 :])  # .ts files are made of packets of 188 bytes
    audio = load_audio(cut, from_start=True)
    assert len(audio) > 4 * SAMPLE_RATE and abs(len(audio) - len(load_audio(cut))) < 0.1 * SAMPLE_RATE
