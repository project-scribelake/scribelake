"""Block 2, the splitter.

Fast tests use a FAKE separator, so they check only our plumbing (resampling,
mono/stereo, lengths, segment cutting, long-audio blocks) without weights.
The real test runs Demucs on music + speech and is skipped if the `split`
extra or the cached weights are missing.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from scribelake_music.splitter import (DEMUCS_RATE, SAMPLE_RATE, Splitter, resample,
                                       weights_available)

SR = SAMPLE_RATE
ROOT = Path(__file__).resolve().parents[1]
SPEECH = ROOT.parent / "voice" / "data" / "samples" / "speech.wav"


class FakeSeparator:
    """Pretends 30 % of the sound is voice and 70 % is music. Records its inputs."""

    def __init__(self):
        self.calls = []

    def __call__(self, stereo):
        self.calls.append(stereo.copy())
        return 0.3 * stereo, 0.7 * stereo


def sine(seconds, freq=440.0):
    t = np.arange(int(seconds * SR)) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def fake_splitter(**kw):
    fake = FakeSeparator()
    return Splitter(separator=fake, native_rate=DEMUCS_RATE, **kw), fake


# --- plumbing, with the fake separator -------------------------------------

def test_separator_gets_stereo_at_its_own_rate():
    s, fake = fake_splitter()
    s.split(sine(2.0))
    (stereo,) = fake.calls
    assert stereo.shape == (2, 2 * DEMUCS_RATE)  # 32000 -> 44100 is exact: 441 / 320
    assert stereo.dtype == np.float32
    np.testing.assert_array_equal(stereo[0], stereo[1])  # mono copied to both sides


@pytest.mark.parametrize("n", [1, 17, 31999, 32000, 32001, 3 * SR + 123])
def test_output_has_input_length_and_is_mono_float32(n):
    s, _ = fake_splitter()
    r = s.split(np.random.default_rng(0).standard_normal(n).astype(np.float32))
    for part in (r.vocals, r.music):
        assert part.shape == (n,) and part.dtype == np.float32


def test_round_trip_keeps_the_signal():
    """Up- then down-sampling must give back the same tone (away from the edges)."""
    s, _ = fake_splitter()
    x = sine(2.0, 1000.0)
    r = s.split(x)
    mid = slice(SR // 10, -SR // 10)
    np.testing.assert_allclose(r.vocals[mid], 0.3 * x[mid], atol=2e-3)
    np.testing.assert_allclose(r.music[mid], 0.7 * x[mid], atol=2e-3)
    np.testing.assert_allclose((r.vocals + r.music)[mid], x[mid], atol=2e-3)


def test_resample_lengths():
    assert resample(np.zeros(SR), SR, DEMUCS_RATE).shape == (DEMUCS_RATE,)
    assert resample(np.zeros((2, DEMUCS_RATE)), DEMUCS_RATE, SR).shape == (2, SR)
    x = np.ones(10)
    assert resample(x, SR, SR) is x


def test_rejects_stereo_input_and_handles_empty():
    s, fake = fake_splitter()
    with pytest.raises(ValueError):
        s.split(np.zeros((2, 100), np.float32))
    r = s.split(np.zeros(0, np.float32))
    assert r.vocals.shape == r.music.shape == (0,) and not fake.calls


def test_custom_separator_needs_a_rate():
    with pytest.raises(ValueError):
        Splitter(separator=FakeSeparator())


def test_long_audio_is_split_in_cross_faded_blocks():
    s, fake = fake_splitter(block_s=1.0, block_overlap_s=0.25)
    x = sine(3.3, 300.0)
    r = s.split(x)
    assert len(fake.calls) == 5  # starts at 0, .75, 1.5, 2.25, 3.0 s
    assert all(c.shape[1] <= DEMUCS_RATE for c in fake.calls)
    assert r.music.shape == x.shape
    # The fades add up to 1, so the joined result equals one big split.
    mid = slice(SR // 10, -SR // 10)
    np.testing.assert_allclose(r.music[mid], 0.7 * x[mid], atol=3e-3)


def test_split_segments_cuts_the_right_pieces():
    s, fake = fake_splitter()
    audio = np.zeros(5 * SR, np.float32)
    audio[SR:2 * SR] = 1.0  # a marker between 1 s and 2 s
    out = s.split_segments(audio, [(1.0, 2.0), (3.0, 3.5), (4.5, 99.0)])
    assert [(o.start, o.end) for o in out] == [(1.0, 2.0), (3.0, 3.5), (4.5, 5.0)]
    assert [len(o.music) for o in out] == [SR, SR // 2, SR // 2]
    assert out[0].music[SR // 10:-SR // 10].mean() == pytest.approx(0.7, abs=1e-2)
    assert np.abs(out[1].music).max() < 1e-6
    assert len(fake.calls) == 3


@pytest.mark.parametrize("bad", [[(2.0, 1.0)], [(1.0, 1.0)], [(6.0, 7.0)]])
def test_split_segments_rejects_empty_pieces(bad):
    s, _ = fake_splitter()
    with pytest.raises(ValueError):
        s.split_segments(np.zeros(5 * SR, np.float32), bad)


# --- the real Demucs --------------------------------------------------------

needs_demucs = pytest.mark.skipif(not weights_available(),
                                  reason="demucs extra or cached htdemucs weights missing")


def synth_music(seconds, seed=0):
    """Notes with harmonics on a bass line, plus kick and noise hits, 120 bpm."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    notes = [110.0, 146.8, 164.8, 196.0, 220.0, 261.6]
    beat = 0.5
    for i in range(int(seconds / beat)):
        a = int(i * beat * SR)
        b = min(n, a + int(beat * SR))
        tt = t[a:b] - t[a]
        f = notes[rng.integers(len(notes))]
        out[a:b] += np.exp(-3 * tt) * sum(0.3 / k * np.sin(2 * np.pi * f * k * tt)
                                          for k in range(1, 6))
        out[a:b] += 0.5 * np.exp(-40 * tt) * np.sin(2 * np.pi * 60 * tt)  # kick
        if i % 2:
            out[a:b] += 0.2 * np.exp(-60 * tt) * rng.standard_normal(b - a)  # snare
    return out


def snr_db(ref, est):
    return 10 * np.log10(np.sum(ref ** 2) / np.sum((ref - est) ** 2))


def peak_ram_mb():
    """Peak memory of this process (Windows only, else None)."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    pmc = PMC(cb=ctypes.sizeof(PMC))
    psapi, kernel32 = ctypes.WinDLL("psapi"), ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.PeakWorkingSetSize / 1e6


@needs_demucs
@pytest.mark.skipif(not SPEECH.exists(), reason="voice sample speech.wav missing")
def test_demucs_removes_speech_from_music():
    speech, rate = sf.read(SPEECH, dtype="float64")
    speech = resample(speech, rate, SR)
    music = synth_music(10.0)
    voice = np.zeros_like(music)
    voice[:len(speech)] = speech[:len(music)]  # about 7 s of talking, then quiet
    music *= 0.1 / music.std()
    voice *= 0.1 / voice[:len(speech)].std()  # speech as loud as the music
    mix = (music + voice).astype(np.float32)

    splitter = Splitter(local_only=True)
    splitter.split(mix[:SR])  # loads the model, not timed
    t0 = time.perf_counter()
    r = splitter.split(mix)
    seconds = time.perf_counter() - t0

    music_gain = snr_db(music, r.music) - snr_db(music, mix)
    voice_gain = snr_db(voice, r.vocals) - snr_db(voice, mix)
    print(f"\nmusic SNR  mix {snr_db(music, mix):6.2f} dB -> split {snr_db(music, r.music):6.2f} dB"
          f"  (+{music_gain:.2f})")
    print(f"vocals SNR mix {snr_db(voice, mix):6.2f} dB -> split {snr_db(voice, r.vocals):6.2f} dB"
          f"  (+{voice_gain:.2f})")
    print(f"CPU: {seconds:.1f} s per 10 s of audio, peak RAM {peak_ram_mb()} MB")

    assert r.music.shape == r.vocals.shape == mix.shape
    assert music_gain > 3.0
    assert voice_gain > 3.0
    # Same input, same output: no random shifts.
    np.testing.assert_array_equal(splitter.split(mix[:2 * SR]).music,
                                  splitter.split(mix[:2 * SR]).music)
