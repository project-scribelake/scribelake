"""Audio loading: any video or audio file -> 16 kHz mono float32 waveform.

Whisper expects 16 kHz mono input, so every file is converted first with
ffmpeg (resampled with a low-pass filter, stereo mixed down to one channel).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode `path` to a mono float32 array in [-1, 1] at `sample_rate`.

    Works for audio files and for video files (the audio track is used).
    Raises FileNotFoundError if the file is missing and RuntimeError if
    ffmpeg cannot decode it or the file has no audio.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"audio/video file not found: {path}")

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-i", str(path),
        "-vn",                    # ignore video
        "-ac", "1",               # mono
        "-ar", str(sample_rate),  # resample
        "-f", "s16le",            # raw 16-bit little-endian samples on stdout
        "-",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, check=True)
    except FileNotFoundError as e:
        raise RuntimeError("ffmpeg was not found on PATH") from e
    except subprocess.CalledProcessError as e:
        message = e.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode {path}: {message}") from e

    samples = np.frombuffer(result.stdout, dtype=np.int16)
    if samples.size == 0:
        raise RuntimeError(f"no audio found in {path}")
    return samples.astype(np.float32) / 32768.0
