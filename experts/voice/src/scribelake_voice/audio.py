"""Audio loading: any video or audio file -> 16 kHz mono float32 waveform.

Whisper expects 16 kHz mono input, so every file is converted first with
ffmpeg (resampled with a low-pass filter, stereo mixed down to one channel).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE, from_start: bool = False) -> np.ndarray:
    """Decode `path` to a mono float32 array in [-1, 1] at `sample_rate`.

    Works for audio files and for video files (the audio track is used).
    from_start=True: second 0 is the start of the video. In some videos the sound starts
    later than the picture, or has a gap; that time is then filled with silence. Without
    it (as in OpenAI's program) the gap is dropped, and everything after it is too early.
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
        *(["-af", "aresample=async=1:first_pts=0"] if from_start else []),
        "-ac", "1",               # mono
        "-ar", str(sample_rate),  # resample
        "-f", "s16le",            # raw 16-bit little-endian samples on stdout
        "pipe:1",
    ]
    # In .ts and .mpg files time only starts at the picture if ffmpeg uses the picture too: copy it to nowhere.
    picture = ["-map", "0:V?", "-map", "0:a:0", "-c", "copy", "-f", "null", "-"]
    try:
        result = subprocess.run(cmd + picture if from_start else cmd, capture_output=True)
        if from_start and result.returncode != 0:  # a damaged or missing picture must not cost us the sound
            result = subprocess.run(cmd, capture_output=True)
    except FileNotFoundError as e:
        raise RuntimeError("ffmpeg was not found on PATH") from e
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to decode {path}: {result.stderr.decode(errors='replace').strip()}")

    samples = np.frombuffer(result.stdout, dtype=np.int16)
    if samples.size == 0:
        raise RuntimeError(f"no audio found in {path}")
    return samples.astype(np.float32) / 32768.0
