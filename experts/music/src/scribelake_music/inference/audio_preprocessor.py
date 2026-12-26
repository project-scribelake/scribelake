"""Any audio or video file -> the 10 s windows the model was trained on.

The same steps as in training (train/mix.py), in the same order:

  1. decode to float32,
  2. average the channels,
  3. resample to 32 kHz with scipy's resample_poly.

There is no loudness normalisation, on purpose. Training had none, and the level
is information: very quiet music is one of the things the model learned to hear.
The log-mel step is not here either. It is part of the network.

Everything is streamed, so memory does not grow with the length of a recording.
Resampling in pieces gives exactly the same samples as doing it all at once.
"""

from __future__ import annotations

import itertools
import logging
import math
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Tuple, Union

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ..model.cnn14 import DOWNSAMPLE
from ..model.mel import HOP_LENGTH, SAMPLE_RATE

WINDOW = 10 * SAMPLE_RATE  # samples per window: the length used for training and for the thresholds
STEP = DOWNSAMPLE * HOP_LENGTH  # samples per decision of the network: 10,240 = 320 ms
STEPS = (WINDOW // HOP_LENGTH + 1) // DOWNSAMPLE  # decisions per window: 31, for 9.92 of the 10 s
BLOCK_SECONDS = 10  # how much of a file is read at a time

log = logging.getLogger(__name__)


class AudioError(ValueError):
    """The file cannot be used as audio. The message says why."""


# --------------------------------------------------------------------- decoding

def decode(path: Union[str, Path]) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (sample rate, float32 [samples, channels]) until the end of the file.

    soundfile reads the formats whose length it knows for certain (WAV, FLAC, AIFF,
    ...). It can stop in the middle of two others without any error: an MP3 often
    does not say how long it is, so soundfile guesses, and an OGG can be several
    recordings one after the other (saved radio streams are), of which soundfile
    reads the first. So those, files of unknown length and everything soundfile
    does not know go to ffmpeg.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    try:
        file = sf.SoundFile(str(path))
    except (sf.LibsndfileError, TypeError) as e:  # TypeError: a .raw file, which does not say what it holds
        reason = str(e)
    else:
        if file.format not in ("MP3", "OGG") and file.frames < 2**62:
            return _with_soundfile(file, path)
        file.close()
        reason = f"soundfile cannot tell for certain how long this {file.format} file is."
    if shutil.which("ffmpeg") is None:
        raise AudioError(f"{path}: {reason} This file needs the program ffmpeg, which is not on the PATH")
    return _with_ffmpeg(path)


def _with_soundfile(file: sf.SoundFile, path: Path) -> Iterator[Tuple[int, np.ndarray]]:
    with file:
        try:
            while len(block := file.read(BLOCK_SECONDS * file.samplerate, dtype="float32", always_2d=True)):
                yield file.samplerate, block
        except sf.LibsndfileError as e:
            raise AudioError(f"{path} is damaged: {e}") from e


def _with_ffmpeg(path: Path) -> Iterator[Tuple[int, np.ndarray]]:
    """The first audio track, decoded only.

    Mixing to mono and resampling stay in our code, so that every format is
    prepared like the training data. ffmpeg's own "-ac 1" makes stereo 3 dB louder
    than the average of its channels.
    """
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", f"file:{path}", "-map", "0:a:0",
               # In a video the sound can start later than the picture. This fills such
               # gaps with silence, so that our times are times in the video.
               "-af", "aresample=async=1:first_pts=0",
               "-c:a", "pcm_f32be", "-f", "au", "-",  # AU: a small header with the rate and the channels
               # The picture goes nowhere and is not decoded. But if ffmpeg did not use it,
               # the clock of an MPEG-TS video would start with the sound.
               "-map", "0:a:0", "-map", "0:v?", "-c", "copy", "-f", "null", "-"]
    with tempfile.TemporaryFile() as messages:  # not a pipe: a full one would block ffmpeg
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=messages)

        def said() -> str:
            messages.seek(0)
            return messages.read().decode(errors="replace").strip()

        try:
            header = process.stdout.read(24)
            if len(header) == 24:
                _, offset, _, _, rate, channels = struct.unpack(">4s5I", header)
                process.stdout.read(offset - 24)
                while data := process.stdout.read(BLOCK_SECONDS * rate * channels * 4):
                    whole = len(data) // (4 * channels) * channels  # a killed ffmpeg can stop inside a sample
                    yield rate, np.frombuffer(data, ">f4", count=whole).reshape(-1, channels).astype(np.float32)
            if process.wait():
                text = said() or "ffmpeg stopped without saying why"
                why = "it has no audio track" if "matches no streams" in text else text.splitlines()[-1]
                raise AudioError(f"{path} cannot be decoded: {why}")
            if text := said():
                log.warning("%s was decoded, but ffmpeg reported: %s", path, text.splitlines()[0])
        finally:
            process.kill()
            process.stdout.close()
            process.wait()


# ----------------------------------------------------------------- mono, 32 kHz

def resample(blocks: Iterable[np.ndarray], rate: int) -> Iterator[np.ndarray]:
    """Resample a stream to 32 kHz: the same samples as resample_poly for the whole recording at once."""
    common = math.gcd(rate, SAMPLE_RATE)
    up, down = SAMPLE_RATE // common, rate // common
    if up == down:
        yield from blocks
        return
    # The filter looks 10 * max(up, down) / up samples to each side, so that much is
    # kept or awaited. Samples before and after only coincide at multiples of `down`,
    # so that is where the pieces are cut.
    reach = down * math.ceil((10 * max(up, down) / up + 1) / down)
    held, start, done = np.empty(0, np.float32), 0, 0  # `held` begins at sample `start`; finished up to `done`
    for block in itertools.chain(blocks, [None]):
        if block is None:  # the end: nothing more to wait for
            yield resample_poly(held, up, down)[(done - start) * up // down:]
            return
        held = np.concatenate([held, block])
        ready = (start + len(held) - reach) // down * down
        if ready > done:
            piece = resample_poly(held[:ready + reach - start], up, down)
            yield piece[(done - start) * up // down:(ready - start) * up // down]
            done, keep = ready, max(0, ready - reach)
            held, start = held[keep - start:], keep


def load_32k(path: Union[str, Path]) -> Iterator[np.ndarray]:
    """The whole file as a stream of mono float32 pieces at 32 kHz."""
    blocks = decode(path)
    first = next(blocks, None)
    if first is None:
        raise AudioError(f"{path} contains no audio")

    def mono() -> Iterator[np.ndarray]:
        for _, block in itertools.chain([first], blocks):
            if not np.isfinite(block).all():
                # The scores would become nan, which looks like "no music".
                raise AudioError(f"{path} contains samples that are not numbers (nan or infinity)")
            yield block.mean(axis=1)

    yield from resample(mono(), first[0])


# --------------------------------------------------------------------- windows

@dataclass(frozen=True)
class Window:
    """Audio for one run of the model, and the part of the recording it decides about.

    All positions are samples at 32 kHz, counted from the start of the recording.
    """

    start: int  # where the audio begins
    audio: np.ndarray  # float32 [320000]
    fill_from: int  # this window decides about fill_from to fill_to
    fill_to: int

    def decisions(self) -> Tuple[np.ndarray, np.ndarray]:
        """(which of the 31 decisions to use, their n + 1 borders).

        Decision k is about the 320 ms from start + k * 320 ms. It counts if its
        middle lies in the part to fill. The outer ones are stretched to the ends of
        that part, so there is no gap, no overlap and no sliver.
        """
        middles = self.start + STEP * (np.arange(STEPS) + 0.5)
        use = np.flatnonzero((middles > self.fill_from) & (middles < self.fill_to))
        if not len(use):  # a part shorter than one decision: take the nearest
            use = np.array([np.abs(middles - (self.fill_from + self.fill_to) / 2).argmin()])
        borders = np.append(self.start + STEP * use, self.fill_to)
        borders[0] = self.fill_from
        return use, borders


def windows(pieces: Iterable[np.ndarray]) -> Iterator[Window]:
    """Cut a stream of 32 kHz audio into windows. Every sample is heard, none is made up.

    A new window starts every 31 decisions (9.92 s), so all decisions lie on one
    320 ms grid. The last window ends exactly where the recording ends: it reaches
    back into audio that was already decided, and only fills in what is missing.
    Only a recording shorter than 10 s has to be made longer. It is mirrored, as
    the network's own spectrogram does at its edges. Silence would be easier, but
    the model never heard silence start in the middle of a clip: on 1 s validation
    clips that cost 8 points of music F1, and mirroring none.
    """
    audio, start, filled = np.empty(0, np.float32), 0, 0  # `audio` begins at sample `start`
    for piece in pieces:
        audio = np.concatenate([audio, piece])
        while start + len(audio) > filled + WINDOW:  # more than one window left, so this is not the last
            audio, start = audio[filled - start:], filled
            yield Window(start, audio[:WINDOW], start, start + STEPS * STEP)
            filled = start + STEPS * STEP
    end = start + len(audio)
    if end >= WINDOW:
        yield Window(end - WINDOW, audio[-WINDOW:], filled, end)
    elif end:
        yield Window(0, np.pad(audio, (0, WINDOW - end), mode="reflect"), 0, end)
