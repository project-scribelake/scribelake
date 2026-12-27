"""Block 2, the SPLITTER: pull the talking out of a piece of music.

What "separation" means, simply
-------------------------------
A recording where someone talks over a song is one single wave: the voice and
the music are added together. A *separation* model listens to that mixed wave
and guesses the two waves it was made of. We get back two tracks:

    vocals : the voice (the speaker, or a singer)
    music  : everything else (drums, bass, guitars, synths, ...)

Why we need it
--------------
Block 3, the song matcher, recognises a song by its "fingerprint": a pattern
of the strongest notes over time. Speech on top adds its own strong patterns,
so the fingerprint no longer looks like the song and the match fails. If we
remove the voice first, the matcher gets (almost) clean music. That is why the
splitter only runs where the detector (block 1) answered "both".

Which model
-----------
Demucs "htdemucs" (Hybrid Transformer Demucs v4), by Meta, MIT licence.
We do NOT train it, we only use the released weights.
    code:    https://github.com/adefossez/demucs   (pip package `demucs`, MIT)
    weights: https://huggingface.co/adefossez/HTDemucs  file 955717e8.safetensors
             (84 MB, safetensors format, so loading it cannot run hidden code)
Demucs splits audio into 4 parts: drums, bass, other, vocals. We keep "vocals"
and add the other three together to get "music".

Install with `pip install -e ".[split]"`. The weights are downloaded once into
`experts/music/data/demucs/` (git-ignored, never committed).

Sample rates and channels
-------------------------
Our whole music expert works with mono audio at 32 000 samples per second
(SAMPLE_RATE in model/mel.py). Demucs was trained on stereo music at 44 100.
So `split()` does, in order:
    1. 32 kHz -> 44.1 kHz (resample)       4. drop back to mono (average L and R)
    2. mono -> stereo (copy into L and R)  5. 44.1 kHz -> 32 kHz
    3. run Demucs                          6. cut / pad to the input length

Usage
-----
    splitter = Splitter()                        # nothing is loaded yet
    parts = splitter.split(audio)                # audio: mono float32, 32 kHz
    parts.vocals, parts.music                    # same length as audio
    pieces = splitter.split_segments(audio, [(12.0, 40.0), (65.5, 80.0)])
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly

from .model.mel import SAMPLE_RATE

DEFAULT_MODEL = "htdemucs"
DEMUCS_RATE = 44100  # what htdemucs was trained on
# experts/music/data/demucs: git-ignored, like all other weights.
DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "data" / "demucs"
VOCALS = "vocals"

# A separator takes stereo audio [2, n] at its own rate and returns
# (vocals [2, n], music [2, n]). The real one wraps Demucs; tests pass a fake.
Separator = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


@dataclass
class SplitResult:
    """The two parts of one piece of audio. Both mono float32 at 32 kHz."""

    vocals: np.ndarray
    music: np.ndarray


@dataclass
class SegmentSplit:
    """The split of one (start, end) piece, with its times in seconds."""

    start: float
    end: float
    vocals: np.ndarray
    music: np.ndarray


def resample(audio: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    """Change the sample rate along the last axis (scipy's polyphase filter).

    32000 -> 44100 is the exact ratio 441 / 320, so no rounding drift.
    """
    if rate_in == rate_out:
        return audio
    g = gcd(rate_in, rate_out)
    return resample_poly(audio, rate_out // g, rate_in // g, axis=-1)


def _fit_length(audio: np.ndarray, n: int) -> np.ndarray:
    """Cut or zero-pad the last axis to exactly n samples."""
    if audio.shape[-1] >= n:
        return audio[..., :n]
    pad = [(0, 0)] * (audio.ndim - 1) + [(0, n - audio.shape[-1])]
    return np.pad(audio, pad)


def _demucs_repo(name: str) -> str:
    from demucs.hf import DEFAULT_NAMESPACE, hf_repo_name

    return f"{DEFAULT_NAMESPACE}/{hf_repo_name(name)}"


def _fetch(repo_id: str, filename: str, cache_dir: Path, local_only: bool) -> str:
    """Path of a weight file in our cache; downloads it once if allowed."""
    from huggingface_hub import hf_hub_download

    try:  # use the cached copy without touching the network
        return hf_hub_download(repo_id, filename, cache_dir=str(cache_dir), local_files_only=True)
    except Exception:
        if local_only:
            raise
    return hf_hub_download(repo_id, filename, cache_dir=str(cache_dir))


def weights_available(name: str = DEFAULT_MODEL, cache_dir: Path = DEFAULT_CACHE) -> bool:
    """True if the `demucs` package is installed and the weights are already cached."""
    try:
        import yaml

        repo_id = _demucs_repo(name)
        with open(_fetch(repo_id, f"{name}.yaml", cache_dir, local_only=True)) as f:
            sigs = yaml.safe_load(f)["models"]
        for sig in sigs:
            _fetch(repo_id, f"{sig}.safetensors", cache_dir, local_only=True)
        return True
    except Exception:
        return False


def load_demucs(name: str = DEFAULT_MODEL, cache_dir: Path = DEFAULT_CACHE,
                local_only: bool = False):
    """The pretrained Demucs model ("bag of models"), in eval mode, on the CPU.

    Same as demucs.pretrained.get_model, but the files go to OUR cache folder
    instead of the user's home folder, and we refuse any file that would build
    a class from outside the demucs package.
    """
    import yaml
    from demucs.apply import BagOfModels
    from demucs.hf import load_safetensors_model
    from safetensors import safe_open

    repo_id = _demucs_repo(name)
    with open(_fetch(repo_id, f"{name}.yaml", cache_dir, local_only)) as f:
        bag = yaml.safe_load(f)
    models = []
    for sig in bag["models"]:
        path = _fetch(repo_id, f"{sig}.safetensors", cache_dir, local_only)
        with safe_open(path, framework="pt") as file:
            klass = file.metadata()["klass"]
        if not klass.startswith("demucs."):
            raise ValueError(f"{path}: unexpected model class {klass!r}")
        models.append(load_safetensors_model(path))
    model = BagOfModels(models, bag.get("weights"), bag.get("segment"))
    return model.eval()


class DemucsSeparator:
    """Runs Demucs on stereo audio at 44.1 kHz. The model loads on first use.

    Long audio: Demucs itself cuts the input into windows of `segment` seconds
    (7.8 s for htdemucs), with `overlap` between them, and blends the windows
    back together. So the model never sees more than one window at a time.
    `shifts=0` turns off Demucs's random time shifts, so the same input always
    gives the same output (no seed needed).
    """

    def __init__(self, name: str = DEFAULT_MODEL, device: str = "cpu",
                 segment: Optional[float] = None, overlap: float = 0.25,
                 cache_dir: Path = DEFAULT_CACHE, local_only: bool = False):
        self.name, self.device, self.segment, self.overlap = name, device, segment, overlap
        self.cache_dir, self.local_only = Path(cache_dir), local_only
        self._model = None
        self.samplerate = DEMUCS_RATE

    @property
    def model(self):
        if self._model is None:
            self._model = load_demucs(self.name, self.cache_dir, self.local_only)
            self.samplerate = self._model.samplerate
        return self._model

    def __call__(self, stereo: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        import torch
        from demucs.apply import apply_model

        model = self.model
        wav = torch.from_numpy(np.ascontiguousarray(stereo, dtype=np.float32))
        # Same loudness normalisation as the demucs command line tool.
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std()
        std = std if std > 1e-8 else torch.tensor(1.0)
        wav = (wav - mean) / std
        with torch.no_grad():
            sources = apply_model(model, wav[None], shifts=0, split=True,
                                  overlap=self.overlap, segment=self.segment,
                                  device=self.device, progress=False)[0]
        sources = sources * std + mean
        k = model.sources.index(VOCALS)
        vocals = sources[k]
        music = sources.sum(0) - vocals  # drums + bass + other
        return vocals.cpu().numpy(), music.cpu().numpy()


class Splitter:
    """Separates mono 32 kHz audio into `vocals` and `music`.

    `separator` and `native_rate` exist so tests can plug in a fake model; leave
    them out to use Demucs. Very long audio is handled in blocks of `block_s`
    seconds that overlap by `block_overlap_s` and are cross-faded, so memory
    stays bounded (Demucs keeps a full copy of all 4 parts for what it is given:
    about 100 MB per minute).
    """

    def __init__(self, separator: Optional[Separator] = None,
                 native_rate: Optional[int] = None, device: str = "cpu",
                 model_name: str = DEFAULT_MODEL, segment: Optional[float] = None,
                 overlap: float = 0.25, cache_dir: Path = DEFAULT_CACHE,
                 local_only: bool = False, block_s: float = 300.0,
                 block_overlap_s: float = 2.0):
        if separator is None:
            separator = DemucsSeparator(model_name, device, segment, overlap, cache_dir, local_only)
            native_rate = native_rate or DEMUCS_RATE
        if native_rate is None:
            raise ValueError("native_rate is needed with a custom separator")
        if not 0 <= block_overlap_s < block_s:
            raise ValueError("need 0 <= block_overlap_s < block_s")
        self.separator, self.native_rate = separator, native_rate
        self.block = int(block_s * SAMPLE_RATE)
        self.fade = int(block_overlap_s * SAMPLE_RATE)

    def _split_once(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(audio)
        x = resample(audio.astype(np.float64), SAMPLE_RATE, self.native_rate)
        stereo = np.stack([x, x]).astype(np.float32)
        vocals, music = self.separator(stereo)
        out = []
        for part in (vocals, music):
            mono = np.asarray(part, dtype=np.float64).mean(0)
            out.append(_fit_length(resample(mono, self.native_rate, SAMPLE_RATE), n)
                       .astype(np.float32))
        return out[0], out[1]

    def split(self, audio: np.ndarray) -> SplitResult:
        """Split mono float audio at 32 kHz. Output has exactly the input length."""
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError(f"expected mono audio [samples], got shape {audio.shape}")
        n = len(audio)
        if n == 0:
            return SplitResult(np.zeros(0, np.float32), np.zeros(0, np.float32))
        if n <= self.block:
            return SplitResult(*self._split_once(audio))
        # Long audio: overlapping blocks, joined with a linear cross-fade.
        vocals, music = np.zeros(n, np.float32), np.zeros(n, np.float32)
        step = self.block - self.fade
        start = 0
        while True:
            end = min(start + self.block, n)
            v, m = self._split_once(audio[start:end])
            w = np.ones(end - start, np.float32)
            if start > 0 and self.fade:
                w[:self.fade] = np.linspace(0, 1, self.fade + 2, dtype=np.float32)[1:-1]
            if end < n and self.fade:
                w[-self.fade:] = np.linspace(1, 0, self.fade + 2, dtype=np.float32)[1:-1]
            vocals[start:end] += w * v
            music[start:end] += w * m
            if end == n:
                break
            start += step
        return SplitResult(vocals, music)

    def split_segments(self, audio: np.ndarray,
                       segments: Sequence[Tuple[float, float]]) -> List[SegmentSplit]:
        """Split only the given (start_s, end_s) pieces; one result per piece.

        Times are clipped to the audio. A piece that is empty after clipping, or
        has end <= start, is an error (it means a bug upstream).
        """
        audio = np.asarray(audio, dtype=np.float32)
        duration = len(audio) / SAMPLE_RATE
        results = []
        for start, end in segments:
            start, end = max(0.0, float(start)), min(duration, float(end))
            a, b = int(round(start * SAMPLE_RATE)), int(round(end * SAMPLE_RATE))
            if b <= a:
                raise ValueError(f"empty segment ({start}, {end}) for {duration:.2f} s of audio")
            part = self.split(audio[a:b])
            results.append(SegmentSplit(start, end, part.vocals, part.music))
        return results
