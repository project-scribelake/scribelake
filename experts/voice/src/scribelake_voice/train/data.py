"""Training data: LibriSpeech reading, noise/music mixing and batch building.

Why mix noise and music into clean speech?
    Whisper's own training audio came from the internet and was fairly varied,
    but we want it to be *better* when music or noise plays under the voice.
    Since we know exactly what was said in clean LibriSpeech, we can add
    background sound ourselves and keep the correct text as the answer.

Why an "SNR"?
    SNR (signal-to-noise ratio, in dB) says how loud the speech is compared to
    the background. 20 dB = background is very quiet, 0 dB = equally loud,
    -5 dB = background louder than the voice. Setting it exactly (rather than
    "add some noise") lets us train on, and later test on, a known difficulty.

Why no padding inside a batch in `variable` mode?
    Whisper normally pads every clip to 30 s with silence. Our encoder can take
    any length, so in variable mode all examples in one batch share one length
    and are built from whole utterances glued together. The model never sees
    fake silence and we do not waste compute on it.

Everything here is deterministic given a seed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
N_SAMPLES_30S = 30 * SAMPLE_RATE
AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3")
Span = Tuple[int, int]  # a stretch of audio: (first sample, sample after the last one)
# When gluing utterances to an exact length, leave a rest shorter than this silent.
# Only a handful of recordings are short enough to fill it, so the same few phrases
# would end thousands of clips and the model could learn to invent them.
MIN_FILL_SAMPLES = int(2.5 * SAMPLE_RATE)


# --------------------------------------------------------------------------
# LibriSpeech
# --------------------------------------------------------------------------
class LibriSpeech:
    """Reads the standard LibriSpeech layout: root/speaker/chapter/*.trans.txt.

    Each line of a .trans.txt is "UTTERANCE-ID TEXT IN CAPITALS"; the audio is
    root/speaker/chapter/UTTERANCE-ID.flac. Targets are lowercased.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"LibriSpeech folder not found: {self.root}")
        self.paths: List[Path] = []
        self.texts: List[str] = []
        for trans in sorted(self.root.glob("*/*/*.trans.txt")):
            for line in trans.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                uid, text = line.split(" ", 1)
                audio = trans.parent / f"{uid}.flac"
                if audio.is_file():
                    self.paths.append(audio)
                    self.texts.append(text.strip().lower())
        if not self.paths:
            raise FileNotFoundError(f"no LibriSpeech utterances found under {self.root}")
        self.lengths = self._load_lengths()

    def _load_lengths(self) -> np.ndarray:
        """Length in samples of every utterance (cached in root/_lengths.json)."""
        cache = self.root / "_lengths.json"
        if cache.is_file():
            data = json.loads(cache.read_text())
            if len(data) == len(self.paths):
                return np.asarray(data, dtype=np.int64)
        lengths = [sf.info(str(p)).frames for p in self.paths]
        try:
            cache.write_text(json.dumps(lengths))
        except OSError:
            pass
        return np.asarray(lengths, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.paths)

    def audio(self, i: int) -> np.ndarray:
        wave, sr = sf.read(str(self.paths[i]), dtype="float32", always_2d=False)
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        assert sr == SAMPLE_RATE, f"expected 16 kHz LibriSpeech, got {sr}"
        return wave.astype(np.float32)

    def item(self, i: int) -> Tuple[np.ndarray, str]:
        return self.audio(i), self.texts[i]


# --------------------------------------------------------------------------
# Mixing
# --------------------------------------------------------------------------
def _power(x: np.ndarray) -> float:
    return float(np.mean(x.astype(np.float64) ** 2))


def scale_noise(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Return `noise` scaled so that power(speech) / power(noise) = snr_db.

    Power based: SNR = 10 * log10(P_speech / P_noise). We solve for the noise
    gain g: P_noise * g^2 = P_speech / 10^(snr/10).
    """
    p_s, p_n = _power(speech), _power(noise)
    if p_n < 1e-20 or p_s < 1e-20:
        return np.zeros_like(speech, dtype=np.float32)
    gain = np.sqrt(p_s / (10.0 ** (snr_db / 10.0)) / p_n)
    return (noise[: len(speech)] * gain).astype(np.float32)


def mix_noise(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """speech + noise scaled to exactly `snr_db`, float32, clipped to [-1, 1].

    `noise` must be at least as long as `speech`. (Clipping can only change the
    SNR when the result would exceed full scale, which is rare at these levels.)
    """
    out = speech.astype(np.float32) + scale_noise(speech, noise, snr_db)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


# Loudness of clips without speech, in dB below full scale (0 = as loud as a file can be).
# LibriSpeech speech is around -24, real music files are mostly between -22 and -10.
BACKGROUND_DB = (-40.0, -10.0)


def set_level(wave: np.ndarray, level_db: float) -> np.ndarray:
    """Scale to an average loudness in dB below full scale.

    For clips without speech, where "louder or quieter than the speech" means nothing.
    """
    power = _power(wave)
    if power < 1e-20:  # a silent stretch stays silent
        return np.zeros_like(wave, dtype=np.float32)
    return np.clip(wave * np.sqrt(10.0 ** (level_db / 10.0) / power), -1, 1).astype(np.float32)


def random_span(n: int, rng: np.random.Generator) -> Span:
    """A random part of a clip of n samples, 20% to 100% of its length."""
    length = max(1, int(n * rng.uniform(0.2, 1.0)))
    start = int(rng.integers(0, n - length + 1))
    return start, start + length


# --------------------------------------------------------------------------
# Synthetic noise (no downloads needed)
# --------------------------------------------------------------------------
def _colored_noise(n: int, rng: np.random.Generator, exponent: float) -> np.ndarray:
    """Noise whose power falls as 1/f^exponent (0 = white, 1 = pink, 2 = brown)."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1] if len(freqs) > 1 else 1.0  # avoid divide by zero at DC
    spec *= freqs ** (-exponent / 2.0)  # amplitude ~ f^(-exponent/2) -> power ~ f^-exponent
    out = np.fft.irfft(spec, n)
    return (out / (np.abs(out).max() + 1e-9)).astype(np.float32)


def synthetic_music(n: int, rng: np.random.Generator) -> np.ndarray:
    """A crude stand-in for music: chords of harmonic tones that change every ~0.5-1.5 s.

    Only so the pipeline works with no downloads. Real music (--music-dir) is
    far richer and should be used for real training.
    """
    out = np.zeros(n, dtype=np.float64)
    pos = 0
    while pos < n:
        seg = min(int(rng.uniform(0.5, 1.5) * SAMPLE_RATE), n - pos)
        t = np.arange(seg) / SAMPLE_RATE
        root = 110.0 * 2 ** (rng.integers(0, 24) / 12.0)
        chord = np.zeros(seg)
        for interval in rng.choice([0, 3, 4, 5, 7, 9, 12], size=3, replace=False):
            f = root * 2 ** (interval / 12.0)
            for h, amp in ((1, 1.0), (2, 0.5), (3, 0.25)):
                chord += amp * np.sin(2 * np.pi * f * h * t)
        env = np.minimum(1.0, np.minimum(t * 40, (t[-1] - t) * 20 + 1e-3)) if seg > 1 else 1.0
        out[pos : pos + seg] = chord * env
        pos += seg
    return (out / (np.abs(out).max() + 1e-9)).astype(np.float32)


def babble(n: int, rng: np.random.Generator, dataset: LibriSpeech, voices: int = 5) -> np.ndarray:
    """Background chatter: several other utterances played on top of each other."""
    mix = np.zeros(n, dtype=np.float64)
    for _ in range(voices):
        pieces, total = [], 0
        while total < n:
            w = dataset.audio(int(rng.integers(len(dataset))))
            pieces.append(w)
            total += len(w)
        track = np.concatenate(pieces)[:n]
        mix += track / (np.sqrt(_power(track)) + 1e-9)
    return (mix / (np.abs(mix).max() + 1e-9)).astype(np.float32)


NOISE_KINDS = ("white", "pink", "brown", "babble")


def synthetic_noise(kind: str, n: int, rng: np.random.Generator,
                    dataset: Optional[LibriSpeech] = None) -> np.ndarray:
    """One of: white, pink, brown, babble (babble needs a LibriSpeech dataset)."""
    if kind == "white":
        return _colored_noise(n, rng, 0.0)
    if kind == "pink":
        return _colored_noise(n, rng, 1.0)
    if kind == "brown":
        return _colored_noise(n, rng, 2.0)
    if kind == "babble":
        if dataset is None:
            raise ValueError("babble noise needs a dataset to take voices from")
        return babble(n, rng, dataset)
    raise ValueError(f"unknown noise kind: {kind}")


# --------------------------------------------------------------------------
# Noise / music from folders of files
# --------------------------------------------------------------------------
class SoundFolder:
    """A folder of wav/flac/ogg/mp3 files; gives a random crop of any length.

    If the file is shorter than requested it is looped. Non-16 kHz files are
    resampled with plain linear interpolation (fine for background sound).
    """

    def __init__(self, folder: str | Path):
        self.files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in AUDIO_EXTS)
        if not self.files:
            raise FileNotFoundError(f"no audio files (wav/flac/ogg/mp3) in {folder}")

    def crop(self, n: int, rng: np.random.Generator) -> np.ndarray:
        path = self.files[int(rng.integers(len(self.files)))]
        wave, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wave = wave.mean(axis=1)
        if sr != SAMPLE_RATE:
            new_len = int(len(wave) * SAMPLE_RATE / sr)
            wave = np.interp(np.linspace(0, len(wave) - 1, new_len), np.arange(len(wave)), wave)
        if len(wave) < 2:
            wave = np.zeros(2, dtype=np.float32)
        if len(wave) < n:  # loop
            wave = np.tile(wave, int(np.ceil(n / len(wave))))
        start = int(rng.integers(0, len(wave) - n + 1))
        return wave[start : start + n].astype(np.float32)


@dataclass
class NoiseSources:
    """Everything that can be mixed under speech."""

    dataset: Optional[LibriSpeech] = None   # for babble
    noise_dir: Optional[SoundFolder] = None
    music_dir: Optional[SoundFolder] = None

    def noise(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if self.noise_dir is not None and rng.random() < 0.7:
            return self.noise_dir.crop(n, rng)
        kinds = NOISE_KINDS if self.dataset is not None else NOISE_KINDS[:3]
        return synthetic_noise(str(rng.choice(kinds)), n, rng, self.dataset)

    def music(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if self.music_dir is not None:
            return self.music_dir.crop(n, rng)
        return synthetic_music(n, rng)


# --------------------------------------------------------------------------
# Batch builder
# --------------------------------------------------------------------------
@dataclass
class BatchConfig:
    batch_size: int = 8
    p_clean: float = 0.2     # chance an example gets no background at all
    p_noise: float = 0.5     # otherwise: chance of adding noise
    p_music: float = 0.5     # otherwise: chance of adding music (can combine with noise)
    snr_range: Tuple[float, float] = (-5.0, 20.0)
    length_mode: str = "fixed30"            # "fixed30" or "variable"
    length_range: Tuple[float, float] = (2.0, 60.0)  # seconds, variable mode only
    partial_background: bool = False  # background under a random part of the clip, not all of it
    p_background_only: float = 0.0    # chance of a clip without speech (half music, half noise)


@dataclass
class Batch:
    audio: np.ndarray        # [batch, samples] float32
    texts: List[str]
    kinds: List[str]         # what was mixed in, per example (for debugging)
    # Where each sound is, per example. Padding is none of the three.
    speech: List[List[Span]] = field(default_factory=list)
    music: List[List[Span]] = field(default_factory=list)
    noise: List[List[Span]] = field(default_factory=list)


class BatchBuilder:
    """Builds training batches. `build(step)` is a pure function of (seed, step)."""

    def __init__(self, dataset: LibriSpeech, cfg: BatchConfig, sources: Optional[NoiseSources] = None,
                 seed: int = 0):
        self.ds, self.cfg, self.seed = dataset, cfg, seed
        self.sources = sources or NoiseSources(dataset=dataset)
        if self.sources.dataset is None:
            self.sources.dataset = dataset
        if cfg.length_mode not in ("fixed30", "variable"):
            raise ValueError("length_mode must be 'fixed30' or 'variable'")

    # -- speech ------------------------------------------------------------
    def _concat_to_length(
        self, target: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, str, List[Tuple[int, int, int]]]:
        """Glue whole utterances into exactly `target` samples, with joined text.

        We never cut an utterance (the text would no longer match). Utterances
        are added while they fit; the leftover (at most a few seconds, see
        MIN_FILL_SAMPLES) becomes pauses between utterances, so no padding is
        needed at the end.

        The third result says where each utterance was placed:
        (dataset index, start sample, length in samples).
        """
        lengths = self.ds.lengths
        target = max(target, int(lengths.min()))
        chosen: List[int] = []
        used = 0
        for _ in range(200):
            room = target - used
            fits = np.flatnonzero(lengths <= room)
            if len(fits) == 0:
                break
            # random candidates among those that fit; prefer longer ones to leave little leftover
            cand = rng.choice(fits, size=min(8, len(fits)), replace=False)
            pick = int(cand[np.argmax(lengths[cand])]) if rng.random() < 0.5 else int(cand[0])
            chosen.append(pick)
            used += int(lengths[pick])
            if target - used < MIN_FILL_SAMPLES:
                break
        waves = [self.ds.audio(i) for i in chosen]
        leftover = target - sum(len(w) for w in waves)
        # spread the leftover samples as silent gaps between utterances (and a tail if only one)
        n_gaps = max(len(waves) - 1, 1)
        gaps = [leftover // n_gaps] * n_gaps
        gaps[-1] += leftover - sum(gaps)
        parts: List[np.ndarray] = []
        placed: List[Tuple[int, int, int]] = []
        for k, w in enumerate(waves):
            placed.append((chosen[k], sum(len(p) for p in parts), len(w)))
            parts.append(w)
            if k < len(gaps):
                parts.append(np.zeros(gaps[k], dtype=np.float32))
        audio = np.concatenate(parts)
        assert len(audio) == target
        return audio, " ".join(self.ds.texts[i] for i in chosen), placed

    def _speech(
        self, rng: np.random.Generator, target: Optional[int]
    ) -> Tuple[np.ndarray, str, List[Tuple[int, int, int]]]:
        if target is None:  # fixed30: one utterance, trimmed/padded to 30 s later
            ok = np.flatnonzero(self.ds.lengths <= N_SAMPLES_30S)  # never cut an utterance
            i = int(ok[int(rng.integers(len(ok)))])
            audio, text = self.ds.item(i)
            return audio, text, [(i, 0, len(audio))]
        return self._concat_to_length(target, rng)

    # -- background --------------------------------------------------------
    def add_background(
        self, speech: np.ndarray, rng: np.random.Generator, extra_rng: Optional[np.random.Generator] = None
    ) -> Tuple[np.ndarray, str, Dict[str, Span]]:
        """-> (mixed audio, what was added, where each added sound is).

        With partial_background the mix is made as always, and then each sound is kept
        only inside a random part of the clip, drawn from extra_rng.
        """
        c = self.cfg
        if rng.random() < c.p_clean:
            return speech, "clean", {}
        use_noise, use_music = rng.random() < c.p_noise, rng.random() < c.p_music
        if not (use_noise or use_music):
            return speech, "clean", {}
        n = len(speech)
        extra = np.zeros(n, dtype=np.float32)
        kinds, spans = [], {}
        for kind in ["noise"] * use_noise + ["music"] * use_music:
            snr = rng.uniform(*c.snr_range)
            sound = scale_noise(speech, getattr(self.sources, kind)(n, rng), snr)
            start, end = random_span(n, extra_rng) if c.partial_background else (0, n)
            extra[start:end] += sound[start:end]
            kinds.append(kind)
            if sound[start:end].any():  # a file can contain silence: then there is nothing to tag
                spans[kind] = (start, end)
        return np.clip(speech + extra, -1, 1).astype(np.float32), "+".join(kinds), spans

    def _background_only(self, n: int, rng: np.random.Generator) -> Tuple[np.ndarray, str, Dict[str, Span]]:
        """Like add_background, but without speech: music or noise for the whole clip.

        No babble: it is made of real voices, and the text here says that nobody speaks.
        (MUSAN's noise files "usually" have no intelligible speech, says its README, so a
        few of them may still have some.)
        """
        kind = "music" if rng.random() < 0.5 else "noise"
        sources = replace(self.sources, dataset=None)
        audio = set_level(getattr(sources, kind)(n, rng), rng.uniform(*BACKGROUND_DB))
        return audio, f"{kind} only", {kind: (0, n)} if audio.any() else {}

    # -- batch -------------------------------------------------------------
    def build(self, step: int) -> Batch:
        rng = np.random.default_rng([self.seed, step])
        # The new options draw from their own stream. So with them on, every clip with speech
        # still has the speech, the sounds and the loudness it has without them.
        extra_rng = np.random.default_rng([self.seed, step, 1])
        c = self.cfg
        target = None
        if c.length_mode == "variable":
            seconds = rng.uniform(*c.length_range)
            target = int(round(seconds * SAMPLE_RATE))
        audios, texts, kinds = [], [], []
        where: Dict[str, List[List[Span]]] = {"speech": [], "music": [], "noise": []}
        for _ in range(c.batch_size):
            speech, text, placed = self._speech(rng, target)
            mixed, kind, spans = self.add_background(speech, rng, extra_rng)
            if extra_rng.random() < c.p_background_only:  # takes the place of the clip just made
                text, placed = "", []
                mixed, kind, spans = self._background_only(len(speech), extra_rng)
            if target is None:  # fixed30: pad with silence like OpenAI
                mixed = np.pad(mixed, (0, N_SAMPLES_30S - len(mixed)))
            audios.append(mixed)
            texts.append(text)
            kinds.append(kind)
            where["speech"].append([(start, start + length) for _, start, length in placed])
            for name in ("music", "noise"):
                where[name].append([spans[name]] if name in spans else [])
        return Batch(np.stack(audios).astype(np.float32), texts, kinds, **where)
