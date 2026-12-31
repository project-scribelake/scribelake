"""Build 10 s clips of music, speech and noise with exact labels.

Why mix ourselves? Because we then know to the sample when music starts and
stops, and by how many dB it is under the voice. No hand labels are needed.

    clip = make_clip(splits, "train", "music_much_quieter", seed=0, index=7)

The same arguments always give the same bytes: every random choice comes from
one generator seeded with a SHA-256 of (split, condition, seed, index).

How a clip is made
------------------
1. Speech fills the whole clip: utterances of one speaker with short gaps.
2. Music is a crop of one song. In val and test it plays 30-70% of the clip.
3. Each part is scaled by its *gated* level: RMS over the 50 ms windows within
   40 dB of its loudest window. Pauses therefore do not count as "quiet".
4. A steady noise floor is added, and in training sometimes MUSAN noise. Both
   follow ONE rule in every clip, from easy to hear to almost silent. In the first
   version clips with speech had a much cleaner background than the others. So
   the model learned "clean background = speech" and heard speech in clean music.
5. If the sum would clip, everything is turned down together.

Is "music under speech" really what we measure?
-----------------------------------------------
If the voice paused while the music plays, the detector would hear music alone,
which is much easier. So a mix is only accepted if speech is on for at least 80%
of the clip AND at least 80% of the time the music plays; otherwise other
utterances are drawn. The other way round, speech goes on while the music is
off, so speech without music is always there to cause false alarms. What stays:
up to 20% of the music time can have no speech over it (natural pauses above
0.5 s). Meta records the real share ("speech_share_of_music").

The dB ratio compares the music with the speech that plays *while the music is
on*, not with the speech of the whole clip. On real clips those two differ by up
to about 3 dB, which would blur "equal" (-1 to +1 dB).

Freeze val and test once, then never mix them again:
    python -m scribelake_music.train.mix freeze --split val  --out data/frozen2/val
    python -m scribelake_music.train.mix freeze --split test --out data/frozen2/test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
from scipy.fft import irfft, rfft
from scipy.io import wavfile
from scipy.signal import resample_poly

from .splits import SOURCE_RATE, load_splits, splits_hash

SAMPLE_RATE = 32000
CLIP_SAMPLES = 10 * SAMPLE_RATE
HOP = 320  # 10 ms
N_FRAMES = CLIP_SAMPLES // HOP + 1  # 1001: frame t is centred on t * 10 ms
FRAMES_PER_STEP = 32
N_STEPS = 31
MUSIC, SPEECH = 0, 1  # column order everywhere

GATE_WINDOW_S = 0.05
GATE_DB = 40.0
PEAK_LIMIT = 0.99
FADE = SAMPLE_RATE * 5 // 1000  # 5 ms, against clicks at cut edges
MIN_SOURCE_DBFS = -55.0  # quieter crops are mostly recording noise
MAX_PAUSE_FRAMES = 50  # pauses shorter than 0.5 s count as speech
MIN_SPEECH_SHARE = 0.8
TRIES = 60


@dataclass(frozen=True)
class Recipe:
    """What a condition contains. Ranges are (low, high) in dB or dBFS."""

    train_share: float
    music: bool = False
    speech: bool = False
    train_db: Optional[Tuple[float, float]] = None  # music level minus level of the speech under it
    eval_db: Optional[Tuple[float, float]] = None
    train_dbfs: Optional[Tuple[float, float]] = None  # level of the only source
    eval_dbfs: Optional[Tuple[float, float]] = None
    in_eval: bool = True


CONDITIONS: Dict[str, Recipe] = {
    "music_louder": Recipe(0.13, True, True, train_db=(3, 12), eval_db=(5, 10)),
    "music_equal": Recipe(0.13, True, True, train_db=(-3, 3), eval_db=(-1, 1)),
    "music_quieter": Recipe(0.09, True, True, train_db=(-10, -3), in_eval=False),
    "music_much_quieter": Recipe(0.18, True, True, train_db=(-25, -10), eval_db=(-20, -10)),
    "music_quiet_alone": Recipe(0.10, True, train_dbfs=(-60, -40), eval_dbfs=(-55, -40)),
    "music_normal_alone": Recipe(0.12, True, train_dbfs=(-35, -10), eval_dbfs=(-30, -12)),
    "speech_only": Recipe(0.15, speech=True),
    "noise_only": Recipe(0.10, train_dbfs=(-60, -20), eval_dbfs=(-60, -20)),
}
EVAL_CONDITIONS = tuple(name for name, r in CONDITIONS.items() if r.in_eval)
SPEECH_DBFS = (-30.0, -18.0)
# Both are below the quietest source of the clip. A clip with one source only gets
# the background of a mix whose second source we "forgot" (see _background_level).
FLOOR_BELOW_DB = (10.0, 60.0)
TRAIN_NOISE_CHANCE = 0.3
TRAIN_NOISE_BELOW_DB = (0.0, 20.0)  # MUSAN noise
MUSIC_SHARE = (0.3, 0.7)
MUSAN_SPEECH_CHANCE = 0.2  # of the training clips with speech; the rest is LibriSpeech


@dataclass
class Clip:
    audio: np.ndarray  # float32 [320000]
    frames: np.ndarray  # bool [1001, 2]
    steps: np.ndarray  # float32 [31, 2]
    loss_mask: np.ndarray  # float32 [31, 2], 0 = do not train on this step
    meta: dict


@dataclass
class Stems:
    """The scaled parts of a clip; their sum is the clip."""

    parts: Dict[str, np.ndarray]  # "music", "speech", "noise", "floor": float64 [320000]
    frames: np.ndarray
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Levels
# --------------------------------------------------------------------------
def _windows_db(x: np.ndarray, size: int) -> np.ndarray:
    """Level in dB of each full window (a rest shorter than a window is left out)."""
    n = max(1, len(x) // size)
    blocks = x[: n * size].reshape(n, -1).astype(np.float64, copy=False)
    power = np.einsum("ij,ij->i", blocks, blocks) / blocks.shape[1]
    return 10.0 * np.log10(np.maximum(power, 1e-20))


def gated_db(x: np.ndarray, rate: int = SAMPLE_RATE) -> float:
    """RMS level in dBFS over the 50 ms windows within 40 dB of the loudest one."""
    db = _windows_db(x, int(GATE_WINDOW_S * rate))
    active = db[db >= db.max() - GATE_DB]
    return float(10.0 * np.log10(np.mean(10.0 ** (active / 10.0))))


def _gain(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _uniform(rng: np.random.Generator, limits: Tuple[float, float]) -> float:
    return float(rng.uniform(*limits))


# --------------------------------------------------------------------------
# Reading sources
# --------------------------------------------------------------------------
def _read(splits: dict, source: dict, start: int, count: int) -> np.ndarray:
    """`count` samples at 16 kHz from `start`. Only this part of the file is read."""
    path = Path(splits["roots"][source["root"]]) / source["path"]
    x, rate = sf.read(str(path), start=start, stop=start + count, dtype="float32", always_2d=True)
    if rate != SOURCE_RATE or len(x) != count:
        raise ValueError(f"{path}: expected {count} samples at {SOURCE_RATE} Hz, got {len(x)} at {rate}")
    return x.mean(axis=1)


def _read_32k(splits: dict, source: dict, start: int, count: int) -> np.ndarray:
    """Like _read, resampled: returns 2 * count samples at 32 kHz.

    A few extra samples are read on both sides, because the resampling filter
    would otherwise see silence next to the cut and distort the edge.
    """
    before = min(32, start)
    after = min(32, source["frames"] - start - count)
    x = resample_poly(_read(splits, source, start - before, before + count + after), 2, 1)
    return x[2 * before : 2 * (before + count)].astype(np.float64)


def _fade(x: np.ndarray, start: bool, end: bool) -> np.ndarray:
    n = min(FADE, len(x) // 2)
    ramp = np.linspace(0.0, 1.0, n, endpoint=False)
    if start:
        x[:n] *= ramp
    if end:
        x[len(x) - n :] *= ramp[::-1]
    return x


def _pick(rng: np.random.Generator, items: list, split: str, seed: int, index: int, attempt: int) -> dict:
    """Train: a random item. Val/test: walk through a fixed shuffle by index.

    There are few songs in the 10% shares. Walking uses each of them equally
    often, so no song dominates a result by chance.
    """
    if split == "train":
        return items[int(rng.integers(len(items)))]
    order = _rng("order", split, seed, len(items)).permutation(len(items))
    return items[int(order[(index + attempt) % len(items)])]


# --------------------------------------------------------------------------
# The three kinds of sound
# --------------------------------------------------------------------------
def _music_ok(x: np.ndarray) -> bool:
    """True if a 16 kHz crop is audible from its first to its last moment.

    The label says "music" for the whole crop, so silent stretches (0.2 s or
    more) and silent edges would make the label wrong.
    """
    db = _windows_db(x, int(GATE_WINDOW_S * SOURCE_RATE))
    if gated_db(x, SOURCE_RATE) < MIN_SOURCE_DBFS:
        return False
    silent = np.flatnonzero(np.convolve(db < db.max() - GATE_DB, np.ones(4), "valid") > 3.5)
    ten_ms = SOURCE_RATE // 100
    edges = np.concatenate([_windows_db(x[: 2 * ten_ms], ten_ms), _windows_db(x[-2 * ten_ms :], ten_ms)])
    return len(silent) == 0 and bool(np.all(edges > db.max() - GATE_DB + 6.0))


def _place_music(splits, split, rng, seed, index) -> Tuple[np.ndarray, int, int, dict, int]:
    """Return (unscaled stem, onset, offset, source, start in the file)."""
    partial = split != "train" or rng.random() < 0.5
    onset, offset = 0, CLIP_SAMPLES
    if partial:
        # Times are multiples of 50 ms, the window of the level measurement. So no
        # window is half music, half silence, and the level is the same whether the
        # whole clip or only the music part is measured.
        window = int(GATE_WINDOW_S * SAMPLE_RATE)
        total = CLIP_SAMPLES // window
        length = int(rng.integers(round(MUSIC_SHARE[0] * total), round(MUSIC_SHARE[1] * total) + 1))
        # Starts mid-clip, stops mid-clip, or both.
        shape = int(rng.integers(3))
        onset = [total - length, 0, int(rng.integers(1, total - length))][shape] * window
        offset = onset + length * window
    count = (offset - onset + 1) // 2
    songs = splits[split]["music"]
    for attempt in range(TRIES):
        source = _pick(rng, songs, split, seed, index, attempt // 10)  # 10 crops, then the next song
        if source["frames"] < count:
            continue
        start = int(rng.integers(source["frames"] - count + 1))
        if not _music_ok(_read(splits, source, start, count)):
            continue
        stem = np.zeros(CLIP_SAMPLES)
        crop = _read_32k(splits, source, start, count)[: offset - onset]
        stem[onset:offset] = _fade(crop, onset > 0, offset < CLIP_SAMPLES)
        return stem, onset, offset, source, start
    raise RuntimeError(f"no usable music crop of {count / SOURCE_RATE:.1f} s found in {split} after {TRIES} tries")


def _speech_pieces(splits, split, rng) -> Tuple[np.ndarray, List[Tuple[int, int]], List[dict]]:
    """About 10 s of one speaker: (unscaled stem, [(start, end)] of the pieces, sources)."""
    speech = splits[split]["speech"]
    libri = [i for i, s in enumerate(speech) if s["root"] == "librispeech"]
    musan = [i for i, s in enumerate(speech) if s["root"] == "musan"]
    use_musan = bool(musan) and (not libri or rng.random() < MUSAN_SPEECH_CHANCE)
    pool = musan if use_musan else libri
    first = pool[int(rng.integers(len(pool)))]
    # All files of this speaker are neighbours in the list. Taking the next ones
    # in order also keeps the chapter, so the voice and the room stay the same.
    group = speech[first]["group"]
    low = high = first
    while low > 0 and speech[low - 1]["group"] == group:
        low -= 1
    while high + 1 < len(speech) and speech[high + 1]["group"] == group:
        high += 1
    stem = np.zeros(CLIP_SAMPLES)
    pieces, used, at = [], [], 0
    for k in range(high - low + 1):
        source = speech[low + (first - low + k) % (high - low + 1)]
        want = (CLIP_SAMPLES - at + 1) // 2
        # A file longer than the clip: any part of it. Otherwise from its start.
        start = int(rng.integers(source["frames"] - want + 1)) if k == 0 and source["frames"] > want else 0
        count = min(want, source["frames"])
        x = _read_32k(splits, source, start, count)[: CLIP_SAMPLES - at]
        cut_end = start + count < source["frames"] and at + len(x) < CLIP_SAMPLES
        stem[at : at + len(x)] = _fade(x, start > 0, cut_end)
        pieces.append((at, at + len(x)))
        used.append({"path": source["path"], "root": source["root"], "group": group, "start": start})
        at += len(x) + int(_uniform(rng, (0.1, 0.3)) * SAMPLE_RATE)
        if at >= CLIP_SAMPLES - SAMPLE_RATE // 10:
            break
    return stem, pieces, used


def _fill_and_clean(active: np.ndarray) -> np.ndarray:
    """Fill pauses under 0.5 s between speech, then drop clicks under 50 ms.

    A short sound at the very start or end of the clip stays: it is probably a
    word that the clip border cut off.
    """
    out = active.copy()
    for value, longest in ((False, MAX_PAUSE_FRAMES - 1), (True, 4)):
        edges = np.flatnonzero(np.diff(out.astype(np.int8))) + 1
        bounds = np.concatenate([[0], edges, [len(out)]])
        for a, b in zip(bounds[:-1], bounds[1:]):
            inside = a > 0 and b < len(out)
            if out[a] == value and b - a <= longest and inside:
                out[a:b] = not value
    return out


def speech_activity(stem: np.ndarray, pieces: List[Tuple[int, int]]) -> np.ndarray:
    """bool [1001]: is somebody talking at each frame of this clean speech?

    A frame is active if its own 10 ms are within 30 dB of the loudest 50 ms of
    the same utterance. This is stricter than the 40 dB gate for levels, because
    the background of many LibriSpeech recordings is only 40 dB below the voice.
    For noisier recordings the limit rises to 6 dB above the quietest 5% of the
    windows, but never above -20 dB (one dev-clean speaker, 1988, has a
    background only 23 dB down).
    """
    active = np.zeros(N_FRAMES, dtype=bool)
    # Frame t covers samples t*320 - 160 to t*320 + 159: pad so blocks line up.
    frame_db = _windows_db(np.pad(stem, (HOP // 2, HOP // 2)), HOP)
    # The first and last frame are half padding.
    frame_db[[0, -1]] += 10.0 * math.log10(2.0)
    for start, end in pieces:
        windows = _windows_db(stem[start:end], int(GATE_WINDOW_S * SAMPLE_RATE))
        limit = windows.max() + min(-20.0, max(-30.0, float(np.percentile(windows, 5) - windows.max()) + 6.0))
        a, b = math.ceil(start / HOP), (N_FRAMES if end == CLIP_SAMPLES else math.ceil(end / HOP))
        active[a:b] = frame_db[a:b] > max(limit, -100.0)
    return _fill_and_clean(active)


def _place_speech(splits, split, rng, music_on: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """Return (unscaled stem, active frames, sources). Redraws until it covers enough."""
    for _ in range(TRIES):
        stem, pieces, used = _speech_pieces(splits, split, rng)
        if gated_db(stem) < MIN_SOURCE_DBFS:
            continue
        if used[0]["root"] == "musan":
            # Long hearings have stretches of room noise only. Those have a steady
            # level; speech goes up and down by far more than 10 dB.
            windows = _windows_db(stem, int(GATE_WINDOW_S * SAMPLE_RATE))
            if windows.max() - np.percentile(windows, 5) < 10.0:
                continue
        active = speech_activity(stem, pieces)
        if active.mean() < MIN_SPEECH_SHARE:
            continue
        if music_on.any() and active[music_on].mean() < MIN_SPEECH_SHARE:
            continue
        return stem, active, used
    raise RuntimeError(f"no speech covering {MIN_SPEECH_SHARE:.0%} of a clip found in {split} after {TRIES} tries")


def _place_noise(splits, split, rng, seed, index) -> Tuple[np.ndarray, List[dict]]:
    """Fill a clip with MUSAN noise files at equal level (unscaled stem, sources).

    Many noise files last only a second or two. Repeating one would create a
    rhythm, which is close to music, so different files follow each other.
    """
    stem = np.zeros(CLIP_SAMPLES)
    used: List[dict] = []
    at = 0
    for attempt in range(TRIES):
        # The first file follows the fixed walk (see _pick), the rest are random.
        source = _pick(rng, splits[split]["noise"], split if attempt == 0 else "train", seed, index, 0)
        count = min((CLIP_SAMPLES - at + 1) // 2, source["frames"])
        if count < SOURCE_RATE // 10:
            continue
        start = int(rng.integers(source["frames"] - count + 1))
        x = _read_32k(splits, source, start, count)[: CLIP_SAMPLES - at]
        level = gated_db(x)
        if level < MIN_SOURCE_DBFS - 15.0:
            continue
        stem[at : at + len(x)] = _fade(x, True, at + len(x) < CLIP_SAMPLES) * _gain(-20.0 - level)
        used.append({"path": source["path"], "root": source["root"], "group": source["group"], "start": start})
        at += len(x) + int(_uniform(rng, (0.0, 0.5)) * SAMPLE_RATE)
        if at >= CLIP_SAMPLES - SAMPLE_RATE // 2 or len(used) >= 8:
            break
    if not used:
        raise RuntimeError(f"no usable noise found in {split} after {TRIES} tries")
    return stem, used


def _floor(rng: np.random.Generator) -> np.ndarray:
    """Steady generated noise, from white (hiss) to brown (rumble)."""
    spectrum = rfft(rng.standard_normal(CLIP_SAMPLES, dtype=np.float32))
    # Flat below 50 Hz, so that brown noise is not only slow drift.
    bins = np.maximum(np.arange(len(spectrum), dtype=np.float32), 50 * CLIP_SAMPLES // SAMPLE_RATE)
    shape = bins ** np.float32(-_uniform(rng, (0.0, 1.0)))
    return irfft(spectrum * shape, n=CLIP_SAMPLES).astype(np.float64)


# --------------------------------------------------------------------------
# Clips
# --------------------------------------------------------------------------
def _rng(*key) -> np.random.Generator:
    """A generator seeded by its arguments. Python's hash() changes between runs."""
    digest = hashlib.sha256(json.dumps(["scribelake-mix-2", *key]).encode()).digest()
    return np.random.default_rng(np.frombuffer(digest, dtype="<u4").tolist())


def _mix_ratio(rng: np.random.Generator, train: bool) -> float:
    """A music-to-speech ratio drawn like those of the mixes of this kind of split, all together."""
    mixes = [r for r in CONDITIONS.values() if r.music and r.speech and (train or r.in_eval)]
    shares = np.cumsum([r.train_share if train else 1.0 for r in mixes])
    k = int(np.searchsorted(shares, rng.random() * shares[-1], side="right"))
    return _uniform(rng, mixes[k].train_db if train else mixes[k].eval_db)


def _background_level(rng: np.random.Generator, train: bool, target: Dict[str, float],
                      ratio: Optional[float]) -> float:
    """The level (dBFS) that floor and noise are measured from: that of the quietest source.

    In a mix this is |ratio| dB below the louder source. If only mixes had their
    background that much lower, the background would say what is in the clip. So a
    clip with one source draws a ratio too, and pretends to have a second source.
    Louder music counts half: a listener may compare the background with the
    speech (then it should count 0) or with the loudest sound (then fully). This
    way both comparisons look alike in every kind of clip, to within 2 dB.
    """
    if ratio is None:
        ratio = _mix_ratio(rng, train)
        return max(target.values()) - (-ratio if ratio < 0 else ratio / 2)
    return min(target["speech"] + min(0.0, ratio), target["music"])


def make_stems(splits: dict, split: str, condition: str, seed: int, index: int) -> Stems:
    """The scaled parts before summing, so ratios can be measured on them."""
    if condition not in CONDITIONS:
        raise KeyError(f"unknown condition {condition!r}; choose from {list(CONDITIONS)}")
    recipe, train = CONDITIONS[condition], split == "train"
    if not train and not recipe.in_eval:
        raise ValueError(f"{condition} is for training only")
    seed, index = int(seed), int(index)
    rng = _rng(split, condition, seed, index)
    frames = np.zeros((N_FRAMES, 2), dtype=bool)
    parts: Dict[str, np.ndarray] = {}
    sources: Dict[str, List[dict]] = {}
    target: Dict[str, float] = {}  # wanted gated level in dBFS
    meta: dict = {"split": split, "condition": condition, "seed": seed, "index": index,
                  "music_onset": None, "music_offset": None, "music_group": None, "music_artist": None,
                  "has_vocals": None, "requested_db": None, "achieved_db": None,
                  "speech_share_of_music": None}
    onset, offset = 0, 0
    ratio: Optional[float] = None
    if recipe.music:
        parts["music"], onset, offset, song, start = _place_music(splits, split, rng, seed, index)
        t = np.arange(N_FRAMES) * HOP
        frames[:, MUSIC] = (t >= onset) & ((t < offset) | (offset == CLIP_SAMPLES))
        sources["music"] = [{"path": song["path"], "root": song["root"], "group": song["group"], "start": start}]
        meta.update(music_onset=onset / SAMPLE_RATE, music_offset=offset / SAMPLE_RATE,
                    music_group=song["path"], music_artist=song["group"], has_vocals=bool(song["has_vocals"]))
    if recipe.speech:
        parts["speech"], frames[:, SPEECH], sources["speech"] = _place_speech(splits, split, rng, frames[:, MUSIC])
        target["speech"] = _uniform(rng, SPEECH_DBFS)
    if recipe.music and recipe.speech:
        ratio = _uniform(rng, recipe.train_db if train else recipe.eval_db)
        # Compare with the speech that plays *under the music*: that part can be
        # a few dB off the level of the whole clip, and "equal" means +-1 dB.
        local = gated_db(parts["speech"][onset:offset]) - gated_db(parts["speech"])
        target["music"] = target["speech"] + local + ratio
        meta["requested_db"] = ratio
    elif not recipe.speech:
        only = "music" if recipe.music else "noise"
        target[only] = _uniform(rng, recipe.train_dbfs if train else recipe.eval_dbfs)
        meta["requested_dbfs"] = target[only]
    background = _background_level(rng, train, target, ratio)
    wanted_noise = not recipe.music and not recipe.speech
    if wanted_noise or (train and rng.random() < TRAIN_NOISE_CHANCE):
        parts["noise"], sources["noise"] = _place_noise(splits, split, rng, seed, index)
        if not wanted_noise:
            target["noise"] = background - _uniform(rng, TRAIN_NOISE_BELOW_DB)
    parts["floor"] = _floor(rng)
    target["floor"] = background - _uniform(rng, FLOOR_BELOW_DB)

    gains = {name: _gain(target[name] - gated_db(x)) for name, x in parts.items()}
    for name, x in parts.items():
        x *= gains[name]
    peak = float(np.max(np.abs(sum(parts.values()))))
    # One gain for the whole mix keeps every ratio.
    clip_gain = min(1.0, PEAK_LIMIT / peak)
    if clip_gain < 1.0:
        for x in parts.values():
            x *= clip_gain
    levels = {name: gated_db(x) for name, x in parts.items()}
    if recipe.music and recipe.speech:
        meta["achieved_db"] = levels["music"] - gated_db(parts["speech"][onset:offset])
        meta["speech_share_of_music"] = float(frames[frames[:, MUSIC], SPEECH].mean())
    meta.update(levels_dbfs=levels, gains={n: g * clip_gain for n, g in gains.items()},
                clip_gain=clip_gain, sources=sources)
    return Stems(parts, frames, meta)


def steps_from_frames(frames: np.ndarray) -> np.ndarray:
    """[1001, 2] bool -> [31, 2] float32. Step k is on if half of its 32 frames are."""
    blocks = frames[: N_STEPS * FRAMES_PER_STEP].reshape(N_STEPS, FRAMES_PER_STEP, 2)
    return (blocks.sum(axis=1) * 2 >= FRAMES_PER_STEP).astype(np.float32)


def loss_mask_from(frames: np.ndarray, has_vocals: Optional[bool]) -> np.ndarray:
    """Ignore the speech answer where a sung song plays and nobody is talking.

    A step labelled as speech is kept. Any other step touched by sung music with
    no talking over it is masked.
    """
    mask = np.ones((N_STEPS, 2), dtype=np.float32)
    if has_vocals:
        unclear = frames[:, MUSIC] & ~frames[:, SPEECH]
        touched = unclear[: N_STEPS * FRAMES_PER_STEP].reshape(N_STEPS, -1).any(axis=1)
        mask[touched & (steps_from_frames(frames)[:, SPEECH] == 0), SPEECH] = 0.0
    return mask


def make_clip(splits: dict, split: str, condition: str, seed: int, index: int) -> Clip:
    """One clip. A pure function of its arguments (and of the files on disk)."""
    stems = make_stems(splits, split, condition, seed, index)
    audio = sum(stems.parts.values()).astype(np.float32)
    return Clip(audio, stems.frames, steps_from_frames(stems.frames),
                loss_mask_from(stems.frames, stems.meta["has_vocals"]), stems.meta)


class TrainMix(torch.utils.data.Dataset):
    """Endless variety of training clips, but item i is always the same clip.

    Nothing is stored between items, so the number of workers changes nothing,
    and resuming at step n only means starting at item n * batch size. Holds only
    plain data, so Windows can send it to worker processes.
    """

    def __init__(self, splits: dict, seed: int = 0, length: int = 6000 * 16):
        # Workers need the train part only, which keeps start-up quick.
        self.splits = {"train": splits["train"], "roots": splits["roots"]}
        self.seed = int(seed)
        self.length = int(length)
        self.names = list(CONDITIONS)
        self.edges = np.cumsum([CONDITIONS[n].train_share for n in self.names])

    def __len__(self) -> int:
        return self.length

    def condition(self, i: int) -> str:
        draw = _rng("train-condition", self.seed, int(i)).random() * self.edges[-1]
        return self.names[int(np.searchsorted(self.edges, draw, side="right"))]

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        i = int(i)
        if not 0 <= i < self.length:
            raise IndexError(i)
        clip = make_clip(self.splits, "train", self.condition(i), self.seed, i)
        return {"audio": torch.from_numpy(clip.audio), "steps": torch.from_numpy(clip.steps),
                "loss_mask": torch.from_numpy(clip.loss_mask)}


# --------------------------------------------------------------------------
# Frozen sets
# --------------------------------------------------------------------------
@dataclass
class FrozenClip:
    path: Path
    condition: str
    frames: np.ndarray  # bool [1001, 2]
    music_group: Optional[str]  # the song file, or None without music
    meta: dict

    def audio(self) -> np.ndarray:
        rate, x = wavfile.read(self.path)
        if rate != SAMPLE_RATE or x.dtype != np.float32 or x.shape != (CLIP_SAMPLES,):
            raise ValueError(f"{self.path}: expected 10 s of 32 kHz float32 mono")
        return np.array(x)


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") \
            else hashlib.sha256(f.read()).hexdigest()


def _manifest_hash(manifest: dict) -> str:
    content = {k: v for k, v in manifest.items() if k != "set_hash"}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def _runs(column: np.ndarray) -> List[List[int]]:
    """[first, last + 1] of every stretch of True; shorter in JSON than 1001 values."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], column.astype(np.int8), [0]])))
    return edges.reshape(-1, 2).tolist()


def write_set(out: Union[str, Path], clips: Iterable[Tuple[str, Clip]], about: dict) -> Path:
    """Write (file name, clip) pairs as float WAVs, and set.json with `about` and all hashes.

    Work happens in "<out>.partial", which is renamed at the very end. So `out`
    either does not exist or is complete.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists. A frozen set is never overwritten; choose another folder")
    work = out.with_name(out.name + ".partial")
    if work.exists():
        shutil.rmtree(work)  # left over from an interrupted freeze
    work.mkdir(parents=True)
    rows = []
    for name, clip in clips:
        # Not soundfile: it writes the current time into float WAVs, so the
        # same clip would get a new hash each time.
        wavfile.write(work / name, SAMPLE_RATE, clip.audio)
        rows.append({"file": name, "sha256": _sha256(work / name), "condition": clip.meta["condition"],
                     "music_group": clip.meta["music_group"], "music_frames": _runs(clip.frames[:, MUSIC]),
                     "speech_frames": _runs(clip.frames[:, SPEECH]), "meta": clip.meta})
    manifest = {"format": 1, **about, "clips": rows}
    manifest["set_hash"] = _manifest_hash(manifest)
    (work / "set.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    work.rename(out)
    return out


def freeze_set(splits: dict, split: str, n_per_condition: int, seed: int, out: Union[str, Path]) -> Path:
    """Make the clips of a val or test set and write them once (see write_set)."""
    if split not in ("val", "test"):
        raise ValueError("only val and test are frozen")
    if n_per_condition < 1:
        raise ValueError("n_per_condition must be at least 1")

    def clips():
        for condition in EVAL_CONDITIONS:
            for index in range(n_per_condition):
                yield f"{condition}_{index:04d}.wav", make_clip(splits, split, condition, seed, index)
            print(f"{split} {condition}: {n_per_condition} clips", flush=True)

    return write_set(out, clips(), {"split": split, "seed": int(seed), "n_per_condition": int(n_per_condition),
                                    "conditions": list(EVAL_CONDITIONS), "splits_hash": splits_hash(splits)})


def frozen_info(out: Union[str, Path]) -> dict:
    """set.json without the clips: split, seed, conditions, splits_hash, set_hash."""
    path = Path(out) / "set.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: this is not a complete frozen set")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("set_hash") != _manifest_hash(manifest):
        raise ValueError(f"{path} was changed after freezing")
    return {k: v for k, v in manifest.items() if k != "clips"}


def load_frozen(out: Union[str, Path]) -> List[FrozenClip]:
    """Check every hash, then return the clips. Raises if anything was changed."""
    out = Path(out)
    frozen_info(out)
    manifest = json.loads((out / "set.json").read_text(encoding="utf-8"))
    extra = {p.name for p in out.glob("*.wav")} - {c["file"] for c in manifest["clips"]}
    if extra:
        raise ValueError(f"{out} has files that are not in set.json: {sorted(extra)[:3]}")
    clips = []
    for c in manifest["clips"]:
        path = out / c["file"]
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing from the frozen set")
        if _sha256(path) != c["sha256"]:
            raise ValueError(f"{path} was changed after freezing (SHA-256 differs)")
        frames = np.zeros((N_FRAMES, 2), dtype=bool)
        for column, key in ((MUSIC, "music_frames"), (SPEECH, "speech_frames")):
            for a, b in c[key]:
                frames[a:b, column] = True
        clips.append(FrozenClip(path, c["condition"], frames, c["music_group"], c["meta"]))
    return clips


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Freeze the val or test clips")
    sub = ap.add_subparsers(dest="command", required=True)
    fr = sub.add_parser("freeze", help="write a frozen set")
    fr.add_argument("--split", choices=("val", "test"), required=True)
    fr.add_argument("--out", type=Path, required=True)
    fr.add_argument("--splits", type=Path, default=Path("data/splits.json"),
                    help="made by scribelake_music.train.splits")
    fr.add_argument("--musan", type=Path, help="replaces the dataset folder stored in the splits file")
    fr.add_argument("--librispeech", type=Path, help="replaces the dataset folder stored in the splits file")
    fr.add_argument("--seed", type=int, default=0)
    fr.add_argument("--n", type=int, help="clips per condition (default: 100 for val, 200 for test)")
    a = ap.parse_args(argv)
    if not a.splits.is_file():
        ap.error(f"{a.splits} not found; first run python -m scribelake_music.train.splits")
    splits = load_splits(a.splits, a.musan, a.librispeech)
    freeze_set(splits, a.split, a.n or {"val": 100, "test": 200}[a.split], a.seed, a.out)
    n = len(load_frozen(a.out))
    print(f"saved and checked {n} clips in {a.out} (set hash {frozen_info(a.out)['set_hash'][:12]})")


if __name__ == "__main__":
    main()
