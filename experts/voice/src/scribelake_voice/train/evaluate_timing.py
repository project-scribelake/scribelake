"""How exact are the word times? Word boundary error, starts and ends separately.

    python -m scribelake_voice.train.evaluate_timing --checkpoint runs/E/model.pt --root <librispeech subset>
        --music-dir data/music-test --noise-dir data/noise-test --out runs/timing.json

Every method gets the correct transcript and the same audio, so this measures
timing only, not whether the words are recognised:
  DTW base.en    cross-attention + DTW (model/timing.py) on OpenAI's weights
  DTW <run>      the same on our checkpoint (training may move the attention)
  CTC <run>      forced alignment with the CTC head (model/ctc.py), if it has one

Reference times: Montreal Forced Aligner output for LibriSpeech
(https://zenodo.org/records/2619474, CC BY 4.0), read straight from the zip. They
were made by a machine: treat differences under about 20 ms as noise.

Conditions (generated from a seed, so every method hears identical audio; the
short and long clips are the ones evaluate.py picks for the same seed and --n):
  clean, music at 10 and 0 dB SNR, synthetic noise at 10 and 0 dB,
  real noise at 10 and 0 dB (only with --noise-dir),
  long = whole utterances glued to ~45 s, read in one pass. The reference times
  are shifted by where each utterance starts in the clip. base.en was never
  trained on more than 30 s, so do not rely on its row there.

How a short clip is fed (--short-mode auto): the way the model was trained, read
from its checkpoint. Trained on variable length = at real length, otherwise padded
to 30 s like OpenAI's model.

Pauses: DTW has no "nobody is speaking". Every moment belongs to some word, and a
word starts where the previous one ends. Part of its error is only that. The "no
pause" rows therefore score only starts that follow the previous word within 50 ms in
the reference, and only ends that the next word follows within 50 ms.

Constant shift: a method can be early or late by the same amount every time (CTC
ends are). --estimate-shift measures that and saves it, --shift applies the file.
  - It is never measured on what we report: only on clean dev-clean clips, and with
    the same --n and --seed on the n utterances AFTER the ones that are scored. The
    file lists them, and using it on any of them is refused.
  - It belongs to one model file read in one way. The file keeps each model's hash,
    training step and short-clip mode, and a difference is refused.
  - Long clips get no shifted rows. The shift comes from short clips and does not
    hold there: it moved base.en's starts from 40 ms early to 60 ms late.
  - It is measured on all words, also in the "no pause" rows. That costs DTW a few
    points there, because its errors at pauses pull the shift (50% instead of 54% of
    base.en's starts within 50 ms, on 30 dev-clean clips).
A shift cannot repair everything: CTC word ends before a pause stay about 80 to 100 ms
early (first measured on dev-clean with a CTC head on OpenAI's unchanged base.en encoder).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

from scribelake_voice.model.ctc import ctc_word_timestamps
from scribelake_voice.model.mel import HOP_LENGTH, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from scribelake_voice.model.timing import WordTiming, word_timestamps
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import load_whisper
from scribelake_voice.train.data import (
    NOISE_KINDS, SAMPLE_RATE, LibriSpeech, SoundFolder, mix_noise, synthetic_music, synthetic_noise,
)
from scribelake_voice.train.evaluate import hash_name

ROOT = Path(__file__).resolve().parents[3]
LONG = "long ~45s"
SHIFT_SUBSET = "dev-clean"  # the only data a shift may be estimated on
NO_PAUSE_S = 0.05  # a longer gap between two words counts as a pause


# --------------------------------------------------------------------------
# Reference times
# --------------------------------------------------------------------------
@dataclass
class RefWord:
    """One word of the transcript with its reference times in seconds."""

    word: str
    start: float
    end: float
    scored: bool = True  # False: the aligner did not know the word, so its times are a guess


_INTERVAL = re.compile(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*)"')


def parse_textgrid(text: str) -> List[Tuple[str, float, float]]:
    """Praat TextGrid -> [(word, start, end)] of its "words" tier, without the pauses.

    The file has two tiers, "words" and "phones". Intervals with empty text are pauses.
    """
    tiers = re.split(r'name = "(.*)"', text)  # [header, name, body, name, body]
    body = dict(zip(tiers[1::2], tiers[2::2]))["words"]
    return [(w, float(a), float(b)) for a, b, w in _INTERVAL.findall(body) if w]


def match_transcript(intervals: List[Tuple[str, float, float]], transcript: str) -> Optional[List[RefWord]]:
    """Give every transcript word its reference times. None if the words do not match.

    The aligner's words differ from the transcript in two known ways:
      - "quilter's" may be split into "quilter" + "s", and "d'avrigny" into "d" +
        "avrigny": the two are joined again.
      - "<unk>" stands for a word it did not know: kept, but not scored.
    """
    out, i = [], 0
    for word in transcript.lower().split():
        if i == len(intervals):
            return None
        label, start, end = intervals[i]
        i += 1
        known = label != "<unk>"
        stem, _, ending = word.rpartition("'")
        following = intervals[i][0] if i < len(intervals) else None
        if stem and ending and (label, following) in ((stem, ending), (stem, "<unk>"), ("<unk>", ending)):
            known = known and following != "<unk>"
            end = intervals[i][2]
            i += 1
        elif known and label not in (word, word.strip("'")):
            return None
        out.append(RefWord(word, start, end, known))
    return out if i == len(intervals) else None


def load_references(zip_path: str | Path, ds: LibriSpeech) -> List[List[RefWord]]:
    """Reference words for every utterance of `ds`, read straight from the zip.

    An utterance without a usable reference keeps its words but none is scored,
    so the audio stays the same as in the WER table.
    """
    refs, bad = [], 0
    with zipfile.ZipFile(zip_path) as z:
        for path, text in zip(ds.paths, ds.texts):
            name = f"{ds.root.name}/{path.parent.relative_to(ds.root).as_posix()}/{path.stem}.TextGrid"
            try:
                words = match_transcript(parse_textgrid(z.read(name).decode("utf-8")), text)
            except KeyError:  # not in the zip
                words = None
            if words is None:
                bad += 1
                words = [RefWord(w, 0.0, 0.0, False) for w in text.split()]
            refs.append(words)
    if bad == len(refs):
        raise ValueError(f"{zip_path} has no usable times for {ds.root} (the folder name must be the subset's name)")
    n_words, n_scored = sum(map(len, refs)), sum(w.scored for r in refs for w in r)
    print(f"reference times: {len(refs) - bad} of {len(refs)} utterances, {n_scored} of {n_words} words scored")
    return refs


# --------------------------------------------------------------------------
# Test clips
# --------------------------------------------------------------------------
@dataclass
class Clip:
    audio: np.ndarray
    words: List[RefWord]

    @property
    def text(self) -> str:
        return " ".join(w.word for w in self.words)


def glue(ds: LibriSpeech, refs: List[List[RefWord]], indices: List[int]) -> Clip:
    """Whole utterances back to back. Each one's times move by where it starts."""
    waves, words, offset = [], [], 0
    for i in indices:
        waves.append(ds.audio(i))
        t = offset / SAMPLE_RATE
        words += [RefWord(w.word, w.start + t, w.end + t, w.scored) for w in refs[i]]
        offset += len(waves[-1])
    return Clip(np.concatenate(waves), words)


def pick_utterances(ds: LibriSpeech, n: int, n_long: int, seed: int,
                    skip: int = 0) -> Tuple[List[int], List[List[int]]]:
    """-> (short clips, groups for the long clips). Same choice as evaluate.build_conditions.

    skip=n gives the n utterances after those in the same shuffled order: other ones.
    """
    rng = np.random.default_rng(seed)
    short = [int(i) for i in rng.permutation(len(ds))[skip : skip + n]]
    pool = [int(i) for i in rng.permutation(len(ds))]
    groups = []
    for _ in range(n_long):
        group, total = [], 0
        while total < 45 * SAMPLE_RATE and pool:
            group.append(pool.pop())
            total += int(ds.lengths[group[-1]])
        if not pool and total < 40 * SAMPLE_RATE:
            break
        groups.append(group)
    return short, groups


def condition_names(noise_dir=None) -> List[str]:
    """A label's number is its SNR. "real noise" needs a folder of recordings."""
    kinds = ["music", "noise"] + (["real noise"] if noise_dir else [])
    return ["clean"] + [f"{kind} {snr}dB" for kind in kinds for snr in (10, 0)] + [LONG]


def make_clips(name: str, ds, refs, short, groups, seed: int,
               music: Optional[SoundFolder], noise: Optional[SoundFolder]) -> Iterator[Clip]:
    """The clips of one condition, one at a time to save memory. Deterministic."""
    if name == LONG:
        yield from (glue(ds, refs, g) for g in groups)
        return
    for k, i in enumerate(short):
        clip = glue(ds, refs, [i])
        if name != "clean":
            kind, snr = name.rsplit(" ", 1)
            n, rng = len(clip.audio), np.random.default_rng([seed, hash_name(name), k])
            if kind == "music":
                sound = music.crop(n, rng) if music else synthetic_music(n, rng)
            elif kind == "real noise":
                sound = noise.crop(n, rng)
            else:  # cycle white/pink/brown/babble so each kind is represented
                sound = synthetic_noise(NOISE_KINDS[k % len(NOISE_KINDS)], n, rng, ds)
            clip.audio = mix_noise(clip.audio, sound, float(snr[:-2]))
        yield clip


# --------------------------------------------------------------------------
# Methods
# --------------------------------------------------------------------------
def model_key(path: str | Path, short_mode: str) -> Dict[str, object]:
    """What a shift belongs to: exactly this model file, with short clips fed in this way.

    A folder name is not enough: a longer or repeated run writes to the same one.
    """
    meta = torch.load(path, map_location="cpu", weights_only=True, mmap=True).get("meta") or {}
    if short_mode == "auto":
        short_mode = "variable" if meta.get("length_mode") == "variable" else "pad"
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "step": meta.get("step"), "short_mode": short_mode}


def join_pieces(timings: List[WordTiming], words: List[str]) -> List[Tuple[float, float]]:
    """(start, end) of every transcript word from Whisper's word pieces.

    Whisper's tokenizer cuts some words in two ("o" + "'clock"). The word then
    runs from the start of its first piece to the end of its last one.
    """
    out, pieces = [], iter(timings)
    for word in words:
        text, start, end = "", None, 0.0
        while text != word:
            piece = next(pieces, None)
            if piece is None or not word.startswith(text + piece.word.strip()):
                raise ValueError(f"word pieces do not add up to the transcript at {word!r}")
            text += piece.word.strip()
            start, end = piece.start if start is None else start, piece.end
        out.append((start, end))
    return out


def time_words(method: str, model, tok, clip: Clip, variable: bool, device: str) -> np.ndarray:
    """Word times of one clip as [words, 2] seconds. method: "DTW" or "CTC".

    variable=False pads to 30 s. A longer clip is always read at its real length,
    because cutting it would cut words that are in the transcript.
    """
    variable = variable or len(clip.audio) > N_SAMPLES
    audio = clip.audio if variable else pad_or_trim(clip.audio, N_SAMPLES)
    mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(device)
    num_frames = min(len(clip.audio) // HOP_LENGTH, mel.shape[-1])
    model.encoder.variable_length = variable
    try:
        if method == "CTC":
            times = [(w.start, w.end) for w in ctc_word_timestamps(model, mel, clip.text, num_frames)]
        else:
            pieces = word_timestamps(model, tok, mel, tok.encode(" " + clip.text), num_frames)
            times = join_pieces(pieces, [w.word for w in clip.words])
    finally:
        model.encoder.variable_length = False
    return np.array(times)


# --------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------
def signed_errors(clip: Clip, times: np.ndarray) -> np.ndarray:
    """[scored words, 2] = method minus reference, in seconds (start, end). Positive = too late."""
    ref = np.array([(w.start, w.end) for w in clip.words])
    return (times - ref)[[w.scored for w in clip.words]]


def no_pause(clip: Clip) -> np.ndarray:
    """[scored words, 2]: no pause before the word's start, no pause after its end.

    The silence before the first word and after the last one count as pauses.
    """
    before = [0.0] + [w.end for w in clip.words[:-1]]
    after = [w.start for w in clip.words[1:]] + [np.inf]
    rows = [(round(w.start - b, 3) <= NO_PAUSE_S, round(a - w.end, 3) <= NO_PAUSE_S)
            for w, b, a in zip(clip.words, before, after) if w.scored]
    return np.array(rows, dtype=bool).reshape(-1, 2)


def boundary_scores(errors: np.ndarray) -> Dict[str, float]:
    """Scores for one kind of boundary from its signed errors in seconds."""
    ms = np.round(np.asarray(errors) * 1000, 3)  # rounding: 0.15 - 0.10 must count as within 50 ms
    size = np.abs(ms)
    return {
        "mean_ms": round(float(size.mean()), 1),
        "median_ms": round(float(np.median(size)), 1),
        "within_50ms": round(float((size <= 50).mean() * 100), 1),
        "within_100ms": round(float((size <= 100).mean() * 100), 1),
        "median_signed_ms": round(float(np.median(ms)), 1),  # below 0 = too early
    }


def score(errors: np.ndarray, keep: Optional[np.ndarray] = None) -> dict:
    """keep: which starts and ends to score, [words, 2]. Default: all."""
    keep = np.ones(errors.shape, dtype=bool) if keep is None else keep
    starts, ends = errors[keep[:, 0], 0], errors[keep[:, 1], 1]
    return {"start": boundary_scores(starts), "end": boundary_scores(ends), "words": len(starts), "end_words": len(ends)}


def estimate_shift(errors: np.ndarray, subset: str) -> Dict[str, float]:
    """Constant shift = median signed error in seconds. Refuses anything but dev-clean."""
    if subset != SHIFT_SUBSET:
        raise SystemExit(f"a shift may only be estimated on {SHIFT_SUBSET}, not on {subset}")
    if len(errors) == 0:
        raise SystemExit("no words left to estimate a shift on: use a smaller --n")
    return {"start": round(float(np.median(errors[:, 0])), 4), "end": round(float(np.median(errors[:, 1])), 4)}


def load_shift(path: str | Path, keys: Dict[str, dict], utterances: List[str]) -> Dict[str, Dict[str, float]]:
    """Read a file written by --estimate-shift, or refuse it if it does not belong to this run.

    keys: model name -> model_key. utterances: the ones the shift will be used on.
    """
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    if saved.get("estimated_on") != SHIFT_SUBSET:
        raise SystemExit(f"{path} was not estimated on {SHIFT_SUBSET}")
    for name, key in keys.items():
        before = saved.get("models", {}).get(name)
        if before != key:
            raise SystemExit(f"{path} was not estimated for this {name}. In the file: {before}. Now: {key}")
    both = set(saved["utterances"]) & set(utterances)
    if both:
        raise SystemExit(f"{path} was estimated on {len(both)} of the utterances scored now, for example "
                         f"{min(both)}. Use the same --n and --seed for both runs.")
    return saved["shift"]


def format_table(results: Dict[str, Dict[str, dict]]) -> str:
    """results[condition][method] -> one row each, starts and ends side by side."""
    w = max(len(m) for r in results.values() for m in r) + 2
    head = f"{'mean':>7}{'median':>8}{'<=50ms':>8}{'<=100ms':>9}{'signed':>8}"
    lines = ["Word boundary error in ms (lower is better) and % of words within 50 and 100 ms (higher is better)",
             "signed = median of method minus reference (below 0 = too early)",
             "no pause = only starts within 50 ms of the previous word's end, and ends within 50 ms of the next start",
             f"{'':<16}{'':<{w}} |{'START':^47} |{'END':^47}",
             f"{'condition':<16}{'method':<{w}} |{'words':>7}{head} |{'words':>7}{head}"]
    for condition, by_method in results.items():
        for method, s in by_method.items():
            cells = [f"{s[count]:>7}{s[b]['mean_ms']:>7}{s[b]['median_ms']:>8}{s[b]['within_50ms']:>8}{s[b]['within_100ms']:>9}"
                     f"{s[b]['median_signed_ms']:>8}" for b, count in (("start", "words"), ("end", "end_words"))]
            lines.append(f"{condition:<16}{method:<{w}} |{cells[0]} |{cells[1]}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", default=[], help="repeatable; base.en is always added first")
    p.add_argument("--base", default=str(ROOT / "data/weights/base.en.pt"))
    p.add_argument("--root", required=True, help="LibriSpeech subset folder, e.g. .../test-clean")
    p.add_argument("--alignments", default=str(ROOT / "data/alignments/librispeech_alignments.zip"))
    p.add_argument("--n", type=int, default=200, help="utterances per short condition")
    p.add_argument("--n-long", type=int, default=None, help="number of ~45 s clips (default n/10)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--music-dir", default=None, help="default: synthetic tones")
    p.add_argument("--noise-dir", default=None, help="adds the real noise conditions")
    p.add_argument("--short-mode", default="auto", choices=["auto", "pad", "variable"],
                   help="how short clips are fed: padded to 30 s, at real length, or the way each model was trained")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--estimate-shift", default=None, metavar="FILE", help="dev-clean only: save each method's shift")
    g.add_argument("--shift", default=None, metavar="FILE", help="also report every method with this shift removed")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out", default="timing_results.json")
    return p


def main(argv=None) -> dict:
    a = build_parser().parse_args(argv)
    subset = Path(a.root).resolve().name
    if a.estimate_shift:
        estimate_shift(np.zeros((1, 2)), subset)  # refuse before the long part
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device

    paths = {"base.en": a.base}
    for path in a.checkpoint:
        name = Path(path).parent.name or Path(path).stem
        while name in paths:
            name += "'"
        paths[name] = path
    keys = {name: model_key(path, a.short_mode) for name, path in paths.items()}
    for name, key in keys.items():
        how = "at real length" if key["short_mode"] == "variable" else "padded to 30 s"
        print(f"{name}: training step {key['step']}, short clips {how}, sha256 {key['sha256'][:12]}")

    ds = LibriSpeech(a.root)
    n = min(a.n, len(ds))
    short, groups = pick_utterances(ds, n, a.n_long if a.n_long is not None else max(1, n // 10), a.seed,
                                    skip=n if a.estimate_shift else 0)
    utterances = [ds.paths[i].stem for i in short]
    shift = load_shift(a.shift, keys, utterances) if a.shift else {}
    refs = load_references(a.alignments, ds)
    music = SoundFolder(a.music_dir) if a.music_dir else None
    noise = SoundFolder(a.noise_dir) if a.noise_dir else None

    methods = {}  # label -> (method, model, short clips at real length?)
    for name, path in paths.items():
        model = load_whisper(path, device=device)
        model.encoder.use_fast_attention()  # same output, faster on long clips
        variable = keys[name]["short_mode"] == "variable"
        methods[f"DTW {name}"] = ("DTW", model, variable)
        if model.ctc_head is not None:
            methods[f"CTC {name}"] = ("CTC", model, variable)

    tok = get_tokenizer()
    results: Dict[str, Dict[str, dict]] = {}
    measured = {}  # shift of every method on the clean clips
    for condition in ["clean"] if a.estimate_shift else condition_names(a.noise_dir):
        print(f"{condition} ...", flush=True)
        errors: Dict[str, list] = {label: [np.zeros((0, 2))] for label in methods}
        direct = [np.zeros((0, 2), dtype=bool)]  # see no_pause
        for clip in make_clips(condition, ds, refs, short, groups, a.seed, music, noise):
            direct.append(no_pause(clip))
            for label, (method, model, variable) in methods.items():
                times = time_words(method, model, tok, clip, variable or condition == LONG, device)
                errors[label].append(signed_errors(clip, times))
        results[condition] = {}
        for label in methods:
            e = np.concatenate(errors[label])
            if a.estimate_shift:
                measured[label] = estimate_shift(e, subset)
            versions = {label: e}
            if label in shift and condition != LONG:
                versions[f"{label} (shifted)"] = e - [shift[label]["start"], shift[label]["end"]]
            for row, v in versions.items():
                for suffix, keep in (("", np.ones(v.shape, dtype=bool)), (", no pause", np.concatenate(direct))):
                    if keep.any(axis=0).all():  # at least one start and one end to score
                        results[condition][row + suffix] = score(v, keep)

    results = {c: r for c, r in results.items() if r}
    print(format_table(results))
    settings = {"subset": subset, "n": len(short), "n_long": len(groups), "seed": a.seed, "device": device,
                "models": keys, "music_dir": a.music_dir, "noise_dir": a.noise_dir, "shift": shift,
                "utterances": utterances}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, **settings}, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    if a.estimate_shift:
        saved = {"estimated_on": subset, "models": keys, "shift": measured, "n": a.n, "seed": a.seed,
                 "utterances": utterances}
        Path(a.estimate_shift).write_text(json.dumps(saved, indent=2), encoding="utf-8")
        print(f"wrote {a.estimate_shift}")
    return results


if __name__ == "__main__":
    main()
