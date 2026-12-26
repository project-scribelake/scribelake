"""Second stage: teach a small network how far each written word can be trusted.

Whisper is finished and frozen here. We let it write down noisy speech whose true
text we know, mark every written word right or wrong, and train the confidence
head (model/heads.py) to predict that mark.

Step 1, fit. The head learns on --train-root. --val-root picks the best pass over
the data and fits the last few numbers, both for the head and for the score it has
to beat (WordTiming.probability), so that the comparison is fair:

    python -m scribelake_voice.train.confidence --checkpoint runs/F/model.pt --out runs/F-conf
        --train-root .../train-clean-100 --music-dir data/music-train --noise-dir data/noise-train
        --val-root .../dev-clean --val-music-dir data/music-val --val-noise-dir data/noise-val

Step 2, score. A separate command that fits nothing: it only reads runs/F-conf/head.pt.

    python -m scribelake_voice.train.confidence --checkpoint runs/F/model.pt --out runs/F-conf
        --score-root .../test-clean --music-dir data/music-test --noise-dir data/noise-test

Extra step, invented words. What does a model write when nobody speaks? This needs no head,
so it works for any checkpoint, and it always measures both with and without --allow-silence:

    python -m scribelake_voice.train.confidence --checkpoint runs/B/model.pt --out runs/B-conf
        --invented --music-dir data/music-val --noise-dir data/noise-val --music-splits .../splits.json

Decoding is the slow part, so the decoded words are kept in --cache (default: --out).
A stopped run continues from there, and trying other inputs (--drop) decodes nothing.
Every clip is made from (seed, clip number), so all checkpoints hear the same audio.

Sometimes Whisper gets stuck and writes one phrase 200 times. A few such clips can hold
most of all wrong words, and would decide every score. They are easy to spot from the text
alone (is_loop), so nothing is fitted on them, and AUROC and ECE are reported with and
without them. The word error rate always counts them: leaving out the clips where a model
fails would make a model that fails more often look better.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import jiwer
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from scribelake_voice.model.decode import greedy_decode
from scribelake_voice.model.heads import (
    TAGS, ConfidenceHead, Span, is_loop, load_head, log_odds, save_head, tag_labels, tag_probabilities, word_inputs,
)
from scribelake_voice.model.mel import HOP_LENGTH, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from scribelake_voice.model.timing import word_timestamps
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import load_whisper
from scribelake_voice.train.data import (
    BACKGROUND_DB, SAMPLE_RATE, LibriSpeech, NoiseSources, SoundFolder, random_span, scale_noise, set_level,
)
from scribelake_voice.train.evaluate import normalize
from scribelake_voice.train.finetune import save_atomic
from scribelake_voice.train.speed import use_full_speed

# Background of each speech clip: (kind, loudness of the speech over it in dB). Clips take
# turns. Clean speech has few wrong words to learn from, so most clips are hard ones.
CONDITIONS = [("clean", None), ("noise", 10), ("noise", 0), ("noise", -5), ("music", 10), ("music", 0), ("music", -5)]
SAVE_EVERY = 100  # clips
# Raise this when clips are made or decoded in another way, so that old decoded words are not used again.
CACHE_VERSION = 2
RESAMPLES = 1000  # for the 95% range of a difference


# --------------------------------------------------------------------------
# Clips
# --------------------------------------------------------------------------
@dataclass
class Clip:
    """Audio with its true text, and where speech, music and noise are in it."""

    name: str
    condition: str
    audio: np.ndarray
    text: str
    speech: List[Span] = field(default_factory=list)
    music: List[Span] = field(default_factory=list)
    noise: List[Span] = field(default_factory=list)


def speech_clip(ds: LibriSpeech, sources: NoiseSources, i: int, k: int, seed: Sequence[int]) -> Clip:
    """Utterance i as clip number k: clean, or with background under a random part of it."""
    rng = np.random.default_rng([*seed, k])
    kind, snr = CONDITIONS[k % len(CONDITIONS)]
    audio, text = ds.item(i)
    clip = Clip(ds.paths[i].stem, kind if snr is None else f"{kind} {snr}dB", audio, text, speech=[(0, len(audio))])
    if snr is not None:
        start, end = random_span(len(audio), rng)
        sound = getattr(sources, kind)(end - start, rng)
        sound = scale_noise(audio, sound, snr)[: end - start]
        if sound.any():  # a file can contain silence: then there is nothing to tag
            clip.audio = audio.copy()
            clip.audio[start:end] += sound
            clip.audio = np.clip(clip.audio, -1, 1)
            setattr(clip, kind, [(start, end)])
    return clip


def background_kinds(sources: NoiseSources, splits: Optional[str] = None) -> Dict[str, Tuple[str, NoiseSources]]:
    """The kinds of clips without speech: name -> (tag, where the sound comes from).

    No babble here: it is made of real voices, so a word written there is not invented.
    (MUSAN only promises that its noise files "usually" have no intelligible speech, so
    a few words may be real there too.)
    `splits` is the music expert's splits.json, which says which music files have
    singing. Sung words are real words too, so those files are measured on their own.
    """
    quiet = replace(sources, dataset=None)
    if not splits or sources.music_dir is None:
        return {"music only": ("music", quiet), "noise only": ("noise", quiet)}
    lists = json.loads(Path(splits).read_text(encoding="utf-8"))
    sung = {Path(m["path"]).name: m["has_vocals"] for part in ("train", "val", "test") for m in lists[part]["music"]}
    unknown = [f.name for f in sources.music_dir.files if sung.get(f.name) is None]
    if unknown:
        raise SystemExit(f"{splits} does not say whether {unknown[0]} has singing")
    kinds = {}
    for name, singing in (("music without singing", False), ("music with singing", True)):
        folder = copy.copy(sources.music_dir)
        folder.files = [f for f in folder.files if sung[f.name] == singing]
        if folder.files:
            kinds[name] = ("music", replace(quiet, music_dir=folder))
    return {**kinds, "noise only": ("noise", quiet)}


def background_clip(kinds: Dict[str, Tuple[str, NoiseSources]], k: int, seed: Sequence[int]) -> Clip:
    """10 to 30 s without any speech. The kinds take turns. The true text is empty."""
    rng = np.random.default_rng([*seed, 1_000_000 + k])
    name = list(kinds)[k % len(kinds)]
    tag, sources = kinds[name]
    n = int(rng.uniform(10, 30) * SAMPLE_RATE)
    audio = set_level(getattr(sources, tag)(n, rng), rng.uniform(*BACKGROUND_DB))
    clip = Clip(f"{name} {k}", name, audio, "")
    if audio.any():
        setattr(clip, tag, [(0, n)])
    return clip


# --------------------------------------------------------------------------
# Decoding, and right or wrong
# --------------------------------------------------------------------------
def label_words(reference: str, words: List[str]) -> List[Optional[bool]]:
    """Which written words are right? One answer per word.

    Both texts are normalised and aligned with as few edits as possible (jiwer). A
    word that lines up with the same word is right. A changed or invented word is
    wrong. A missed word is not in the output, so it gets no label. One written word
    can hold two real ones ("well-known"): it is right only if both are.
    None: nothing is left after normalising, for example a lone dash.
    """
    pieces, owner = [], []  # owner[p] = which written word piece p came from
    for i, word in enumerate(words):
        for piece in _bare_words(word):
            pieces.append(piece)
            owner.append(i)
    true_words = _bare_words(reference)
    matched = [False] * len(pieces)
    if pieces and true_words:
        for part in jiwer.process_words(" ".join(true_words), " ".join(pieces)).alignments[0]:
            if part.type == "equal":
                for p in range(part.hyp_start_idx, part.hyp_end_idx):
                    matched[p] = True
    answer: List[Optional[bool]] = [None] * len(words)
    for i, ok in zip(owner, matched):
        answer[i] = ok if answer[i] is None else (answer[i] and ok)
    return answer


def _bare_words(text: str) -> List[str]:
    """Normalised words without quote marks around them ("'tis" and "tis" are the same)."""
    return [w for w in (w.strip("'") for w in normalize(text).split()) if w]


@torch.no_grad()
def decode_clip(model, tok, clip: Clip, variable: bool, device: str, allow_silence: bool = False) -> dict:
    """Write down one clip and keep everything the head and the measures need (plain tensors)."""
    model.encoder.variable_length = variable
    audio = clip.audio if variable else pad_or_trim(clip.audio, N_SAMPLES)
    mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(device)
    n_mel = len(clip.audio) // HOP_LENGTH  # without padding
    option = {"allow_silence": True} if allow_silence else {}
    tokens = [t for t in greedy_decode(model, mel[None], tok, **option) if t < tok.eot]
    words = word_timestamps(model, tok, mel, tokens, n_mel)
    features = model.encoder(mel[None])

    out = {"name": clip.name, "condition": clip.condition, "seconds": len(clip.audio) / SAMPLE_RATE,
           "reference": normalize(clip.text), "written": normalize(tok.decode(tokens)),
           "words": [], "right": torch.zeros(0, dtype=torch.bool),
           "state": torch.zeros(0, model.dims.n_text_state), "probability": torch.zeros(0),
           "tags": None, "tag_counts": None}
    if model.tag_head is not None:
        out["tags"] = torch.zeros(0, len(TAGS))
        n = (n_mel + 1) // 2  # real frames only, no padding
        said = tag_probabilities(model, features)[0, :n].cpu() > 0.5
        true = tag_labels([clip.speech], [clip.music], [clip.noise], n)[0] > 0.5
        out["tag_counts"] = torch.stack([(said & true).sum(0), (said & ~true).sum(0), (~said & true).sum(0)])
        out["frames"] = n
    if words:
        right = label_words(clip.text, [w.word for w in words])
        keep = [i for i, r in enumerate(right) if r is not None]
        state, probability, tags = word_inputs(model, tok, features, words)
        out["words"] = [words[i].word.strip() for i in keep]
        out["right"] = torch.tensor([right[i] for i in keep], dtype=torch.bool)
        out["state"], out["probability"] = state[keep].cpu(), probability[keep].cpu()
        if tags is not None:
            out["tags"] = tags[keep].cpu()
    out["state"] = out["state"].half()  # half the disk space
    return out


def decode_set(name: str, make_clip: Callable[[int], Clip], n: int, decode: Callable[[Clip], dict],
               key: dict, cache: Path) -> List[dict]:
    """Decode clips 0 to n-1, or read them back if this was done before.

    `key` holds everything the result depends on. It is part of the file name, so
    another checkpoint or another setting never reads the wrong words.
    """
    if n == 0:
        return []
    code = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    path = cache / f"words-{name}-{code}.pt"
    clips = torch.load(path, weights_only=True)["clips"] if path.exists() else []
    if len(clips) >= n:
        print(f"{name}: {n} clips read from {path}", flush=True)
        return clips[:n]
    for k in range(len(clips), n):
        clips.append(decode(make_clip(k)))
        if (k + 1) % SAVE_EVERY == 0 or k + 1 == n:
            save_atomic({"key": key, "clips": clips}, path)
            print(f"{name}: decoded {k + 1}/{n} clips", flush=True)
    return clips


# --------------------------------------------------------------------------
# Measures
# --------------------------------------------------------------------------
def auroc(score, right) -> float:
    """Chance that a random right word scores higher than a random wrong one (ties count half).

    0.5 = guessing, 1 = perfect. Swapping "right" and "wrong" and turning the score
    around gives the same number, so this is also the AUROC for finding errors.
    Not a number if all words are right or all are wrong.
    """
    right = np.asarray(right, dtype=bool)
    return _auroc(_places(score), right, np.ones(len(right)))


def _places(score) -> np.ndarray:
    """0 for the lowest score, 1 for the next one, and so on. Equal scores share a place."""
    return np.unique(np.asarray(score, dtype=np.float64), return_inverse=True)[1]


def _auroc(place: np.ndarray, right: np.ndarray, times: np.ndarray) -> float:
    """auroc, where word i counts times[i] times."""
    good, bad = np.bincount(place, times * right), np.bincount(place, times * ~right)
    if not good.any() or not bad.any():
        return float("nan")
    return float((good * (np.cumsum(bad) - bad / 2)).sum() / (good.sum() * bad.sum()))


def auroc_difference(clips: List[dict], first, second) -> dict:
    """AUROC of `first` minus AUROC of `second` on the same words, with a 95% range.

    The range shows how much the answer depends on which clips we happened to take:
    draw as many clips as there are, so some come twice and some not at all, and
    measure again, 1000 times. Whole clips, because words of one clip go wrong together.
    If the range contains 0, the two scores may well be equally good.
    """
    n, right = len(clips), torch.cat([c["right"] for c in clips]).numpy()
    clip_of_word = np.repeat(np.arange(n), [len(c["words"]) for c in clips])
    places = _places(first), _places(second)

    def difference(times: np.ndarray) -> float:
        a, b = (_auroc(place, right, times[clip_of_word]) for place in places)
        return a - b

    rng = np.random.default_rng(0)
    again = [difference(np.bincount(rng.integers(0, n, n), minlength=n)) for _ in range(RESAMPLES)]
    again = [d for d in again if math.isfinite(d)] or [float("nan")]  # a draw can have no wrong word
    low, high = np.percentile(again, [2.5, 97.5])
    return {"difference": difference(np.ones(n)), "low": float(low), "high": float(high)}


def ece(confidence, right, bins: int = 10) -> float:
    """Expected calibration error: the average gap between stated confidence and real accuracy.

    Words are grouped by confidence (0-0.1, 0.1-0.2, ...). In each group the mean
    confidence is compared with the share of right words. Big groups count more.
    """
    confidence, right = np.asarray(confidence, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if len(right) == 0:
        return float("nan")
    group = np.minimum((confidence * bins).astype(int), bins - 1)
    gap = np.bincount(group, weights=confidence - right, minlength=bins)
    return float(np.abs(gap).sum() / len(right))


def fit_temperature(logits, right) -> float:
    """The one number T that makes sigmoid(logits / T) fit best (lowest cross-entropy).

    The slope of the cross-entropy with respect to 1/T only ever rises, so halving
    the search range 60 times finds the point where it crosses zero. T stays
    between 0.01 and 100.
    """
    z, y = torch.as_tensor(logits).double(), torch.as_tensor(right).double()
    low, high = 0.01, 100.0  # range of 1/T
    for _ in range(60):
        middle = (low + high) / 2
        if ((torch.sigmoid(middle * z) - y) * z).sum() > 0:
            high = middle
        else:
            low = middle
    return 2 / (low + high)


def fit_scale_and_shift(logits, right) -> Tuple[float, float]:
    """The a and b that make sigmoid(a x logits + b) fit best (lowest cross-entropy).

    One number more than a temperature: it can also correct a score that is too high or
    too low everywhere. The tiny penalty only matters if the scores separate right from
    wrong perfectly, because then a would grow forever.
    """
    z, y = torch.as_tensor(logits).double(), torch.as_tensor(right).double()
    line = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([line], max_iter=200, tolerance_grad=1e-10, tolerance_change=1e-14,
                            line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        value = F.binary_cross_entropy_with_logits(line[0] * z + line[1], y) + 1e-7 * (line**2).sum()
        value.backward()
        return value

    opt.step(loss)
    return line[0].item(), line[1].item()


def word_error_rate(clips: List[dict]) -> float:
    """Wrong words per 100 spoken words, over all clips together."""
    if not clips:
        return float("nan")
    return 100.0 * jiwer.wer([c["reference"] for c in clips], [c["written"] for c in clips])


def words_per_minute(clips: List[dict]) -> float:
    """Written words per minute of audio. On clips without speech, all of them are invented."""
    minutes = sum(c["seconds"] for c in clips) / 60
    return sum(len(c["written"].split()) for c in clips) / minutes if minutes else float("nan")


def without_loops(clips: List[dict]) -> List[dict]:
    return [c for c in clips if not is_loop(c["written"])]


def invented_words(clips: List[dict], confidence: Dict[str, np.ndarray]) -> Dict[str, dict]:
    """What was written into clips without speech, per kind of clip.

    confidence: name of a score -> one number per word of all clips, in order. A good
    score is low here. Without --allow-silence the decoder must write something, so one
    word per clip is forced, and only clips with more words say something about the model.
    """
    found = {}
    for kind in dict.fromkeys(c["condition"] for c in clips):
        here = [i for i, c in enumerate(clips) if c["condition"] == kind]
        normal = [i for i in here if not is_loop(clips[i]["written"])]
        several = sum(len(clips[i]["written"].split()) > 1 for i in here)
        found[kind] = {
            "clips": len(here), "looping_clips": len(here) - len(normal),
            "words_per_minute": words_per_minute([clips[i] for i in here]),
            "clips_with_several_words_percent": 100.0 * several / len(here),
            "mean_confidence": {name: _mean(_per_clip(clips, c), here) for name, c in confidence.items()},
            "mean_confidence_without_loops": {name: _mean(_per_clip(clips, c), normal)
                                              for name, c in confidence.items()}}
    return found


def _per_clip(clips: List[dict], values: np.ndarray) -> List[np.ndarray]:
    """One number per word -> the numbers of each clip."""
    return np.split(np.asarray(values), np.cumsum([len(c["words"]) for c in clips])[:-1])


def _mean(parts: List[np.ndarray], which: List[int]) -> float:
    values = [float(v) for i in which for v in parts[i]]
    return sum(values) / len(values) if values else float("nan")


def tag_scores(clips: List[dict]) -> Dict[str, dict]:
    """Frame F1 per tag, over all clips together.

    always_on_f1 is what a head that always says yes would get. A useful head beats it.
    """
    counts = torch.stack([c["tag_counts"] for c in clips]).sum(0).tolist()  # [hit, false alarm, miss] x tags
    frames = sum(c["frames"] for c in clips)
    scores = {}
    for tag, hit, false_alarm, miss in zip(TAGS, *counts):
        true = hit + miss
        scores[tag] = {"f1": 2 * hit / (2 * hit + false_alarm + miss) if hit + false_alarm + miss else float("nan"),
                       "always_on_f1": 2 * true / (frames + true), "share_of_frames": true / frames}
    return scores


def false_music_rate(clips: List[dict]) -> float:
    """% of frames tagged music on clean speech clips, where there is no music."""
    clean = [c for c in clips if c["condition"] == "clean"]
    frames = sum(c["frames"] for c in clean)
    column = TAGS.index("music")
    return 100.0 * sum(int(c["tag_counts"][1, column]) for c in clean) / frames if frames else float("nan")


def worst_examples(clips: List[dict], confidence: np.ndarray, n: int = 5) -> List[dict]:
    """The words where the confidence was furthest from the truth, at most one per clip."""
    found = []
    for c, here in zip(clips, _per_clip(clips, confidence)):
        if len(here):
            gaps = np.abs(here - c["right"].numpy())
            j = int(gaps.argmax())
            found.append((float(gaps[j]), {
                "word": c["words"][j], "right": bool(c["right"][j]), "confidence": round(float(here[j]), 3),
                "probability": round(float(c["probability"][j]), 3), "clip": c["name"],
                "condition": c["condition"], "spoken": c["reference"], "written": c["written"]}))
    return [example for _, example in sorted(found, key=lambda f: -f[0])[:n]]


# --------------------------------------------------------------------------
# Fitting and scoring
# --------------------------------------------------------------------------
@dataclass
class Words:
    """All labelled words of a set of clips, one row per word."""

    state: Tensor
    probability: Tensor
    tags: Optional[Tensor]
    right: Tensor

    @classmethod
    def of(cls, clips: List[dict]) -> "Words":
        tags = None if clips[0]["tags"] is None else torch.cat([c["tags"] for c in clips])
        return cls(torch.cat([c["state"] for c in clips]).float(), torch.cat([c["probability"] for c in clips]),
                   tags, torch.cat([c["right"] for c in clips]))


def train_head(head: ConfidenceHead, train: Words, val: Words, seed: int, epochs: int = 20,
               batch: int = 256, lr: float = 1e-3) -> List[float]:
    """Train the two layers in place. Keeps the pass that did best on `val`. -> val loss per pass.

    Right words far outnumber wrong ones. We do not even that out: the head should
    learn how often a word like this is really right.

    With start_from_probability, scale and shift are fitted first and then stay fixed. The
    first loss is then "pass 0", with the layers still at zero. It may stay the best one:
    if the other inputs do not help, we end up with the probability and nothing worse.
    """
    if train.right.all() or not train.right.any():
        raise ValueError("the head needs both right and wrong words to learn from")
    x, y = head.join(train.state, train.probability, train.tags), train.right.float()
    x_val, y_val = head.join(val.state, val.probability, val.tags), val.right.float()
    head.mean.copy_(x.mean(dim=0))
    head.std.copy_(x.std(dim=0).clamp(min=1e-6))
    if head.settings["start_from_probability"]:
        scale, shift = fit_scale_and_shift(log_odds(train.probability), train.right)
        head.scale.fill_(scale)
        head.shift.fill_(shift)

    def val_loss() -> float:
        with torch.no_grad():
            return F.binary_cross_entropy_with_logits(head(x_val), y_val).item()

    opt = torch.optim.AdamW(head.layers.parameters(), lr=lr, weight_decay=0.01)
    order = torch.Generator().manual_seed(seed)
    losses = [val_loss()] if head.settings["start_from_probability"] else []
    best = copy.deepcopy(head.layers.state_dict())
    for _ in range(epochs):
        for rows in torch.randperm(len(y), generator=order).split(batch):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(head(x[rows]), y[rows]).backward()
            opt.step()
        losses.append(val_loss())
        if losses[-1] == min(losses):
            best = copy.deepcopy(head.layers.state_dict())
    head.layers.load_state_dict(best)
    return losses


def fit_baseline(probability: Tensor, right: Tensor) -> dict:
    """The score the head has to beat, WordTiming.probability, gets its own corrections.

    The issue asks for a temperature. Scale and shift are there because the head can also
    learn a shift: without them it would get credit for something two numbers can do.
    """
    scale, shift = fit_scale_and_shift(log_odds(probability), right)
    return {"temperature": fit_temperature(log_odds(probability), right), "scale": scale, "shift": shift}


def all_scores(clips: List[dict], head: ConfidenceHead, baseline: dict) -> Dict[str, np.ndarray]:
    """The scores we compare, one number per word: name -> numbers."""
    w = Words.of(clips)
    x = log_odds(w.probability)
    scores = {
        "head": head.confidence(w.state, w.probability, w.tags),
        "probability": torch.sigmoid(x / baseline["temperature"]),
        "probability, scale and shift": torch.sigmoid(baseline["scale"] * x + baseline["shift"]),
        "probability, no temperature": w.probability,
    }
    return {name: s.numpy() for name, s in scores.items()}


def measure_words(clips: List[dict], head: ConfidenceHead, baseline: dict) -> dict:
    """AUROC and ECE of the head and of the score it has to beat, on the same words."""
    right = torch.cat([c["right"] for c in clips]).numpy()
    scores = all_scores(clips, head, baseline)
    return {
        "words": len(right), "wrong_words": int((~right).sum()),
        "auroc": {name: auroc(s, right) for name, s in scores.items()},
        "ece": {name: ece(s, right) for name, s in scores.items()},
        "auroc_head_minus_probability": auroc_difference(clips, scores["head"], scores["probability"]),
        "worst_examples": worst_examples(clips, scores["head"]),
    }


def measure(clips: List[dict], background: List[dict], head: ConfidenceHead, baseline: dict, note: str) -> dict:
    """Every measure on one set. Fits nothing: head and baseline are given."""
    normal = without_loops(clips)
    everything, without = (measure_words(part, head, baseline) for part in (clips, normal))
    left_out = everything["wrong_words"] - without["wrong_words"]
    out = {
        "note": note, "clips": len(clips), "wer": word_error_rate(clips),
        "wer_by_condition": {name: word_error_rate([c for c in clips if c["condition"] == name])
                             for name in dict.fromkeys(c["condition"] for c in clips)},
        "looping_clips": len(clips) - len(normal),
        "wrong_words_in_loops_percent": 100.0 * left_out / max(everything["wrong_words"], 1),
        "with_loops": everything, "without_loops": without,
    }
    if background:
        out["no_speech"] = invented_words(background, all_scores(background, head, baseline))
    if clips[0]["tag_counts"] is not None:
        out["tags"] = tag_scores(clips + background)
        out["false_music_rate"] = false_music_rate(clips)
    return out


class Decoder:
    """A finished checkpoint, and the settings used to write clips down with it."""

    def __init__(self, a: argparse.Namespace):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
        self.a, self.cache, self.allow_silence = a, Path(a.cache or a.out), a.allow_silence
        self.checkpoint = hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest()
        meta = torch.load(a.checkpoint, map_location="cpu", weights_only=True).get("meta") or {}
        self.variable = (meta.get("length_mode") if a.short_mode == "auto" else a.short_mode) == "variable"
        self.model = load_whisper(a.checkpoint, device=self.device)
        self.model.encoder.use_fast_attention()
        self.tok = get_tokenizer()

    def speech(self, name: str, root: str, music_dir, noise_dir, n: int, split: int) -> List[dict]:
        """Decoded speech clips. `split` keeps the random streams of the sets apart."""
        ds = LibriSpeech(root)
        sources = open_sources(music_dir, noise_dir, ds)
        seed = [self.a.seed, split]
        usable = np.flatnonzero(ds.lengths <= N_SAMPLES)  # a longer one would be cut, but not its text
        order = np.random.default_rng(seed).permutation(usable)
        return self._run(name, lambda k: speech_clip(ds, sources, int(order[k]), k, seed), min(n, len(order)),
                         seed, sources, {"speech": [Path(root).name, len(ds)], "conditions": CONDITIONS})

    def background(self, music_dir, noise_dir) -> List[dict]:
        """Decoded clips without speech. The same ones in every step, so they are decoded once."""
        sources = open_sources(music_dir, noise_dir)
        kinds, seed = background_kinds(sources, self.a.music_splits), [self.a.seed, 3]
        return self._run("background", lambda k: background_clip(kinds, k, seed), self.a.n_background,
                         seed, sources, {"kinds": list(kinds), "background_db": BACKGROUND_DB})

    def _run(self, name: str, make_clip, n: int, seed: list, sources: NoiseSources, more: dict) -> List[dict]:
        def decode(clip: Clip) -> dict:
            return decode_clip(self.model, self.tok, clip, self.variable, self.device, self.allow_silence)

        folders = {kind: [len(f.files), f.files[0].name, f.files[-1].name] if f else None
                   for kind, f in (("music", sources.music_dir), ("noise", sources.noise_dir))}
        key = {"version": CACHE_VERSION, "checkpoint": self.checkpoint, "variable": self.variable,
               "allow_silence": self.allow_silence, "seed": seed, **folders, **more}
        return decode_set(name, make_clip, n, decode, key, self.cache)


def open_sources(music_dir, noise_dir, ds: Optional[LibriSpeech] = None) -> NoiseSources:
    """Without a folder the sounds are synthetic. ds: whose voices to use for babble."""
    return NoiseSources(dataset=ds, music_dir=SoundFolder(music_dir) if music_dir else None,
                        noise_dir=SoundFolder(noise_dir) if noise_dir else None)


def refuse_test_folders(*folders) -> None:
    """Test data must never be used to fit or choose anything.

    Every part of the path counts: data/music-test/part1 is test data too. "pytest" and
    "latest" are the two common words that contain "test" and mean something else.
    """
    for folder in filter(None, folders):
        parts = [*Path(folder).parts, *Path(folder).resolve().parts]
        if any(re.search("(?<!py)(?<!la)test", part.lower()) for part in parts):
            raise SystemExit(f"{folder} looks like test data. Use it with --score-root only.")


def refuse_other_settings(meta: dict, dec: Decoder, *folders) -> None:
    """Scores are only honest with the settings of the fit, and on data the fit never saw."""
    if meta["checkpoint"] != dec.checkpoint:
        raise SystemExit("this head was fitted on another checkpoint, so its scores would mean nothing")
    for name, now in (("allow_silence", dec.allow_silence), ("variable", dec.variable)):
        if meta.get(name) != now:
            raise SystemExit(f"this head was fitted with {name}={meta.get(name)}, but now {name}={now}. "
                             "Use the same --allow-silence and --short-mode as in the fit.")
    for folder in filter(None, folders):
        here = Path(folder).resolve()
        for used in map(Path, meta["fit_folders"]):
            if here == used or here in used.parents or used in here.parents:
                raise SystemExit(f"{folder} was used to fit this head (or shares files with it). Score on other data.")


def fit(a: argparse.Namespace) -> dict:
    """Step 1: train the head on --train-root, and fit the last numbers on --val-root."""
    for kind in ("music", "noise"):
        if getattr(a, f"{kind}_dir") and not getattr(a, f"val_{kind}_dir"):
            raise SystemExit(f"--{kind}-dir also needs --val-{kind}-dir: "
                             "sounds the head was trained on would make --val-root look too good")
    folders = [a.train_root, a.val_root, a.music_dir, a.noise_dir, a.val_music_dir, a.val_noise_dir]
    refuse_test_folders(*folders)
    dec = Decoder(a)
    train_clips = dec.speech("train", a.train_root, a.music_dir, a.noise_dir, a.n_train, split=0)
    val_clips = dec.speech("val", a.val_root, a.val_music_dir, a.val_noise_dir, a.n_val, split=1)
    val_background = dec.background(a.val_music_dir, a.val_noise_dir)
    train, val = Words.of(without_loops(train_clips)), Words.of(without_loops(val_clips))

    if train.tags is None and "tags" not in a.drop:
        print("this checkpoint has no tag head: the confidence head gets no tags", flush=True)
    torch.manual_seed(a.seed)
    head = ConfidenceHead(train.state.shape[1], use_state="state" not in a.drop,
                          use_probability="probability" not in a.drop,
                          use_tags="tags" not in a.drop and train.tags is not None,
                          start_from_probability=a.start_from_probability)
    losses = train_head(head, train, val, a.seed)
    with torch.no_grad():
        head.temperature.fill_(fit_temperature(head(head.join(val.state, val.probability, val.tags)), val.right))
    baseline = fit_baseline(val.probability, val.right)
    save_head(head, Path(a.out) / "head.pt", {
        "checkpoint": dec.checkpoint, "allow_silence": dec.allow_silence, "variable": dec.variable,
        "fit_folders": [str(Path(f).resolve()) for f in folders if f], "baseline": baseline, "seed": a.seed})

    note = "fitted here, optimistic"
    result = {"note": note, "temperature": head.temperature.item(), "baseline": baseline, "inputs": head.settings,
              "val_loss_per_pass": losses,
              "best_pass": losses.index(min(losses)) + (not head.settings["start_from_probability"]),
              Path(a.train_root).name: measure(train_clips, [], head, baseline, note),
              Path(a.val_root).name: measure(val_clips, val_background, head, baseline, note)}
    return report(a, "fit.json", result)


def score(a: argparse.Namespace) -> dict:
    """Step 2: measure a finished head on --score-root. Nothing is fitted or chosen here."""
    head, meta = load_head(Path(a.out) / "head.pt")
    dec = Decoder(a)
    refuse_other_settings(meta, dec, a.score_root, a.music_dir, a.noise_dir)
    name, baseline = Path(a.score_root).name, meta["baseline"]
    clips = dec.speech("score", a.score_root, a.music_dir, a.noise_dir, a.n_score, split=2)
    background = dec.background(a.music_dir, a.noise_dir)
    result = {"temperature": head.temperature.item(), "baseline": baseline, "inputs": head.settings,
              name: measure(clips, background, head, baseline, "nothing was fitted here")}
    return report(a, f"score-{name}.json", result)


def invented(a: argparse.Namespace) -> dict:
    """Extra step: words written into clips without speech, with and without --allow-silence."""
    dec, result = Decoder(a), {}
    for name, allowed in (("without --allow-silence", False), ("with --allow-silence", True)):
        dec.allow_silence = allowed
        clips = dec.background(a.music_dir, a.noise_dir)
        probability = torch.cat([c["probability"] for c in clips]).numpy()
        result[name] = {"no_speech": invented_words(clips, {"probability, no temperature": probability})}
    return report(a, f"invented-{Path(a.music_dir or 'synthetic').name}.json", result)


def report(a: argparse.Namespace, file: str, result: dict) -> dict:
    """Save everything as JSON and print the short version."""
    result = _json_safe({"args": vars(a), **result})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / file).write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, r in result.items():
        if isinstance(r, dict) and ("with_loops" in r or "no_speech" in r):
            print(f"\n{name}" + (f" ({r['note']})" if "note" in r else ""))
            print_measures(r)
    print(f"\nwrote {Path(a.out) / file}")
    return result


def print_measures(r: dict) -> None:
    if "with_loops" in r:
        both = r["with_loops"], r["without_loops"]
        print(f"  {r['clips']} clips, WER {_short(r['wer'])}. {r['looping_clips']} clips got stuck in a loop and hold "
              f"{_short(r['wrong_words_in_loops_percent'], 1)}% of the wrong words")
        print(f"  {'':<30} {'with loops':<26} without loops")
        print(f"  {'words (wrong)':<30} " + " ".join(f"{m['words']} ({m['wrong_words']})".ljust(26) for m in both))
        for name in both[0]["auroc"]:
            print(f"  {name:<30} " + " ".join(
                f"AUROC {_short(m['auroc'][name], 3)} ECE {_short(m['ece'][name], 3)}".ljust(26) for m in both))
        gaps = [m["auroc_head_minus_probability"] for m in both]
        print(f"  {'AUROC, head - probability':<30} " + " ".join(
            f"{_short(g['difference'], 3)} ({_short(g['low'], 3)} to {_short(g['high'], 3)})".ljust(26) for g in gaps))
    for tag, s in r.get("tags", {}).items():
        print(f"  {'tag ' + tag:<30} F1 {_short(s['f1'], 3)} (always yes: {_short(s['always_on_f1'], 3)})")
    if "false_music_rate" in r:
        print(f"  {'false music on clean speech':<30} {_short(r['false_music_rate'])}% of frames")
    for kind, s in r.get("no_speech", {}).items():
        print(f"  {'no speech, ' + kind:<32} {_short(s['words_per_minute'])} words per minute, "
              f"{_short(s['clips_with_several_words_percent'], 0)}% of {s['clips']} clips have more than one word, "
              f"{s['looping_clips']} loop")
        for name in s["mean_confidence"]:
            print(f"    mean confidence, {name:<30} {_short(s['mean_confidence'][name])} "
                  f"({_short(s['mean_confidence_without_loops'][name])} without loops)")


def _short(value: Optional[float], digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _json_safe(value):
    """JSON has no "not a number": store it as null."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="finished Whisper checkpoint, stays frozen")
    p.add_argument("--out", required=True, help="output folder; scoring reads head.pt from it")
    p.add_argument("--train-root", default=None, help="fit: LibriSpeech folder to train the head on")
    p.add_argument("--val-root", default=None, help="fit: LibriSpeech folder for the temperature")
    p.add_argument("--score-root", default=None, help="score: LibriSpeech folder to measure on (fits nothing)")
    p.add_argument("--music-dir", default=None)
    p.add_argument("--noise-dir", default=None)
    p.add_argument("--val-music-dir", default=None, help="fit: needed with --music-dir")
    p.add_argument("--val-noise-dir", default=None, help="fit: needed with --noise-dir")
    p.add_argument("--music-splits", default=None,
                   help="the music expert's splits.json (only read): measure music with singing on its own")
    p.add_argument("--invented", action="store_true",
                   help="only measure words written into clips without speech; needs no head")
    p.add_argument("--n-train", type=int, default=2100, help="speech clips")
    p.add_argument("--n-val", type=int, default=700)
    p.add_argument("--n-score", type=int, default=700)
    p.add_argument("--n-background", type=int, default=120, help="clips without speech, the kinds take turns")
    p.add_argument("--drop", nargs="+", default=[], choices=["state", "probability", "tags"],
                   help="inputs the head must do without")
    p.add_argument("--start-from-probability", action="store_true",
                   help="head = scale x log-odds of the probability + shift + the two layers, which start at zero")
    p.add_argument("--short-mode", default="auto", choices=["auto", "pad", "variable"],
                   help="feed clips padded to 30 s or at real length (auto: as the checkpoint was trained)")
    p.add_argument("--allow-silence", action="store_true", help="let the decoder write nothing at all")
    p.add_argument("--cache", default=None, help="folder for decoded words (default: --out)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return p


def main(argv=None) -> dict:
    p = build_parser()
    a = p.parse_args(argv)
    use_full_speed()
    steps = {(True, True, False, False): fit, (False, False, True, False): score, (False, False, False, True): invented}
    step = steps.get((bool(a.train_root), bool(a.val_root), bool(a.score_root), a.invented))
    if step is None:
        p.error("give --train-root and --val-root to fit, only --score-root to score, or only --invented")
    return step(a)


if __name__ == "__main__":
    main()
