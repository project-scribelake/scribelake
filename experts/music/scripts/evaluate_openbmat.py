r"""Test the music expert on OpenBMAT: 27 hours of real TV audio, labelled by three people.

    python scripts/evaluate_openbmat.py --data data/OpenBMAT.zip --checkpoint runs/ft2/best.pt \
        --compare runs/baseline2.json

Writes summary.json, per_file_results.json, metrics.csv and evaluation_report.md to
results/openbmat/. --data is the zip as downloaded, or the unpacked folder. It is only
read: a recording from the zip is copied to a temporary file, scored and deleted.
--compare names the result file of the original PANNs; it is then scored the same way.
--reuse-scores makes the report again from the saved scores, without running a model.
Access to OpenBMAT is restricted. Only per_file_results.json names recordings and holds their
labels, so do not share that file. The other three have totals only.

OpenBMAT is for TESTING ONLY. Nothing is chosen here: thresholds come from the checkpoint
and from the --compare file. These rules were fixed before the first run:

What the labels say. For every moment, whether there is music and how loud it is compared
with other sounds. There are no speech labels and no song names. So the script measures
WHEN music plays, not WHICH song it is, and it never reports a song accuracy.
  music        at least two of the three people heard music
  kind         the class that at least two of them chose
What the expert says. The segments of the normal inference pipeline (scribelake_music.
inference) in which music is on. Its times are compared with the labels as they are.
  timeline     every 10 ms counts once, all recordings together: precision, recall, F1 and
               the false positive rate (share of the time without music marked as music)
  segments     one label segment and one predicted segment match if they overlap with an
               IoU of 0.5 or more; the best one-to-one pairing counts. Label segments and
               gaps under 0.5 s are ignored, as the pipeline does with its own
  borders      predicted minus labelled time, for matched segments. Borders at the start
               or end of a recording are left out: the recording was cut there
  outcome      of each label segment: missed (nothing found), fragmented (two or more
               pieces), shortened (one piece, under 80% of it), or found
  false match  a predicted segment of which under 10% is music
Speech. It is ESTIMATED: "speech" where both models hear it, "no speech" where neither
does, "unclear" otherwise. Tables that use this are marked, and they are not ground truth.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from scribelake_music.inference import MusicSpeechPredictor
from scribelake_music.inference import postprocessor as P
from scribelake_music.inference.audio_preprocessor import STEPS
from scribelake_music.inference.model_loader import find_checkpoint
from scribelake_music.inference.postprocessor import Decisions, to_result
from scribelake_music.model.cnn14 import DOWNSAMPLE
from scribelake_music.train import evaluate as E
from scribelake_music.train import metrics as M
from scribelake_music.train import openbmat as O

FORMAT = 1
OUT = Path(__file__).resolve().parents[1] / "results" / "openbmat"
AUDIOSET_NAMES = Path.home() / "panns_data" / "class_labels_indices.csv"  # put there by panns_inference
KINDS = ("music", "fg-music", "similar", "bg-music", "bgvl-music", "no-music")
KIND_TITLES = {"music": "Music, nothing else", "fg-music": "Music louder than the rest", "similar": "About equally loud",
               "bg-music": "Music in the background", "bgvl-music": "Very quiet background music"}
SOUNDS = ("music only", "speech + music", "music, speech unclear", "speech only", "other audio", "no music, speech unclear")
OUTCOMES = ("found", "shortened", "fragmented", "missed")
MIN_IOU, WHOLE, FALSE_MATCH, TOP = 0.5, 0.8, 0.1, 5
WHY_NO_SONGS = ["OpenBMAT has no song names or reference tracks.",
                "The music expert has no song matcher yet: no fingerprinting code and no library of reference "
                "songs exist in the repository (block 3 in README.md is planned, not built)."]
log = logging.getLogger("evaluate_openbmat")


# ------------------------------------------------------------------------ dataset

class Dataset:
    """The dataset as a zip or a folder. Read only."""

    def __init__(self, path: Path):
        self.path, self.zip = Path(path), None
        if self.path.is_file():
            self.zip = zipfile.ZipFile(self.path)
            names = [n for n in self.zip.namelist() if "/.git/" not in n]
        elif self.path.is_dir():
            names = [p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file()]
        else:
            raise FileNotFoundError(f"{self.path} not found")
        label = "annotations/json/MD_mapping.json"
        roots = [n[:-len(label)] for n in names if n == label or n.endswith("/" + label)]
        if len(roots) != 1:
            raise ValueError(f"{self.path}: expected one {label}, found {len(roots)}")
        self.root = roots[0]
        self.audio = {Path(n).stem: n for n in names if n.startswith(self.root + "audio/")
                      and n.lower().endswith(".wav") and not Path(n).name.startswith("._")}

    def read(self, name: str) -> bytes:
        return self.zip.read(name) if self.zip else (self.path / name).read_bytes()  # a zip also checks its CRC

    @contextmanager
    def as_file(self, name: str, data: bytes) -> Iterator[Path]:
        """A real path for programs that need one."""
        if not self.zip:
            yield self.path / name
            return
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder) / Path(name).name
            path.write_bytes(data)
            yield path


def load_labels(data: Dataset) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], dict]:
    """(votes, kind, facts). Per recording, for each 10 ms: how many of the three heard
    music, and the index in KINDS that at least two chose (-1: all three differ)."""
    name = data.root + "annotations/json/MD_mapping.json"
    raw = data.read(name)
    with data.as_file(name, raw) as path:
        people, labels = O.load_labels(path)
    unlabelled = [n for n, y in labels.items() if (y == O.UNLABELLED).any()]
    if unlabelled:
        raise ValueError(f"{len(unlabelled)} recordings have moments without three clear labels: {unlabelled[:3]}")
    detailed = json.loads(data.read(data.root + "annotations/json/original.json"))["annotations"]
    kinds = {}
    for recording, y in labels.items():
        chosen = np.zeros((len(KINDS), y.shape[1]), np.int8)
        for who in people:
            for s in detailed[who][recording].values():
                chosen[KINDS.index(s["class"]), O._frame(s["start"]):O._frame(s["end"])] += 1
        kinds[recording] = np.where(chosen.max(0) >= 2, chosen.argmax(0), -1).astype(np.int8)
    facts = {"annotators": people, "agreement": O.agreement(labels), "labels_sha256": hashlib.sha256(raw).hexdigest()}
    return {n: (y == 1).sum(0).astype(np.int8) for n, y in labels.items()}, kinds, facts


def country_and_genre(name: str) -> Tuple[str, str]:
    """"United_Kingdom_Series_Films_1_2" -> ("United Kingdom", "Series Films")."""
    m = re.fullmatch(r"(United_Kingdom|[^_]+)_(.+?)(_\d+)*", name)
    return (m[1].replace("_", " "), m[2].replace("_", " ")) if m else ("unknown", "unknown")


# ------------------------------------------------------------------------- models

class OriginalPanns(MusicSpeechPredictor):
    """The same pipeline with the original PANNs in it, and all of its 527 answers."""

    def __init__(self, result: Path, like: MusicSpeechPredictor):
        from scribelake_music.train.detector import load_detector
        saved = json.loads(Path(result).read_text(encoding="utf-8"))
        if saved["checkpoint"]["kind"] != "panns":
            raise ValueError(f"{result} is not a result of the original PANNs")
        self.model, self.device = load_detector(O.checkpoint_of(saved), str(like.device)), like.device
        self.thresholds = (saved["thresholds"]["music"], saved["thresholds"]["speech"])
        self.batch_size, self.min_duration = like.batch_size, like.min_duration
        self.sha256 = saved["checkpoint"]["sha256"]

    @staticmethod
    def _steps(frames: np.ndarray) -> np.ndarray:
        return frames[:, :STEPS * DOWNSAMPLE:DOWNSAMPLE]


def listen(data: Dataset, votes: Dict[str, np.ndarray], ours, original) -> Tuple[dict, Dict[str, str], str]:
    """Run the models over every labelled recording, one at a time.

    Returns ({recording: borders, ours, original, top}, {recording: why it failed}, hash of the audio).
    A recording that cannot be used is logged and left out; the others go on.
    """
    from scribelake_music.train.detector import PANNS_ROWS
    scores, failed, digest = {}, {}, hashlib.sha256()
    for i, name in enumerate(sorted(votes)):
        try:
            if name not in data.audio:
                raise FileNotFoundError("labelled, but there is no audio file")
            raw = data.read(data.audio[name])
            digest.update(name.encode() + hashlib.sha256(raw).digest())
            with data.as_file(data.audio[name], raw) as path:
                d = ours.decisions(path)
                q = original.decisions(path) if original else None
            # Labels in another unit, or of another recording, would not end where the audio ends.
            if abs(d.borders[-1] - len(votes[name]) / 100) > 0.5:
                raise ValueError(f"the audio lasts {d.borders[-1]:.2f} s but the labels {len(votes[name]) / 100:.2f} s")
            scores[name] = {"borders": d.borders, "ours": d.probabilities}
            if q:
                top = np.argsort(-q.probabilities, axis=1, kind="stable")[:, :TOP]
                scores[name].update(original=q.probabilities[:, PANNS_ROWS], top=top.astype(np.int16))
        except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, EOFError) as e:
            failed[name] = f"{type(e).__name__}: {e}"
            log.warning("skipped %s: %s", name, failed[name])
        if (i + 1) % 200 == 0:
            log.info("scored %d of %d recordings", i + 1, len(votes))
    return scores, failed, digest.hexdigest()


def save_scores(path: Path, scores: dict, about: dict) -> None:
    columns = [k for k in ("ours", "original", "top") if all(k in s for s in scores.values())]
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, about=json.dumps(about), files=np.array(list(scores)),
                        decisions=np.array([len(s["ours"]) for s in scores.values()]),
                        borders=np.concatenate([s["borders"] for s in scores.values()]),
                        **{k: np.concatenate([s[k] for s in scores.values()]) for k in columns})
    os.replace(tmp, path)


def load_scores(path: Path) -> Tuple[dict, dict]:
    with np.load(path) as z:
        about, sizes = json.loads(str(z["about"])), z["decisions"]
        ends = np.cumsum(sizes)[:-1]
        parts = {k: np.split(z[k], ends) for k in ("ours", "original", "top") if k in z}
        parts["borders"] = np.split(z["borders"], np.cumsum(sizes + 1)[:-1])
        return {str(n): {k: v[i] for k, v in parts.items()} for i, n in enumerate(z["files"])}, about


# ----------------------------------------------------------------------- segments

Interval = Tuple[float, float]


def intervals(on: np.ndarray) -> List[Interval]:
    """10 ms frames -> (start, end) in seconds."""
    return [(a / 100, b / 100) for a, b in P.runs(on) if on[a]] if len(on) else []


def frames(parts: Sequence[Interval], n: int) -> np.ndarray:
    on = np.zeros(n, bool)
    for a, b in parts:
        on[O._frame(a):O._frame(b)] = True
    return on


def on_in(result: dict, what: str) -> List[Interval]:
    """When `what` ("music" or "speech") is on in an answer of the pipeline. Neighbours are joined:
    "music_only" followed by "music_and_speech" is one piece of music."""
    joined: List[List[float]] = []
    for s in result["predictions"]:
        if s["condition"] in (f"{what}_only", "music_and_speech"):
            if joined and joined[-1][1] == s["start_time"]:
                joined[-1][1] = s["end_time"]
            else:
                joined.append([s["start_time"], s["end_time"]])
    return [(a, b) for a, b in joined]


def iou(a: Interval, b: Interval) -> float:
    both = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    return both / (a[1] - a[0] + b[1] - b[0] - both)


def match(truth: Sequence[Interval], found: Sequence[Interval]) -> List[Tuple[int, int, float]]:
    """The one-to-one pairs (label, prediction, IoU) with IoU >= MIN_IOU and the highest total."""
    if not truth or not found:
        return []
    table = np.array([[iou(t, f) for f in found] for t in truth])
    table[table < MIN_IOU] = 0
    return [(int(i), int(j), float(table[i, j])) for i, j in zip(*linear_sum_assignment(-table)) if table[i, j]]


def outcome(part: Interval, found: Sequence[Interval]) -> Tuple[str, float, int]:
    """(one of OUTCOMES, share of the label segment that was found, number of pieces)."""
    pieces = [min(part[1], b) - max(part[0], a) for a, b in found if min(part[1], b) > max(part[0], a)]
    share = sum(pieces) / (part[1] - part[0])
    name = "missed" if not pieces else "fragmented" if len(pieces) > 1 else "shortened" if share < WHOLE else "found"
    return name, share, len(pieces)


# ----------------------------------------------------------------------- measuring

def ratio(a: float, b: float) -> Optional[float]:
    return 100.0 * a / b if b else None


def timeline(counts: np.ndarray, seed: int) -> dict:
    """Counts per recording [n, 4] (tp, fp, fn, tn in 10 ms) -> the timeline numbers, in %."""
    tp, fp, fn, tn = (int(v) for v in counts.sum(0))
    row = {"precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
           "false_positive_rate": ratio(fp, fp + tn), "iou": ratio(tp, tp + fp + fn),
           "seconds_with_music": (tp + fn) / 100, "seconds_without_music": (fp + tn) / 100,
           "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    for key, statistic, possible in (("f1", "f1", tp + fn), ("false_positive_rate", "false_alarm", fp + tn)):
        if possible:
            row[key + "_ci95"] = list(M.bootstrap_ci(counts, None, seed, statistic))
    return row


def border_errors(errors: List[float]) -> dict:
    e = np.array(errors)
    return {"count": len(e)} if not len(e) else {
        "count": len(e), "median_s": float(np.median(e)), "mean_absolute_s": float(np.abs(e).mean()),
        "median_absolute_s": float(np.median(np.abs(e))), "within_0.5_s_pct": float(100 * (np.abs(e) <= .5).mean()),
        "within_1_s_pct": float(100 * (np.abs(e) <= 1).mean())}


def measure(who: str, recordings: List[dict], big: dict, seed: int) -> dict:
    """Everything about one model. big: all recordings joined, one value per 10 ms."""
    on, music, n = big[who], big["music"], len(recordings)

    def counts(keep=None) -> np.ndarray:
        keep = np.ones(len(on), bool) if keep is None else keep
        return np.stack([np.bincount(big["file"][keep & a & b], minlength=n) for a, b in
                         ((on, music), (on, ~music), (~on, music), (~on, ~music))], axis=1)

    out = {"overall": timeline(counts(), seed)}
    out["all_three_agree"] = timeline(counts((big["votes"] == 0) | (big["votes"] == 3)), seed)
    for key in ("genre", "country"):
        values = sorted({r[key] for r in recordings})
        index = np.array([values.index(r[key]) for r in recordings])[big["file"]]
        out[f"by_{key}"] = {v: timeline(counts(index == i), seed) for i, v in enumerate(values)}
    out["by_kind"] = {k: {"recall": ratio(int((on & here).sum()), int(here.sum())), "seconds": int(here.sum()) / 100,
                          "speech_estimated_pct": ratio(int((here & (big["speech"] == 1)).sum()), int(here.sum()))}
                      for i, k in enumerate(KINDS[:5]) for here in [music & (big["kind"] == i)]}
    out["by_sound_estimated"] = {}
    for name, truth, speech in zip(SOUNDS, (True, True, True, False, False, False), (0, 1, -1, 1, 0, -1)):
        here = (music == truth) & (big["speech"] == speech)
        out["by_sound_estimated"][name] = {"recall" if truth else "false_positive_rate":
                                           ratio(int((on & here).sum()), int(here.sum())), "seconds": int(here.sum()) / 100}

    parts = [p for r in recordings for p in r[who]["label_segments"]]
    matched = [p for r in recordings for p in r[who]["matches"]]
    predicted = [s for r in recordings for s in r[who]["segments"]]
    n_true, n_found, n_match = len(parts), len(predicted), len(matched)
    out["segments"] = {"labelled": n_true, "predicted": n_found, "matched": n_match,
                       "precision": ratio(n_match, n_found), "recall": ratio(n_match, n_true),
                       "f1": ratio(2 * n_match, n_true + n_found),
                       "mean_iou_of_matches": float(np.mean([m["iou"] for m in matched])) if matched else None,
                       "start_error": border_errors([m["start_error"] for m in matched if m["start_error"] is not None]),
                       "end_error": border_errors([m["end_error"] for m in matched if m["end_error"] is not None]),
                       "predictions_that_join_several": sum(s["label_segments_touched"] > 1 for s in predicted)}
    groups = {"all": parts, "mostly speech over it (estimated)": [p for p in parts if p["speech_share"] >= .5],
              "some speech (estimated)": [p for p in parts if .1 <= p["speech_share"] < .5],
              "hardly any speech (estimated)": [p for p in parts if p["speech_share"] < .1]}
    out["outcomes"] = {g: {"segments": len(ps), **{o: ratio(sum(p["outcome"] == o for p in ps), len(ps)) for o in OUTCOMES},
                           "mean_share_found": 100 * float(np.mean([p["share_found"] for p in ps])) if ps else None}
                       for g, ps in groups.items()}

    wrong = on & ~music
    clean = [r for r in recordings if r["votes_max"] == 0]
    false = [s for s in predicted if s["music_share"] < FALSE_MATCH]
    out["false_positives"] = {
        "seconds": int(wrong.sum()) / 100,
        "where_one_person_did_hear_music_pct": ratio(int((wrong & (big["votes"] == 1)).sum()), int(wrong.sum())),
        "in_false_segments_pct": ratio(sum(s["false_seconds"] for s in false), int(wrong.sum()) / 100),
        "false_segments": len(false),
        "false_segments_seconds": sum(s["end"] - s["start"] for s in false),
        "recordings_where_nobody_heard_music": len(clean),
        "of_these_with_a_false_segment": sum(bool(r[who]["segments"]) for r in clean),
        "of_these_with_over_5_s": sum(sum(s["end"] - s["start"] for s in r[who]["segments"]) > 5 for r in clean)}
    return out


def recording_row(name: str, votes: np.ndarray, kind: np.ndarray, score: dict, thresholds: dict,
                  min_duration: float) -> dict:
    """One recording: labels, answers and how they compare. The arrays go under "_"."""
    n = min(len(votes), int(round(score["borders"][-1] * 100)))
    votes, kind = votes[:n], kind[:n]
    music = votes >= 2
    labels = intervals(P.ignore_short(music, np.arange(n + 1) / 100, P.MIN_DURATION))
    answers = {who: to_result(Decisions(score["borders"], score[who]), thresholds[who], min_duration) for who in thresholds}
    heard = np.stack([frames(on_in(a, "speech"), n) for a in answers.values()])
    speech = np.where(heard.all(0), 1, np.where(heard.any(0), -1, 0)).astype(np.int8)
    country, genre = country_and_genre(name)
    row = {"file": name, "country": country, "genre": genre, "duration": answers["ours"]["audio_duration"],
           "labels": [{"start": a, "end": b} for a, b in intervals(music)],
           "votes_max": int(votes.max()), "speech_estimated_pct": round(100 * float((speech == 1).mean()), 1),
           "_": {"music": music, "votes": votes, "kind": kind, "speech": speech}}
    middles = (score["borders"][1:] + score["borders"][:-1]) / 2
    for who, answer in answers.items():
        found = on_in(answer, "music")
        on = row["_"][who] = frames(found, n)
        pairs = match(labels, found)
        steps = np.diff(score["borders"])
        segments = []
        for a, b in found:
            i, here = slice(O._frame(a), O._frame(b)), (middles > a) & (middles < b)
            s = {"start": a, "end": b, "song": None,  # the expert has no song matcher
                 "music_probability": round(float(np.average(score[who][here, 0], weights=steps[here])), 4),
                 "music_share": round(float(music[i].mean()), 4), "one_person_share": round(float((votes[i] == 1).mean()), 4),
                 "speech_share": round(float((speech[i] == 1).mean()), 4), "false_seconds": int((~music[i]).sum()) / 100,
                 "label_segments_touched": sum(min(b, d) > max(a, c) for c, d in labels)}
            if "top" in score:
                s["_top"] = [k for k, _ in Counter(score["top"][here].ravel().tolist()).most_common(TOP)]
            segments.append(s)
        outcomes = [outcome(p, found) for p in labels]
        tp, fp, fn, tn = (int((x & y).sum()) for x, y in ((on, music), (on, ~music), (~on, music), (~on, ~music)))
        end = n / 100
        row[who] = {
            "segments": segments,
            "label_segments": [{"start": a, "end": b, "outcome": o, "share_found": round(share, 4), "pieces": pieces,
                                "speech_share": round(float((speech[O._frame(a):O._frame(b)] == 1).mean()), 4)}
                               for (a, b), (o, share, pieces) in zip(labels, outcomes)],
            "matches": [{"label": i, "prediction": j, "iou": round(v, 4),
                         "start_error": round(found[j][0] - labels[i][0], 3) if labels[i][0] > 0 else None,
                         "end_error": round(found[j][1] - labels[i][1], 3) if labels[i][1] < end else None}
                        for i, j, v in pairs],
            "seconds": {"found": tp / 100, "false": fp / 100, "missed": fn / 100, "rightly_silent": tn / 100},
            "f1": ratio(2 * tp, 2 * tp + fp + fn)}
    return row


def what_was_heard(who: str, recordings: List[dict], scores: dict, names: List[str]) -> List[dict]:
    """Sounds that PANNs hears more often in the false alarms than in the rest of the time without
    music. Only moments where none of the three people heard music. A hint at causes, not a proof."""
    wrong, right = Counter(), Counter()
    n_wrong = n_right = 0
    for r in recordings:
        s, votes, on = scores[r["file"]], r["_"]["votes"], r["_"][who]
        at = np.clip(((s["borders"][1:] + s["borders"][:-1]) * 50).astype(int), 0, len(votes) - 1)
        for false, counter in ((True, wrong), (False, right)):
            here = s["top"][(votes[at] == 0) & (on[at] == false)]
            counter.update(here.ravel().tolist())
            n_wrong, n_right = n_wrong + false * len(here), n_right + (not false) * len(here)
    if not n_wrong or not n_right:
        return []
    rows = [{"sound": names[k], "in_false_alarms_pct": 100 * v / n_wrong, "elsewhere_pct": 100 * right[k] / n_right}
            for k, v in wrong.items()]
    return sorted(rows, key=lambda r: r["elsewhere_pct"] - r["in_false_alarms_pct"])[:12]


def evaluate_scores(votes, kinds, scores: dict, thresholds: dict, min_duration: float, seed: int,
                    names: Optional[List[str]] = None) -> Tuple[dict, List[dict]]:
    """(numbers, one row per recording). thresholds: {"ours": (music, speech), "original": ...}"""
    recordings = [recording_row(n, votes[n], kinds[n], scores[n], thresholds, min_duration) for n in sorted(scores)]
    big = {k: np.concatenate([r["_"][k] for r in recordings]) for k in recordings[0]["_"]}
    big["file"] = np.repeat(np.arange(len(recordings)), [len(r["_"]["music"]) for r in recordings])
    numbers = {who: measure(who, recordings, big, seed) for who in thresholds}
    if "original" in thresholds:
        def per_file(who):
            pairs = ((True, True), (True, False), (False, True), (False, False))
            return np.stack([np.bincount(big["file"][(big[who] == a) & (big["music"] == b)], minlength=len(recordings))
                             for a, b in pairs], axis=1)
        change = {}
        for key, statistic in (("f1", "f1"), ("false_positive_rate", "false_alarm")):
            ci = M.paired_bootstrap_ci(per_file("original"), per_file("ours"), None, seed, statistic)
            change[key] = {"value": numbers["ours"]["overall"][key] - numbers["original"]["overall"][key], "ci95": list(ci)}
        numbers["change"] = change
        if names:
            numbers["ours"]["false_positives"]["sounds"] = what_was_heard("ours", recordings, scores, names)
    for r in recordings:
        del r["_"]
        for who in thresholds:
            for s in r[who]["segments"]:
                top = s.pop("_top", None)
                if top and names:
                    s["panns_heard"] = [names[k] for k in top]
    return numbers, recordings


# ---------------------------------------------------------------------- the report

def show(value: Optional[float], digits: int = 1, unit: str = "") -> str:
    return "-" if value is None else f"{value:.{digits}f}{unit}"


def table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    return ["| " + " | ".join(head) + " |", "|---" + "|---:" * (len(head) - 1) + "|",
            *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def report(summary: dict, recordings: List[dict], notes: Optional[str]) -> str:
    """evaluation_report.md. Every number in it comes from `summary` or `recordings`, except in the
    hand-written notes: what comes before their "## 9." opens the report, and the rest ends it."""
    opening, heading, ending = (notes or "").partition("## 9.")
    N, data = summary["results"], summary["dataset"]
    who = [w for w in ("ours", "original") if w in N]
    title = {"ours": "Music expert", "original": "Original PANNs"}
    heads = [title[w] for w in who]

    def compare(rows) -> List[str]:
        return table(["", *heads], [[label, *(get(N[w]) for w in who)] for label, get in rows])

    def with_ci(row, key):
        ci = row.get(key + "_ci95")
        return show(row[key]) + (f" ({ci[0]:.1f} to {ci[1]:.1f})" if ci else "")

    ours, scored, failed = N["ours"], data["recordings_evaluated"], data["failed"]
    lines = ["# Music expert on OpenBMAT", "",
             f"Made by `scripts/evaluate_openbmat.py` on {summary['date'][:10]}, checkpoint "
             f"`{summary['models']['ours']['checkpoint']}` (SHA-256 `{summary['models']['ours']['sha256'][:12]}...`).",
             "All percentages are 0 to 100. Brackets: 95% interval, resampled by recording.", ""]
    if data["limit"]:
        lines += [f"**Trial run on only {scored} recordings. Do not quote these numbers.**", ""]
    if opening.strip():
        lines += [opening.strip(), ""]
    lines += ["## 1. Dataset", "",
              f"OpenBMAT: {data['recordings_in_dataset']:,} pieces of TV audio of about one minute, from "
              f"{', '.join(sorted(ours['by_country']))}. Mono, 16 bit, 22,050 Hz. Three people labelled each piece.", "",
              "## 2. Recordings evaluated", "",
              f"{scored:,} of {data['recordings_in_dataset']:,} ({data['hours']:.1f} hours). Failed: {len(failed)}.", ""]
    lines += [f"- `{n}`: {why}" for n, why in failed.items()] + ([""] if failed else [])
    lines += ["## 3. What the labels can and cannot tell", "",
              "| Question | In OpenBMAT? | What we do |", "|---|---|---|",
              "| Is there music, from when to when? | Yes, three people | Music = at least two of them heard it |",
              "| How loud is it next to other sounds? | Yes, six classes | Section 4, by kind of music |",
              "| Is somebody talking? | **No** | Estimated by two models, marked \"estimated\" |",
              "| Which song is it? | **No** | Not measured |", "",
              "The class \"music\" is read as \"music with no other sound\", from the dataset's README. The paper with "
              "the exact definitions could not be opened when this was written. The estimate fits this reading: speech in "
              f"{show(ours['by_kind']['music']['speech_estimated_pct'], 0)}% of that class, and in "
              f"{show(ours['by_kind']['bg-music']['speech_estimated_pct'], 0)}% of the background music.", ""]
    lines += ["## 4. Detection: is music playing?", "", "Every 10 ms counts once.", ""]
    lines += compare([("Precision", lambda r: show(r["overall"]["precision"])),
                      ("Recall", lambda r: show(r["overall"]["recall"])),
                      ("**F1**", lambda r: with_ci(r["overall"], "f1")),
                      ("False positive rate (% of the time without music)", lambda r: with_ci(r["overall"], "false_positive_rate")),
                      ("IoU of the whole timeline", lambda r: show(r["overall"]["iou"])),
                      ("F1 only where all three people agree", lambda r: with_ci(r["all_three_agree"], "f1"))])
    if "change" in N:
        c = N["change"]
        lines += [f"Difference to the original: F1 {c['f1']['value']:+.1f} ({c['f1']['ci95'][0]:+.1f} to "
                  f"{c['f1']['ci95'][1]:+.1f}), false positive rate {c['false_positive_rate']['value']:+.1f} "
                  f"({c['false_positive_rate']['ci95'][0]:+.1f} to {c['false_positive_rate']['ci95'][1]:+.1f}).", ""]
    lines += ["**Music found (recall), by kind of music.** The kinds are labels; the share of speech is estimated.", ""]
    lines += table(["Kind", "Hours", "With speech", *heads],
                   [[KIND_TITLES[k], show(v["seconds"] / 3600), show(v["speech_estimated_pct"], 0, "%"),
                     *(show(N[w]["by_kind"][k]["recall"]) for w in who)] for k, v in ours["by_kind"].items()])
    lines += ["**By type of programme.** FPR = false positive rate.", ""]
    lines += table(["Programme", *(f"{h}: {m}" for h in heads for m in ("F1", "recall", "FPR"))],
                   [[g, *(show(N[w]["by_genre"][g][m]) for w in who for m in ("f1", "recall", "false_positive_rate"))]
                    for g in ours["by_genre"]])
    lines += ["**Segments and their borders.**", ""]
    lines += compare([("Labelled segments", lambda r: r["segments"]["labelled"]), ("Predicted segments", lambda r: r["segments"]["predicted"]),
                      ("Segment precision (IoU 0.5 or more)", lambda r: show(r["segments"]["precision"])),
                      ("Segment recall", lambda r: show(r["segments"]["recall"])), ("Segment F1", lambda r: show(r["segments"]["f1"])),
                      ("Mean IoU of matched segments", lambda r: show(r["segments"]["mean_iou_of_matches"], 2)),
                      *((f"{k.capitalize()}: {label}", lambda r, k=k, key=key, d=d, u=u: show(r["segments"][f"{k}_error"].get(key), d, u))
                        for k in ("start", "end") for label, key, d, u in
                        (("median error, minus = too early", "median_s", 2, " s"), ("mean absolute error", "mean_absolute_s", 2, " s"),
                         ("within 0.5 s", "within_0.5_s_pct", 1, "%"), ("within 1 s", "within_1_s_pct", 1, "%")))])
    lines += ["## 5. Speech over music", "",
              "**Estimated.** OpenBMAT has no speech labels. \"Speech\" is where both models hear it, \"unclear\" where only one does.", ""]
    lines += table(["Sound", "Hours", "What is measured", *heads],
                   [[s, show(v["seconds"] / 3600), "music found" if "recall" in v else "false positive rate",
                     *(show(next(iter(N[w]["by_sound_estimated"][s].values()))) for w in who)]
                    for s, v in ours["by_sound_estimated"].items()])
    lines += ["**What happens to each labelled piece of music (music expert).** Shortened: one piece, under 80% of it. "
              "Fragmented: two or more pieces.", ""]
    lines += table(["Pieces of music", "Number", *(o.capitalize() for o in OUTCOMES), "Mean share found"],
                   [[g, v["segments"], *(show(v[o], 1, "%") for o in OUTCOMES), show(v["mean_share_found"], 1, "%")]
                    for g, v in ours["outcomes"].items()])
    lines += ["## 6. False positives", ""]
    lines += compare([("Time wrongly marked as music", lambda r: show(r["false_positives"]["seconds"] / 60, 0, " min")),
                      ("... where one of the three people did hear music", lambda r: show(r["false_positives"]["where_one_person_did_hear_music_pct"], 0, "%")),
                      ("... in segments that are false as a whole", lambda r: show(r["false_positives"]["in_false_segments_pct"], 0, "%")),
                      ("Segments that are false as a whole", lambda r: r["false_positives"]["false_segments"]),
                      ("Recordings where nobody heard any music", lambda r: r["false_positives"]["recordings_where_nobody_heard_music"]),
                      ("... of these, with a false segment", lambda r: r["false_positives"]["of_these_with_a_false_segment"]),
                      ("... of these, with more than 5 s of it", lambda r: r["false_positives"]["of_these_with_over_5_s"])])
    if ours["false_positives"].get("sounds"):
        lines += ["**What the original PANNs hears in the false alarms** (music expert; only where none of the three people heard "
                  "music). How often a sound is among PANNs' five strongest answers:", ""]
        lines += table(["Sound", "In the false alarms", "In the rest of the time without music"],
                       [[s["sound"], show(s["in_false_alarms_pct"], 0, "%"), show(s["elsewhere_pct"], 0, "%")]
                        for s in ours["false_positives"]["sounds"]])
    lines += ["False song matches: not measured, because there is no song matcher.", "",
              "## 7. Song identification", "", "**Not measured. No accuracy is given, for two reasons:**", "",
              *(f"- {why}" for why in summary["song_identification"]["why"]), "", "## 8. Failure cases", "",
              "Where the music expert goes wrong, by type of programme. Recordings are not named here, because access to "
              "OpenBMAT is restricted.", ""]
    rows = []
    for genre, total in ours["by_genre"].items():
        own = [r for r in recordings if r["genre"] == genre]
        false = [s["end"] - s["start"] for r in own for s in r["ours"]["segments"] if s["music_share"] < FALSE_MATCH]
        missed = [p["end"] - p["start"] for r in own for p in r["ours"]["label_segments"] if p["outcome"] == "missed"]
        rows.append([genre, len(own), show(total["fp"] / 6000, 1, " min"), len(false), show(max(false, default=None), 1, " s"),
                     show(total["fn"] / 6000, 1, " min"), len(missed), show(max(missed, default=None), 1, " s")])
    lines += table(["Programme", "Recordings", "Wrongly marked as music", "False segments", "Longest one", "Music missed",
                    "Pieces missed completely", "Longest one"], rows)
    if heading:
        lines += [(heading + ending).strip(), ""]
    else:
        lines += ["## 9. Recommendations", "", "Not written yet for this checkpoint (see `--notes`).", ""]
    return "\n".join(lines)


def metric_rows(numbers: dict) -> Iterator[dict]:
    """The numbers of `summary` in a flat form: one row per model, group and metric."""
    def walk(node, path):
        for key, value in node.items():
            if isinstance(value, dict):
                yield from walk(value, path + [key])
            elif isinstance(value, (int, float)) or value is None:
                ci = node.get(key + "_ci95", node.get("ci95") if key == "value" else None) or ("", "")
                yield {"model": path[0], "table": path[1] if len(path) > 1 else "", "group": "/".join(path[2:]), "metric": key,
                       "value": "" if value is None else value, "ci95_low": ci[0], "ci95_high": ci[1]}
    yield from walk(numbers, [])


# --------------------------------------------------------------------------- main

def evaluate(data: Path, checkpoint: Optional[Path], compare: Optional[Path], out: Path, device: str = "auto",
             batch_size: int = 8, limit: int = 0, seed: int = 0, reuse_scores: bool = False,
             check_paper: bool = True, notes: Optional[Path] = None, names: Optional[Path] = None) -> dict:
    """Do everything described at the top of this file and return the summary."""
    source = Dataset(data)
    votes, kinds, facts = load_labels(source)
    if check_paper:
        O.check_against_paper(facts["agreement"])
    total = len(votes)
    if limit:  # spread over the dataset: the names begin with the country
        votes = {n: votes[n] for n in sorted(votes, key=lambda n: hashlib.sha256(n.encode()).digest())[:limit]}
    checkpoint = find_checkpoint(checkpoint)
    out.mkdir(parents=True, exist_ok=True)
    kept = out / "scores.npz"
    wanted = {"checkpoint_sha256": E.sha256(checkpoint), "compare_sha256": E.sha256(compare) if compare else None,
              "labels_sha256": facts["labels_sha256"], "limit": limit}
    if reuse_scores:
        scores, about = load_scores(kept)
        if {k: about[k] for k in wanted} != wanted:
            raise ValueError(f"{kept} was made with other models or data; run again without --reuse-scores")
    else:
        ours = MusicSpeechPredictor(checkpoint, device, batch_size)
        original = OriginalPanns(compare, ours) if compare else None
        scores, failed, digest = listen(source, votes, ours, original)
        if not scores:
            raise RuntimeError(f"no recording could be scored; the first reason: {next(iter(failed.values()), 'no recordings')}")
        about = {**wanted, "failed": failed, "audio_sha256": digest, "device": str(ours.device), "torch": torch.__version__,
                 "gpu": torch.cuda.get_device_name() if ours.device.type == "cuda" else None, "git": E.git_state(),
                 "scored": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "min_duration": ours.min_duration,
                 "thresholds": {"ours": ours.thresholds, **({"original": original.thresholds} if original else {})},
                 "original_sha256": original.sha256 if original else None}
        save_scores(kept, scores, about)

    labels = None
    if names and names.is_file():
        with open(names, newline="", encoding="utf-8") as f:
            labels = [row["display_name"] for row in csv.DictReader(f)]
    thresholds = {k: tuple(v) for k, v in about["thresholds"].items()}
    numbers, recordings = evaluate_scores(votes, kinds, scores, thresholds, about["min_duration"], seed, labels)
    summary = {
        "format": FORMAT, "date": about["scored"],
        "dataset": {"path": shown(data), "recordings_in_dataset": total, "recordings_evaluated": len(recordings), "limit": limit,
                    "hours": sum(r["duration"] for r in recordings) / 3600, "failed": about["failed"],
                    "checked_against_paper": check_paper, "audio_sha256": about["audio_sha256"], **facts},
        "models": {"ours": {"checkpoint": shown(checkpoint), "sha256": wanted["checkpoint_sha256"]},
                   **({"original": {"result": shown(compare), "sha256": about["original_sha256"]}} if compare else {})},
        "thresholds": {k: dict(zip(("music", "speech"), v)) for k, v in thresholds.items()},
        "rules": {"music": "at least two of three annotators", "frame_s": 0.01, "min_iou": MIN_IOU,
                  "ignored_below_s": P.MIN_DURATION, "found_from_share": WHOLE, "false_segment_below_share": FALSE_MATCH},
        "speech_groups": "estimated: where both models hear speech; OpenBMAT has no speech labels",
        "results": numbers,
        "song_identification": {"status": "not evaluated", "accuracy": None, "why": WHY_NO_SONGS},
        "environment": {k: about[k] for k in ("device", "gpu", "torch", "git")}, "seed": seed}

    text = notes.read_text(encoding="utf-8") if notes and notes.is_file() else None
    if text and wanted["checkpoint_sha256"][:12] not in text:
        log.warning("%s is about another checkpoint, so it is left out of the report", notes)
        text = None
    rows = list(metric_rows(numbers))
    write(out / "summary.json", json.dumps(E._json_safe(summary), indent=1, allow_nan=False))
    write(out / "per_file_results.json", json.dumps(E._json_safe(recordings), indent=1, allow_nan=False))
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out / "evaluation_report.md", report(summary, recordings, text))
    return summary


def shown(path: Path) -> str:
    """Relative to the current folder, or only the name: results must not reveal folders of this computer."""
    path, here = Path(path).resolve(), Path.cwd()
    return path.relative_to(here).as_posix() if path.is_relative_to(here) else path.name


def write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="OpenBMAT.zip, or the unpacked folder")
    p.add_argument("--checkpoint", type=Path, help="best.pt; default: the path in SCRIBELAKE_MUSIC_CHECKPOINT")
    p.add_argument("--compare", type=Path, help="result file of the original PANNs, e.g. runs/baseline2.json")
    p.add_argument("--out", type=Path, default=OUT, help="folder for the results (default: results/openbmat)")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, ...")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="score only this many recordings, as a trial")
    p.add_argument("--reuse-scores", action="store_true", help="use the scores saved in --out by an earlier run")
    p.add_argument("--notes", type=Path, help="hand-written conclusion and recommendations (default: notes.md in --out)")
    p.add_argument("--audioset-names", type=Path, default=AUDIOSET_NAMES, help="names of PANNs' 527 sounds")
    p.add_argument("--seed", type=int, default=0, help="for the intervals only")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        summary = evaluate(a.data, a.checkpoint, a.compare, a.out, a.device, a.batch_size, a.limit, a.seed, a.reuse_scores,
                           notes=a.notes or a.out / "notes.md", names=a.audioset_names)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as e:
        log.error("%s", e)
        return 1
    row, data = summary["results"]["ours"]["overall"], summary["dataset"]
    print(f"{data['recordings_evaluated']} recordings, {len(data['failed'])} failed. Precision {row['precision']:.1f}, "
          f"recall {row['recall']:.1f}, F1 {row['f1']:.1f}, false positive rate {row['false_positive_rate']:.1f}%. "
          f"Song identification: not evaluated.\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
