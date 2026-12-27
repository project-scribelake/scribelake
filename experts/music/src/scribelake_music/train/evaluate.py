"""Score one checkpoint on the frozen sets and save the result as JSON.

    python -m scribelake_music.train.evaluate --checkpoint <file> \
        --val data/frozen2/val --test data/frozen2/test --out runs/baseline2.json
    python -m scribelake_music.train.evaluate --checkpoint <ours> \
        --val data/frozen2/val --test data/frozen2/test --out runs/ours.json \
        --baseline-json runs/baseline2.json

Works for the original PANNs file and for our fine-tuned files, in exactly the
same way (float32, no autocast, no smoothing).

The order is the important part:
  1. score validation,
  2. choose the thresholds from validation (`choose_operating_point` is given
     nothing else, and the test clips have not been opened yet),
  3. only then score test with those fixed thresholds.
So test results cannot influence the thresholds.

OpenBMAT, the real TV audio, has its own command (openbmat.py). It uses the
thresholds saved here, so it never needs to open the frozen sets again.

Files written: <out>.json (all numbers, plus counts per clip so intervals can be
computed again) and <out>.scores.npz (the scores themselves, 31 steps per clip).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from . import metrics as M

FORMAT = 1  # raise this if the JSON layout changes
N_SAMPLES, N_FRAMES, N_STEPS, STEP = 320_000, 1001, 31, 32
TITLES = {
    "music_louder": "Music louder than speech",
    "music_equal": "Music equal to speech",
    "music_much_quieter": "Music much quieter than speech",
    "music_quiet_alone": "Very quiet music alone",
}
# openbmat.py replaces this line once it has scored the real TV audio.
OPENBMAT_BLANK = "| OpenBMAT | music F1 | not available | not available | |"


# ------------------------------------------------------------------ small tools

def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state() -> dict:
    """Commit of this code, and whether there were uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_changes": None}


def _json_safe(x):
    """nan is not valid JSON, so it is stored as null."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


def scores_path(out: Path) -> Path:
    return out.with_suffix(".scores.npz")


def to_steps(scores: np.ndarray) -> np.ndarray:
    """[n, 1001, 2] -> [n, 31, 2], since every step is just repeated 32 times.

    If a detector does not work in such steps, the frames are returned unchanged:
    we never store something that `to_frames` could not turn back exactly.
    """
    steps = scores[:, :N_STEPS * STEP:STEP]
    return steps if np.array_equal(to_frames(steps), scores) else scores


def to_frames(stored: np.ndarray) -> np.ndarray:
    """Undo `to_steps`: repeat each step 32 times; the last one also fills the end."""
    if stored.shape[1] == N_FRAMES:
        return stored
    return stored[:, np.minimum(np.arange(N_FRAMES) // STEP, N_STEPS - 1)]


# ---------------------------------------------------------------------- scoring

@dataclass
class ScoredSet:
    """One frozen set after scoring. Everything is keyed by condition."""
    scores: Dict[str, np.ndarray]           # float32 [n, 1001, 2]
    labels: Dict[str, np.ndarray]           # bool [n, 1001, 2]
    groups: Dict[str, List[Optional[str]]]  # music group of each clip
    clips: Dict[str, List[str]]             # file name of each clip
    sung: Dict[str, np.ndarray]             # bool [n]: does the song of the clip have singing?


def load_set(folder) -> list:
    """Load a frozen set (load_frozen checks every file hash) and check it is complete."""
    from .mix import load_frozen
    clips = load_frozen(Path(folder))
    found = {c.condition for c in clips}
    if found != set(M.ALL_CONDITIONS):
        raise ValueError(f"{folder}: expected conditions {sorted(M.ALL_CONDITIONS)}, found {sorted(found)}")
    for c in clips:
        if c.condition in M.WITH_MUSIC and c.music_group is None:
            raise ValueError(f"{c.path}: a music clip without music_group cannot be resampled by music")
    return clips


@torch.inference_mode()
def run_detector(detector, audio: np.ndarray, device: str) -> np.ndarray:
    """[n, 320000] audio -> [n, 1001, 2] scores, in float32 with autocast switched off."""
    if audio.shape[1:] != (N_SAMPLES,):
        raise ValueError(f"expected clips of {N_SAMPLES} samples, got {audio.shape[1:]}")
    with torch.autocast(torch.device(device).type, enabled=False):
        out = detector.scores(torch.from_numpy(audio.astype(np.float32)).to(device))
    out = out.float().cpu().numpy()
    if out.shape != (len(audio), N_FRAMES, 2):
        raise ValueError(f"detector gave {out.shape}, expected {(len(audio), N_FRAMES, 2)}")
    if not np.isfinite(out).all():
        raise ValueError("the detector gave nan or inf scores")
    return out


def score_set(detector, clips: list, batch_size: int, device: str) -> ScoredSet:
    """Run the detector over all clips."""
    scores = np.concatenate([run_detector(detector, np.stack([c.audio() for c in clips[i:i + batch_size]]), device)
                             for i in range(0, len(clips), batch_size)])

    result = ScoredSet({}, {}, {}, {}, {})
    for name in M.ALL_CONDITIONS:
        rows = [i for i, c in enumerate(clips) if c.condition == name]
        result.scores[name] = scores[rows]
        result.labels[name] = np.stack([np.asarray(clips[i].frames, bool) for i in rows])
        result.groups[name] = [clips[i].music_group for i in rows]
        result.clips[name] = [Path(clips[i].path).name for i in rows]
        result.sung[name] = np.array([bool(clips[i].meta["has_vocals"]) for i in rows])
    return result


# ------------------------------------------------------------------- thresholds

@dataclass(frozen=True)
class OperatingPoint:
    """The thresholds, all from validation. Frozen: nothing may change them later."""
    music: float
    speech: float
    # Music threshold raised until validation speech-only false alarms are no
    # higher than the baseline's. None when there is no baseline to match.
    music_matched: Optional[float] = None


def choose_operating_point(val: ScoredSet, baseline_false_alarm_pct: Optional[float] = None) -> OperatingPoint:
    """Choose every threshold. Takes the validation set and nothing from test."""
    music = M.choose_threshold(val.scores, val.labels)
    matched = None
    if baseline_false_alarm_pct is not None:
        matched = M.threshold_for_false_alarms(val.scores["speech_only"][..., M.MUSIC],
                                               val.labels["speech_only"][..., M.MUSIC],
                                               baseline_false_alarm_pct, start=music)
    return OperatingPoint(music, M.choose_speech_threshold(val.scores, val.labels, val.sung), matched)


# ---------------------------------------------------------------------- results

def _measure(c: np.ndarray, groups, seed: int, statistic: str) -> dict:
    tp, fp, fn, tn = (int(v) for v in c.sum(0))
    value = M.f1(tp, fp, fn) if statistic == "f1" else M.false_alarm_pct(fp, tn)
    return {"metric": statistic, "value": value, "ci95": list(M.bootstrap_ci(c, groups, seed, statistic)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def results_for(data: ScoredSet, point: OperatingPoint, seed: int) -> Tuple[dict, dict]:
    """(results, per-clip counts) of one set at fixed thresholds.

    Row names: the seven conditions, "speech" (all conditions pooled),
    "music_as_speech" and "singing_as_speech" (songs without and with singing,
    playing alone: how much of the time was marked as speech), and
    "matched/<condition>" for the second operating point.
    """
    rows, per_clip = {}, {}

    def add(name, c, groups, statistic, clips):
        rows[name] = _measure(c, groups, seed, statistic)
        per_clip[name] = {"clips": clips, "groups": list(groups), "counts": c.tolist()}

    for prefix, threshold in (("", point.music), ("matched/", point.music_matched)):
        if threshold is None:
            continue
        for name in M.ALL_CONDITIONS:
            c = M.clip_counts(data.scores[name][..., M.MUSIC], data.labels[name][..., M.MUSIC], threshold)
            statistic = "f1" if name in M.WITH_MUSIC else "false_alarm"
            add(prefix + name, c, data.groups[name], statistic, data.clips[name])

    speech = np.concatenate([M.clip_counts(data.scores[n][..., M.SPEECH], data.labels[n][..., M.SPEECH],
                                           point.speech, M.speech_keep(data.labels[n], data.sung[n]))
                             for n in M.ALL_CONDITIONS])
    names = [f"{n}/{clip}" for n in M.ALL_CONDITIONS for clip in data.clips[n]]
    add("speech", speech, [None] * len(names), "f1", names)

    alone = np.concatenate([M.false_speech_counts(data.scores[n], data.labels[n], point.speech) for n in M.MUSIC_ALONE])
    sung = np.concatenate([data.sung[n] for n in M.MUSIC_ALONE])
    names = [(f"{n}/{clip}", group) for n in M.MUSIC_ALONE for clip, group in zip(data.clips[n], data.groups[n])]
    for row, wanted in (("music_as_speech", ~sung), ("singing_as_speech", sung)):
        if wanted.any():
            chosen = [names[i] for i in np.flatnonzero(wanted)]
            add(row, alone[wanted], [group for _, group in chosen], "false_alarm", [clip for clip, _ in chosen])
    return rows, per_clip


def compare(before: dict, after: dict, seed: int) -> dict:
    """Change (after - before) on test for every row, with a paired interval.

    "matched/<condition>" of the new model is compared with the plain
    <condition> of the baseline: that is the baseline's own operating point.
    """
    changes = {}
    for name, row in after["test"]["results"].items():
        base = name.removeprefix("matched/")
        a, b = before["test"]["per_clip"][base], after["test"]["per_clip"][name]
        if a["clips"] != b["clips"] or a["groups"] != b["groups"]:
            raise ValueError(f"{name}: the baseline lists different clips")
        ci = M.paired_bootstrap_ci(a["counts"], b["counts"], b["groups"], seed, row["metric"])
        old = before["test"]["results"][base]["value"]
        # A row without any positive label has no F1, so it has no change either.
        value = float("nan") if old is None or not math.isfinite(row["value"]) else row["value"] - old
        changes[name] = {"value": value, "ci95": list(ci)}
    return changes


def _cell(row: Optional[dict], sign: str = "") -> str:
    if row is None or row["value"] is None or not math.isfinite(row["value"]):
        return "" if row is None else "n/a"
    low, high = row["ci95"]
    if low is None or not math.isfinite(low):
        return f"{row['value']:{sign}.1f}"
    return f"{row['value']:{sign}.1f} ({low:{sign}.1f} to {high:{sign}.1f})"


def format_table(before: dict, after: Optional[dict] = None, changes: Optional[dict] = None) -> str:
    """The before/after table of issue #7 as markdown. Without `after`, it stays blank."""
    def line(title, metric, name, after_name=None):
        b = before["test"]["results"].get(name)
        key = after_name or name
        a = after["test"]["results"].get(key) if after else None
        return f"| {title} | {metric} | {_cell(b)} | {_cell(a)} | {_cell((changes or {}).get(key), '+')} |"

    def mean(result, prefix=""):
        if result is None:
            return ""
        return f"{np.mean([result['test']['results'][prefix + c]['value'] for c in M.MUSIC_CONDITIONS]):.1f}"

    lines = ["| Test | Metric | Before | After | Change |", "|---|---|---:|---:|---:|"]
    lines += [line(TITLES[c], "music F1", c) for c in M.MUSIC_CONDITIONS]
    lines += [OPENBMAT_BLANK,
              line("False alarms, speech only", "% of time", "speech_only"),
              line("Music without singing, alone: marked as speech", "% of time", "music_as_speech"),
              line("*Extra:* songs with singing, alone: marked as speech", "% of time", "singing_as_speech"),
              line("*Extra:* normal music alone", "music F1", "music_normal_alone"),
              f"| *Extra:* mean of the four music rows | music F1 | {mean(before)} | {mean(after)} | |",
              line("*Extra:* false alarms, noise only", "% of time", "noise_only"),
              line("*Extra:* speech", "speech F1", "speech")]
    lines += [line(f"*Extra, matched false alarms:* {TITLES[c].lower()}", "music F1", c, f"matched/{c}")
              for c in M.MUSIC_CONDITIONS]
    lines += [line("*Extra, matched false alarms:* speech only", "% of time", "speech_only", "matched/speech_only"),
              "",
              "Brackets: 95% interval, resampled by music group (by clip where there is no music, and for speech F1).",
              "Matched false alarms: the After threshold is raised until its validation speech-only "
              "false alarms are no higher than Before's."]
    return "\n".join(lines)


# --------------------------------------------------------------------- baseline

def check_sets(val_dir: Path, test_dir: Path) -> str:
    """Refuse swapped or mismatched frozen sets. Returns their common splits hash.

    Sets made from two different splits files can share songs with each other's
    training data, and swapped folders would choose thresholds on the test set.
    """
    from .mix import frozen_info
    found = {}
    for want, folder in (("val", val_dir), ("test", test_dir)):
        info = frozen_info(folder)
        if info["split"] != want:
            raise ValueError(f"--{want} {folder} is a frozen {info['split']!r} set")
        found[want] = info["splits_hash"]
    if found["val"] != found["test"]:
        raise ValueError("the val and test sets were made from different splits files")
    return found["val"]


def load_baseline(path: Path, set_hashes: Dict[str, str]) -> dict:
    """Read an earlier result; refuse it if it was measured on other clips."""
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("format") != FORMAT:
        raise ValueError(f"{path} is not a result file of this evaluator (format {FORMAT})")
    if result["checkpoint"]["kind"] != "panns":
        raise ValueError(f"{path} does not hold results of the original PANNs, so it cannot be the Before column")
    for split, digest in set_hashes.items():
        if result["sets"][split]["set_json_sha256"] != digest:
            raise ValueError(f"{path} used a different frozen {split} set, so the numbers cannot be compared")
    return result


# ------------------------------------------------------------------------- main

def _set_info(folder: Path, digest: str, data: ScoredSet) -> dict:
    return {"path": str(folder), "set_json_sha256": digest,
            "clips": {c: len(v) for c, v in data.clips.items()},
            "distinct_music_groups": {c: len({g for g in v if g is not None}) for c, v in data.groups.items()}}


def _save(out: Path, result: dict, val: ScoredSet, test: ScoredSet) -> None:
    """Scores first, JSON last, each through a temporary file: a JSON that exists is complete."""
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for split, data in (("val", val), ("test", test)):
        for c in M.ALL_CONDITIONS:
            arrays[f"{split}/{c}/scores"] = to_steps(data.scores[c])
            arrays[f"{split}/{c}/labels"] = data.labels[c]
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, scores_path(out))
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(_json_safe(result), indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, out)


def evaluate(checkpoint, val_dir, test_dir, out, baseline_json=None, batch_size: int = 16,
             device: str = "auto", seed: int = 0, overwrite: bool = False) -> dict:
    """Do everything described at the top of this file and return the saved result."""
    checkpoint, val_dir, test_dir, out = Path(checkpoint), Path(val_dir), Path(test_dir), Path(out)
    if out.suffix != ".json":
        raise ValueError(f"--out must end in .json, got {out}")
    if baseline_json is not None and Path(baseline_json).resolve() == out.resolve():
        raise ValueError("--out is the baseline file itself; choose another name")
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} already exists; use another name, or --overwrite to replace it")
    hashes = {"val": sha256(val_dir / "set.json"), "test": sha256(test_dir / "set.json")}
    if hashes["val"] == hashes["test"]:
        raise ValueError("--val and --test are the same set")
    splits_hash = check_sets(val_dir, test_dir)
    baseline = load_baseline(Path(baseline_json), hashes) if baseline_json is not None else None

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    from .detector import load_detector
    detector = load_detector(checkpoint, device)
    if detector.kind != "panns" and detector.split_hash != splits_hash:
        raise ValueError(f"{checkpoint} was trained with another splits file than these frozen sets, "
                         "so it may have heard test songs or speakers in training")

    # 1 and 2: validation, then the thresholds. Test has not been opened yet.
    val_clips = load_set(val_dir)
    print(f"scoring {len(val_clips)} validation clips ...", flush=True)
    val = score_set(detector, val_clips, batch_size, device)
    limit = baseline["val"]["results"]["speech_only"]["value"] if baseline else None
    point = choose_operating_point(val, limit)

    # 3: test, with the thresholds fixed.
    test_clips = load_set(test_dir)
    shared = {c.music_group for c in val_clips} & {c.music_group for c in test_clips} - {None}
    if shared:
        raise ValueError(f"validation and test share music: {sorted(shared)[:5]}")
    print(f"scoring {len(test_clips)} test clips ...", flush=True)
    test = score_set(detector, test_clips, batch_size, device)

    result = {
        "format": FORMAT,
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "checkpoint": {"path": str(checkpoint), "sha256": sha256(checkpoint), "kind": detector.kind},
        "splits_hash": splits_hash,
        "sets": {"val": _set_info(val_dir, hashes["val"], val), "test": _set_info(test_dir, hashes["test"], test)},
        "git": git_state(),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
        "torch": torch.__version__,
        "batch_size": batch_size,
        "seed": seed,
        "thresholds": asdict(point),
        "openbmat": "not available",
    }
    for split, data in (("val", val), ("test", test)):
        rows, per_clip = results_for(data, point, seed)
        result[split] = {"summary": M.summarise(data.scores, data.labels, point.music, point.speech, data.sung),
                         "results": rows, "per_clip": per_clip}
    if baseline:
        result["baseline"] = {"path": str(baseline_json), "sha256": sha256(baseline_json),
                              "checkpoint": baseline["checkpoint"], "thresholds": baseline["thresholds"]}
        result["changes"] = compare(baseline, result, seed)
        result["table"] = format_table(baseline, result, result["changes"])
    else:
        result["table"] = format_table(result)
    _save(out, result, val, test)
    print(result["table"])
    print(f"wrote {out} and {scores_path(out)}")
    return result


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="original PANNs file or one of ours")
    p.add_argument("--val", required=True, help="frozen validation folder")
    p.add_argument("--test", required=True, help="frozen test folder")
    p.add_argument("--out", required=True, help="result file, e.g. runs/baseline.json")
    p.add_argument("--baseline-json", default=None, help="earlier result to fill the Before column")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=0, help="for the intervals only")
    p.add_argument("--overwrite", action="store_true", help="replace an existing --out file")
    a = p.parse_args(argv)
    if a.batch_size < 1:
        p.error("--batch-size must be at least 1")
    return evaluate(a.checkpoint, a.val, a.test, a.out, a.baseline_json, a.batch_size, a.device, a.seed, a.overwrite)


if __name__ == "__main__":
    main()
