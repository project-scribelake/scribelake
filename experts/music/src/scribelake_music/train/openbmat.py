"""Score the original and the fine-tuned detector on OpenBMAT, our real TV audio.

    python -m scribelake_music.train.openbmat --data data/openbmat \
        --before runs/baseline.json --after runs/ft1_test.json --out runs/ft1_openbmat.json

OpenBMAT is for TESTING ONLY. Nothing is chosen here: checkpoints and thresholds
come from the two result files of evaluate.py, where validation fixed them.

We wrote this before we had access to the files. The layout comes from the
dataset paper (doi.org/10.5334/tismir.29) and from two public projects that read
the real files (biboamy/TVSM-dataset and Ighina/Audio-Topic-Segmentation):

    <data>/audio/**/<name>.wav                 1,647 files, about 60 s, 22,050 Hz mono
    <data>/annotations/json/MD_mapping.json
        {"annotations": {<annotator>: {<name>: {"0": {"start": s, "end": s, "class": "music"}}}}}

Because nobody here had seen the data, every surprise is an error, and the
labels must first reproduce numbers from the paper (see `check_against_paper`).

How a file is scored: resampled to 32 kHz and cut into 10 s windows, the length
the models know and the thresholds were chosen on. If a file is not a multiple
of 10 s, the last window ends at the end of the file and only fills in what is
still missing, so the model never hears artificial silence.

Three people labelled every file, so there are three ways to count. All use
10 ms frames, pooled over all files:
  music           at least two of the three heard music. THE number for the table.
  full_agreement  only the frames where all three agree.
  annotator/<x>   against one person. The paper reports the mean of these three.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from . import evaluate as E
from . import metrics as M

FORMAT = 1
RATE, HOP = 22_050, 320                  # rate of the files; samples per 10 ms frame at 32 kHz
WINDOW = 1000                            # frames per 10 s window
UNLABELLED = -1
MAX_LEFT_OUT_PCT = 1.0                   # more frames without three clear labels than this: stop

# From the paper: number of files, table 2 (MD mapping, full agreement) and table 3.
PAPER_FILES = 1647
PAPER_FULL_AGREEMENT = 94.78
PAPER_NO_MUSIC = (48.94, 50.02, 50.34)   # % of the audio, one value per annotator
TOLERANCE = 0.5                          # percentage points


# ----------------------------------------------------------------------- labels

def _is_music(name: str) -> bool:
    key = re.sub("[^a-z]", "", str(name).lower())
    if key not in ("music", "nomusic", "nonmusic"):
        raise ValueError(f"unknown class {name!r} in the annotations; expected music or no music")
    return key == "music"


def _frame(seconds: float) -> int:
    """First 10 ms frame at or after this time. Frame k is at k * 10 ms, as in mix.py."""
    return max(0, math.ceil(round(seconds * 100, 6)))


def frames_from_segments(segments: dict) -> np.ndarray:
    """One person's labels of one file: int8 per frame, 1 music, 0 no music.

    A frame that no segment covers, or that two segments label differently, is
    UNLABELLED. We leave such frames out and count them, rather than guess.
    """
    parts = [(float(s["start"]), float(s["end"]), _is_music(s["class"])) for s in segments.values()]
    if not parts:
        raise ValueError("no segments")
    if any(not 0 <= a <= b < math.inf for a, b, _ in parts):
        raise ValueError(f"impossible segment times: {parts[:5]}")
    n = _frame(max(b for _, b, _ in parts))
    heard = np.zeros((2, n), bool)
    for a, b, music in parts:
        heard[int(music), _frame(a):_frame(b)] = True
    return np.where(heard[0] == heard[1], UNLABELLED, heard[1]).astype(np.int8)


def load_labels(path: Path) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """(annotators, {file name: int8 [3, frames]}) from MD_mapping.json."""
    people = json.loads(path.read_text(encoding="utf-8"))["annotations"]
    names = sorted(people)
    if len(names) != 3:
        raise ValueError(f"{path}: expected 3 annotators, found {names}")
    if not set(people[names[0]]) == set(people[names[1]]) == set(people[names[2]]):
        raise ValueError(f"{path}: the annotators did not label the same files")
    labels = {}
    for name in sorted(people[names[0]]):
        try:
            rows = [frames_from_segments(people[who][name]) for who in names]
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"{path}: cannot read the labels of {name}: {e!r}") from e
        n = max(len(r) for r in rows)
        labels[name] = np.stack([np.pad(r, (0, n - len(r)), constant_values=UNLABELLED) for r in rows])
    return names, labels


def _all_agree(y: np.ndarray) -> np.ndarray:
    return (y == y[0]).all(0) & (y[0] != UNLABELLED)


def agreement(labels: Dict[str, np.ndarray]) -> dict:
    """The numbers the paper publishes, computed from the labels as we read them."""
    everything = np.concatenate(list(labels.values()), axis=1)
    return {"files": len(labels),
            "full_agreement_pct": float(np.mean([100.0 * _all_agree(y).mean() for y in labels.values()])),
            "no_music_pct": [float(100.0 * (row == 0).mean()) for row in everything]}


def check_against_paper(found: dict) -> None:
    """Stop if our reading of the labels does not give the paper's own numbers.

    This is how we notice a wrong unit, a swapped class or a missing part. Which
    annotator is number 1 in the paper is not known, so the shares are sorted.
    """
    pairs = [(found["full_agreement_pct"], PAPER_FULL_AGREEMENT),
             *zip(sorted(found["no_music_pct"]), sorted(PAPER_NO_MUSIC))]
    if found["files"] != PAPER_FILES or any(not abs(a - b) <= TOLERANCE for a, b in pairs):
        raise ValueError(
            "the labels do not match the dataset paper, so we may be reading them wrongly. "
            f"Found {found}; the paper has {PAPER_FILES} files, {PAPER_FULL_AGREEMENT}% full agreement "
            f"and {PAPER_NO_MUSIC}% without music")


# ------------------------------------------------------------------------ audio

def find_audio(folder: Path, names) -> Dict[str, Path]:
    """{file name: path}. Every labelled file must have audio, and the other way round."""
    found: Dict[str, Path] = {}
    for p in sorted(folder.rglob("*.wav")):
        if p.name.startswith("._"):  # left behind by macOS, not audio
            continue
        if p.stem in found:
            raise ValueError(f"two audio files are called {p.stem}: {found[p.stem]} and {p}")
        found[p.stem] = p
    no_audio, no_labels = sorted(set(names) - set(found)), sorted(set(found) - set(names))
    if no_audio or no_labels:
        raise ValueError(f"audio and labels do not match in {folder}: {len(no_audio)} files without audio "
                         f"{no_audio[:3]}, {len(no_labels)} without labels {no_labels[:3]}")
    return found


def to_32k(data: bytes, name: str) -> np.ndarray:
    """The bytes of one WAV file -> float32 at 32 kHz."""
    x, rate = sf.read(io.BytesIO(data), dtype="float32")
    if rate != RATE or x.ndim != 1:
        raise ValueError(f"{name}: expected mono at {RATE} Hz, found {rate} Hz with shape {x.shape}")
    return resample_poly(x, 640, 441).astype(np.float32)


def window_starts(n_frames: int) -> List[int]:
    """First frame of each 10 s window. The last one moves back to end with the file."""
    if n_frames < WINDOW:
        raise ValueError("shorter than 10 s")
    starts = list(range(0, n_frames - WINDOW + 1, WINDOW))
    return starts if starts[-1] + WINDOW == n_frames else starts + [n_frames - WINDOW]


def stitch(windows: np.ndarray, starts: List[int], n_frames: int) -> np.ndarray:
    """[windows, 1001] -> [n_frames]. Where windows overlap, the earlier one counts."""
    out, done = np.empty(n_frames, np.float32), 0
    for scores, start in zip(windows, starts):
        out[done:start + WINDOW] = scores[done - start:WINDOW]
        done = start + WINDOW
    return out


# ---------------------------------------------------------------------- results

def results_for(scores: Dict[str, np.ndarray], labels: Dict[str, np.ndarray], annotators: List[str],
                thresholds: dict, seed: int) -> dict:
    """Same layout as evaluate.py ("results" and "per_clip"), so its tools work here too.

    The files are different recordings, so the intervals resample files. Two
    recordings can still be of one TV show, which makes them a little too narrow.
    """
    names = list(labels)
    wanted = [("music", "f1"), ("false_alarm", "false_alarm"), ("full_agreement", "f1"),
              *((f"annotator/{a}", "f1") for a in annotators)]
    runs = [("", thresholds["music"], wanted)]
    if thresholds.get("music_matched") is not None:
        runs.append(("matched/", thresholds["music_matched"], wanted[:2]))
    out = {"results": {}, "per_clip": {}}
    for prefix, threshold, rows in runs:
        for row, statistic in rows:
            counts = []
            for n in names:
                y = labels[n]
                keep = (y != UNLABELLED).all(0)
                truth = (y == 1).sum(0) >= 2
                if row == "full_agreement":
                    keep = _all_agree(y)
                elif row.startswith("annotator/"):
                    truth = y[annotators.index(row.split("/", 1)[1])] == 1
                counts.append(M.clip_counts(scores[n][None], truth[None], threshold, keep[None])[0])
            groups = [None] * len(names)
            out["results"][prefix + row] = E._measure(np.array(counts), groups, seed, statistic)
            out["per_clip"][prefix + row] = {"clips": names, "groups": groups, "counts": np.array(counts).tolist()}
    return out


def format_tables(issue_table: str, before: dict, after: dict, changes: dict, annotators: List[str]) -> str:
    """The table of issue #7 with its OpenBMAT line filled in, and a small one with details."""
    def cells(name):
        b, a = before["results"][name.removeprefix("matched/")], after["results"][name]
        return f"{E._cell(b)} | {E._cell(a)} | {E._cell(changes[name], '+')} |"

    def mean(result):
        return float(np.mean([result["results"][f"annotator/{a}"]["value"] for a in annotators]))

    if issue_table.count(E.OPENBMAT_BLANK) != 1:
        raise ValueError("the After result has no empty OpenBMAT line to fill in")
    b, a = mean(before), mean(after)
    lines = [issue_table.replace(E.OPENBMAT_BLANK, f"| OpenBMAT | music F1 | {cells('music')}"), "",
             "| OpenBMAT in detail | Metric | Before | After | Change |", "|---|---|---:|---:|---:|",
             f"| At least two of three annotators heard music | music F1 | {cells('music')}",
             f"| False alarms | % of time without music | {cells('false_alarm')}",
             f"| Only where all three agree | music F1 | {cells('full_agreement')}",
             f"| Mean over the three annotators, as in the dataset paper | music F1 | {b:.1f} | {a:.1f} | {a - b:+.1f} |"]
    if "matched/music" in after["results"]:
        lines += [f"| *Matched false alarms* | music F1 | {cells('matched/music')}",
                  f"| *Matched false alarms:* false alarms | % of time without music | {cells('matched/false_alarm')}"]
    return "\n".join(lines + ["", "OpenBMAT brackets: 95% interval, resampled by file."])


# ------------------------------------------------------------------------- main

def load_pair(before: Path, after: Path) -> Tuple[dict, dict]:
    """The two result files. `after` must have been compared with exactly this `before`."""
    a = json.loads(after.read_text(encoding="utf-8"))
    if a.get("format") != E.FORMAT or "sets" not in a:
        raise ValueError(f"{after} is not a result file of evaluate.py (format {E.FORMAT})")
    if a["checkpoint"]["kind"] == "panns" or a.get("baseline", {}).get("sha256") != E.sha256(before):
        raise ValueError(f"{after} must be a fine-tuned model that evaluate.py compared with {before}")
    # evaluate.py already checked that this baseline is the original PANNs on the same frozen sets.
    return json.loads(before.read_text(encoding="utf-8")), a


def checkpoint_of(result: dict) -> Path:
    """The checkpoint a result was measured with, found again and proven to be the same file."""
    path = Path(result["checkpoint"]["path"].replace("\\", "/"))
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run this from the folder where evaluate.py was run")
    if E.sha256(path) != result["checkpoint"]["sha256"]:
        raise ValueError(f"{path} has changed since its result was saved")
    return path


def evaluate(data, before, after, out, device: str = "auto", seed: int = 0, overwrite: bool = False,
             check_paper: bool = True) -> dict:
    """Score both models on the same audio and return the saved result.

    check_paper=False is only for stand-in data in tests; the command always checks.
    """
    data, before, after, out = Path(data), Path(before), Path(after), Path(out)
    if out.suffix != ".json":
        raise ValueError(f"--out must end in .json, got {out}")
    if out.resolve() in (before.resolve(), after.resolve()):
        raise ValueError("--out is one of the input files; choose another name")
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} already exists; use another name, or --overwrite to replace it")
    label_file = data / "annotations" / "json" / "MD_mapping.json"
    if not label_file.is_file():
        raise FileNotFoundError(f"{label_file} not found; --data must be the folder that holds annotations/ and audio/")

    # Everything that can go wrong with the files is checked before a model runs.
    saved = dict(zip(("before", "after"), load_pair(before, after)))
    checkpoints = {k: checkpoint_of(r) for k, r in saved.items()}
    annotators, labels = load_labels(label_file)
    found = agreement(labels)
    if check_paper:
        check_against_paper(found)
    audio = find_audio(data / "audio", labels)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    from .detector import load_detector
    detectors = {k: load_detector(p, device) for k, p in checkpoints.items()}
    scores: Dict[str, Dict[str, np.ndarray]] = {k: {} for k in detectors}
    steps: Dict[str, list] = {k: [] for k in detectors}
    digest, starts_of = hashlib.sha256(), {}
    for i, name in enumerate(labels):
        raw = audio[name].read_bytes()
        digest.update(name.encode() + hashlib.sha256(raw).digest())
        x = to_32k(raw, name)
        n, y = len(x) // HOP, labels[name]
        # Labels in milliseconds, or of another file, would not end where the audio ends.
        if abs(y.shape[1] - n) > 50:
            raise ValueError(f"{name}: the audio lasts {n / 100} s but the labels end at {y.shape[1] / 100} s")
        labels[name] = np.pad(y[:, :n], ((0, 0), (0, max(0, n - y.shape[1]))), constant_values=UNLABELLED)
        starts = starts_of[name] = window_starts(n)
        batch = np.stack([x[s * HOP:s * HOP + E.N_SAMPLES] for s in starts])
        for k, detector in detectors.items():  # the same audio for both, by construction
            s = E.run_detector(detector, batch, device)
            scores[k][name] = stitch(s[..., M.MUSIC], starts, n)
            steps[k].append(E.to_steps(s)[..., M.MUSIC])
        if (i + 1) % 100 == 0 or i + 1 == len(labels):
            print(f"scored {i + 1} of {len(labels)} files", flush=True)

    unclear = np.concatenate([(y == UNLABELLED).any(0) for y in labels.values()])
    left_out = float(100.0 * unclear.mean())
    if left_out > MAX_LEFT_OUT_PCT:
        raise ValueError(f"{left_out:.2f}% of the frames have no clear label from all three annotators")

    result = {
        "format": FORMAT,
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "openbmat": {"path": str(data), "labels_sha256": E.sha256(label_file), "audio_sha256": digest.hexdigest(),
                     "hours": len(unclear) / 360_000, "annotators": annotators, "left_out_pct": left_out,
                     "agreement": found, "checked_against_paper": check_paper},
        "git": E.git_state(),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
        "torch": torch.__version__,
        "seed": seed,
    }
    for k, path in (("before", before), ("after", after)):
        thresholds = saved[k]["thresholds"]
        result[k] = {"from": {"path": str(path), "sha256": E.sha256(path)}, "checkpoint": saved[k]["checkpoint"],
                     "thresholds": thresholds, **results_for(scores[k], labels, annotators, thresholds, seed)}
    result["changes"] = E.compare({"test": result["before"]}, {"test": result["after"]}, seed)
    result["table"] = format_tables(saved["after"]["table"], result["before"], result["after"],
                                    result["changes"], annotators)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")  # scores first, JSON last: a JSON that exists is complete
    np.savez_compressed(tmp, files=np.array(list(labels)), frames=np.array([y.shape[1] for y in labels.values()]),
                        windows=np.array([len(s) for s in starts_of.values()]),
                        window_starts=np.concatenate([np.array(s) for s in starts_of.values()]),
                        labels=np.concatenate(list(labels.values()), axis=1),
                        **{k: np.concatenate(v) for k, v in steps.items()})
    os.replace(tmp, E.scores_path(out))
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(E._json_safe(result), indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, out)
    print(result["table"])
    print(f"wrote {out} and {E.scores_path(out)}")
    return result


def main(argv: Optional[List[str]] = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="OpenBMAT folder, the one that holds annotations/ and audio/")
    p.add_argument("--before", required=True, help="result of the original model, e.g. runs/baseline.json")
    p.add_argument("--after", required=True, help="result of the fine-tuned model, made with that --baseline-json")
    p.add_argument("--out", required=True, help="result file, e.g. runs/ft1_openbmat.json")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=0, help="for the intervals only")
    p.add_argument("--overwrite", action="store_true", help="replace an existing --out file")
    a = p.parse_args(argv)
    return evaluate(a.data, a.before, a.after, a.out, a.device, a.seed, a.overwrite)


if __name__ == "__main__":
    main()
