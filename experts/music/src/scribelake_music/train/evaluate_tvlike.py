"""Compare the original and a fine-tuned detector on the TV-like validation set (tvlike.py).

    python -m scribelake_music.train.evaluate_tvlike --set data/frozen_tv1/val \
        --before runs/baseline2.json --after runs/ft2_test.json --out runs/ft2_tv1.json

--before and --after are result files of evaluate.py. They name the checkpoints and
hold the thresholds, which were chosen on the old validation set.

The rows:
  talk          % of the time marked as music in talk without music: false alarms.
                Also for each collection and each kind of microphone.
  music_louder, music_equal, music_much_quieter
                music F1 of the same talk with a song, as in evaluate.py.
  real_music    % of the time marked as music at dinner parties with music in the
                room. We do not know where it can be heard, so 100% may not be possible.
  speech        speech F1 in the talk without music: does the detector still hear the talk?
"matched/..." is the same with the raised music threshold, if the result file has one.
That is the threshold our pipeline uses.

This is validation data, so we may also ask what music threshold it would choose itself.
"chosen_here" holds, for each model, what happens at such a threshold:
  best_f1       the highest mean music F1 of the three mixes,
  as_original   only for the fine-tuned model: the lowest one, not below the one in use,
                with no more false alarms in talk than the original has now.
Nothing in the models or in the pipeline is changed by this.

Intervals: clips of the same people in the same room are alike, and so are clips with
the same song. We draw by people and room; for the mixes also by song, and then
report the wider one.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from . import evaluate as E
from . import metrics as M
from .mix import frozen_info
from .openbmat import checkpoint_of, load_pair
from .tvlike import MIXES, load

FORMAT = 1
# Row: (title, condition, collection, microphone)
MARKED = {
    "talk": ("**All talk without music**", "speech_only", None, None),
    "talk/notsofar": ("Office meetings, conference device in the room (NOTSOFAR-1)", "speech_only", "notsofar", None),
    "talk/ami/close": ("Meetings, headsets (AMI)", "speech_only", "ami", "close"),
    "talk/ami/far": ("Meetings, room microphone (AMI)", "speech_only", "ami", "far"),
    "talk/voxpopuli": ("Speeches in parliament, 16 languages (VoxPopuli)", "speech_only", "voxpopuli", None),
    "talk/dipco/close": ("Dinner parties, close microphones (DiPCo)", "speech_only", "dipco", "close"),
    "talk/dipco/far": ("Dinner parties, far microphone (DiPCo)", "speech_only", "dipco", "far"),
    "real_music": ("*Not checked by ear:* dinner parties with music in the room", "real_music", None, None),
    "real_music/close": ("- close microphones", "real_music", None, "close"),
    "real_music/far": ("- far microphone", "real_music", None, "far"),
}


def _widest(interval, *counts, groupings: List[list], seed: int, statistic: str) -> List[float]:
    found = [interval(*counts, groups, seed, statistic) for groups in groupings]
    return list(max(found, key=lambda ci: ci[1] - ci[0]))


def _mean_f1(scores: np.ndarray, clips: list, threshold: float) -> float:
    """Mean music F1 of the three mixes."""
    values = []
    for condition in MIXES:
        rows = [i for i, c in enumerate(clips) if c.condition == condition]
        labels = np.stack([clips[i].frames[:, M.MUSIC] for i in rows])
        values.append(M.f1(*M.counts(scores[rows][..., M.MUSIC], labels, threshold)[:3]))
    return float(np.mean(values))


def results_for(scores: np.ndarray, clips: list, thresholds: dict, seed: int) -> dict:
    """{"results", "per_clip"} in the layout of evaluate.py, at fixed thresholds."""
    out: dict = {"results": {}, "per_clip": {}}
    labels = np.stack([c.frames for c in clips])

    def add(name: str, rows: List[int], column: int, truth: np.ndarray, threshold: float, statistic: str) -> None:
        if not rows:
            return
        counts = M.clip_counts(scores[rows][..., column], truth[rows], threshold)
        groups = [clips[i].meta["group"] for i in rows]
        songs = [clips[i].music_group for i in rows] if statistic == "f1" and column == M.MUSIC else None
        row = E._measure(counts, groups, seed, statistic)
        row["ci95"] = _widest(M.bootstrap_ci, counts, groupings=[groups, songs] if songs else [groups],
                              seed=seed, statistic=statistic)
        out["results"][name] = row
        out["per_clip"][name] = {"clips": [Path(clips[i].path).name for i in rows], "groups": groups, "songs": songs,
                                 "counts": counts.tolist()}

    # "Marked as music, % of the time" counts every frame as if it had no music.
    nothing = np.zeros(labels.shape[:2], dtype=bool)
    for prefix, threshold in (("", thresholds["music"]), ("matched/", thresholds.get("music_matched"))):
        if threshold is None:
            continue
        for name, (_, condition, source, mic) in MARKED.items():
            rows = [i for i, c in enumerate(clips) if c.condition == condition
                    and source in (None, c.meta["source"]) and mic in (None, c.meta["mic"])]
            add(prefix + name, rows, M.MUSIC, nothing, threshold, "false_alarm")
        for condition in MIXES:
            rows = [i for i, c in enumerate(clips) if c.condition == condition]
            add(prefix + condition, rows, M.MUSIC, labels[..., M.MUSIC], threshold, "f1")
    rows = [i for i, c in enumerate(clips) if c.condition == "speech_only"]
    add("speech", rows, M.SPEECH, labels[..., M.SPEECH], thresholds["speech"], "f1")
    return out


def compare(before: dict, after: dict, seed: int) -> dict:
    """Change (after - before) of every row, with a paired interval. "matched/x" is compared with x."""
    changes = {}
    for name, row in after["results"].items():
        base = name.removeprefix("matched/")
        a, b = before["per_clip"][base], after["per_clip"][name]
        if a["clips"] != b["clips"]:
            raise ValueError(f"{name}: the two models were scored on different clips")
        ci = _widest(M.paired_bootstrap_ci, a["counts"], b["counts"],
                     groupings=[b["groups"], b["songs"]] if b["songs"] else [b["groups"]], seed=seed,
                     statistic=row["metric"])
        changes[name] = {"value": row["value"] - before["results"][base]["value"], "ci95": ci}
    return changes


def chosen_here(scores: np.ndarray, clips: list, original_pct: Optional[float] = None, in_use: float = 0.0) -> dict:
    """The music thresholds this set would choose for a model, and what they lead to."""
    by = {c: [i for i, x in enumerate(clips) if x.condition == c] for c in ("speech_only",) + MIXES}
    labels = np.stack([c.frames for c in clips])
    talk = scores[by["speech_only"]][..., M.MUSIC]
    nothing = np.zeros(talk.shape, dtype=bool)
    found = {"best_f1": M.choose_threshold({c: scores[by[c]] for c in MIXES}, {c: labels[by[c]] for c in MIXES}, MIXES)}
    if original_pct is not None:
        found["as_original"] = M.threshold_for_false_alarms(talk, nothing, original_pct, start=in_use)
    return {name: {"threshold": t, "talk_marked_as_music_pct": M.false_alarm_pct((talk >= t).sum(), (talk < t).sum()),
                   "mean_music_f1": _mean_f1(scores, clips, t)} for name, t in found.items()}


def format_table(before: dict, after: dict, changes: dict, chosen: dict) -> str:
    """The comparison as markdown, with the threshold our pipeline uses for the fine-tuned model."""
    prefix = "matched/" if "matched/talk" in after["results"] else ""

    def line(title, metric, name):
        key = name if name == "speech" else prefix + name
        return (f"| {title} | {metric} | {E._cell(before['results'][name])} | {E._cell(after['results'][key])} "
                f"| {E._cell(changes[key], '+')} |")

    lines = ["| TV-like validation set | | Original | Fine-tuned | Change |", "|---|---|---:|---:|---:|"]
    lines += [line(MARKED[name][0], "% marked as music", name) for name in MARKED
              if name.startswith("talk") and name in before["results"]]
    lines += [line(f"The same talk: {E.TITLES[c].lower()}", "music F1", c) for c in MIXES]
    lines.append(f"| Mean of these three | music F1 | {before['mean_music_f1']['']:.1f} "
                 f"| {after['mean_music_f1'][prefix]:.1f} | |")
    lines += [line(MARKED[name][0], "% marked as music", name) for name in MARKED
              if name.startswith("real_music") and name in before["results"]]
    lines += [line("Speech in the talk without music", "speech F1", "speech"), "",
              "Brackets: 95% interval, drawn by people and room; for music F1 also by song, and the wider one is shown."]
    in_use = after["thresholds"]["music_matched" if prefix else "music"]
    for who, name, now, title in (("Original", "best_f1", before["thresholds"]["music"], "best music F1 on this set"),
                                  ("Fine-tuned", "best_f1", in_use, "best music F1 on this set"),
                                  ("Fine-tuned", "as_original", in_use, "false alarms in talk as low as the original's")):
        c = chosen["before" if who == "Original" else "after"][name]
        lines.append(f"{who}, if this set chose the threshold ({title}): {c['threshold']:.4f} instead of {now:.4f}, "
                     f"{c['talk_marked_as_music_pct']:.1f}% of the talk marked as music, mean music F1 {c['mean_music_f1']:.1f}.")
    return "\n".join(lines)


def evaluate(folder, before, after, out, batch_size: int = 16, device: str = "auto", seed: int = 0,
             overwrite: bool = False) -> dict:
    """Score both models on the same clips and return the saved result."""
    folder, before, after, out = Path(folder), Path(before), Path(after), Path(out)
    if out.suffix != ".json":
        raise ValueError(f"--out must end in .json, got {out}")
    if out.resolve() in (before.resolve(), after.resolve()):
        raise ValueError("--out is one of the input files; choose another name")
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} already exists; use another name, or --overwrite to replace it")
    saved = dict(zip(("before", "after"), load_pair(before, after)))
    info = frozen_info(folder)
    for r in saved.values():
        if r["splits_hash"] != info["splits_hash"]:
            raise ValueError(f"{folder} was made with another splits file than these results, so a model may "
                             "have heard its songs in training")
    checkpoints = {k: checkpoint_of(r) for k, r in saved.items()}
    clips = load(folder)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    from .detector import load_detector
    detectors = {k: load_detector(p, device) for k, p in checkpoints.items()}
    parts: Dict[str, list] = {k: [] for k in detectors}
    for i in range(0, len(clips), batch_size):
        audio = np.stack([c.audio() for c in clips[i:i + batch_size]])
        for k, detector in detectors.items():
            parts[k].append(E.run_detector(detector, audio, device))
        if (i // batch_size + 1) % 25 == 0 or i + batch_size >= len(clips):
            print(f"scored {min(i + batch_size, len(clips))} of {len(clips)} clips", flush=True)
    scores = {k: np.concatenate(v) for k, v in parts.items()}

    result = {
        "format": FORMAT,
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "set": {"path": str(folder), "set_json_sha256": E.sha256(folder / "set.json"), "set_hash": info["set_hash"],
                "groups": len({c.meta["group"] for c in clips}), "songs": len({c.music_group for c in clips} - {None})},
        "git": E.git_state(),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
        "torch": torch.__version__,
        "batch_size": batch_size,
        "seed": seed,
    }
    for k, path in (("before", before), ("after", after)):
        thresholds = saved[k]["thresholds"]
        used = {"": thresholds["music"], "matched/": thresholds.get("music_matched")}
        result[k] = {"from": {"path": str(path), "sha256": E.sha256(path)}, "checkpoint": saved[k]["checkpoint"],
                     "thresholds": thresholds, **results_for(scores[k], clips, thresholds, seed),
                     "mean_music_f1": {p: _mean_f1(scores[k], clips, t) for p, t in used.items() if t is not None}}
    result["changes"] = compare(result["before"], result["after"], seed)
    thresholds = result["after"]["thresholds"]
    in_use = thresholds["music"] if thresholds.get("music_matched") is None else thresholds["music_matched"]
    result["chosen_here"] = {
        "before": chosen_here(scores["before"], clips),
        "after": chosen_here(scores["after"], clips, result["before"]["results"]["talk"]["value"], in_use)}
    result["table"] = format_table(result["before"], result["after"], result["changes"], result["chosen_here"])

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")  # scores first, JSON last: a JSON that exists is complete
    np.savez_compressed(tmp, clips=np.array([Path(c.path).name for c in clips]),
                        labels=np.stack([c.frames for c in clips]), **{k: E.to_steps(v) for k, v in scores.items()})
    os.replace(tmp, E.scores_path(out))
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(E._json_safe(result), indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, out)
    print(result["table"])
    print(f"wrote {out} and {E.scores_path(out)}")
    return result


def main(argv: Optional[List[str]] = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True, help="made by tvlike.py, e.g. data/frozen_tv1/val")
    p.add_argument("--before", required=True, help="result of the original model, e.g. runs/baseline2.json")
    p.add_argument("--after", required=True, help="result of the fine-tuned model, made with that --baseline-json")
    p.add_argument("--out", required=True, help="result file, e.g. runs/ft2_tv1.json")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=0, help="for the intervals only")
    p.add_argument("--overwrite", action="store_true", help="replace an existing --out file")
    a = p.parse_args(argv)
    if a.batch_size < 1:
        p.error("--batch-size must be at least 1")
    return evaluate(a.set, a.before, a.after, a.out, a.batch_size, a.device, a.seed, a.overwrite)


if __name__ == "__main__":
    main()
