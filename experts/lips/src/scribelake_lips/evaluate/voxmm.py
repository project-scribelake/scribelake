"""LRS-VoxMM: load the test set and score our lip reader on it.

LRS-VoxMM (KAIST, arXiv 2604.27866) is cut from real YouTube conversations.
See docs/LRS_VOXMM.md for what is VERIFIED about its format and what is not.

Two ways to give the data (both end up as a list of `Utterance`):

  1. An LRS-style folder (what the paper says it ships; layout read from the
     official preprocessing code, github.com/kaistmm/VoxMM, but NOT yet seen in
     the real download):
         <root>/<video name>/<segment index, 5 digits>.mp4   face-track clip, 25 fps, 224x224
         <root>/<video name>/<segment index, 5 digits>.txt   first line "Text:  WORDS IN CAPITALS"
  2. A manifest file (JSON lines), our own small interface for anything else,
     e.g. if the release turns out to be long videos + timestamps:
         {"utterance_id": "...", "video_path": "...", "transcript": "...",
          "start": 12.3, "end": 15.0, "video": "<source video, for grouping>"}
     start/end are optional (seconds); when given, the clip is cut with ffmpeg first.

    utts = load_split("path/to/test")           # folder or .jsonl
    result = evaluate(utts, decode, jsonl_path=..., limit=None)

`decode` is any function video_path -> {"hyp": text, ...}; in real runs it is
common.Decoder, in tests a fake one.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .wer import Normaliser, score_pair, summarise

# Fixed BEFORE any test result: the LRS-VoxMM references write numbers as spoken
# words ("twenty twenty six", paper Sec. 2), while Auto-AVSR sometimes writes
# digits ("82"), so the main score turns digits into words on BOTH sides.
# The digits-kept score is also saved, for transparency.
MAIN_NORMALISER = Normaliser(digits_to_words=True, keep_apostrophes=True)
ALT_NORMALISER = Normaliser(digits_to_words=False, keep_apostrophes=True)


@dataclass
class Utterance:
    """One spoken sentence to read: where the video is and what was really said."""

    utterance_id: str
    video_path: Path
    transcript: str
    start: float | None = None  # seconds into video_path; None = the whole file
    end: float | None = None
    video: str = ""  # source video name (for the grouped 95% range)


# ---------------------------------------------------------------- loading

def read_lrs_text(txt_path: Path) -> str:
    """The words from an LRS2/3-style label file: the line starting with "Text:".

    LRS3 files also hold "Conf:" and per-word timing lines; we ignore those.
    """
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Text:"):
            return line[len("Text:"):].strip()
    raise ValueError(f"no 'Text:' line in {txt_path}")


def load_lrs_folder(root: Path) -> list[Utterance]:
    """Every <video>/<segment>.mp4 that has a matching .txt, sorted by id."""
    root = Path(root)
    utts = []
    for txt in sorted(root.rglob("*.txt")):
        mp4 = txt.with_suffix(".mp4")
        if not mp4.exists():
            continue
        rel = txt.relative_to(root).with_suffix("")
        utts.append(Utterance(utterance_id=rel.as_posix(), video_path=mp4,
                              transcript=read_lrs_text(txt), video=txt.parent.name))
    return utts


def load_manifest(path: Path) -> list[Utterance]:
    """JSON-lines manifest (see module docstring). Relative video paths are read
    relative to the manifest's folder."""
    path = Path(path)
    utts = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = {"utterance_id", "video_path", "transcript"} - row.keys()
        if missing:
            raise ValueError(f"{path}:{n} is missing {sorted(missing)}")
        video_path = Path(row["video_path"])
        if not video_path.is_absolute():
            video_path = path.parent / video_path
        utts.append(Utterance(utterance_id=str(row["utterance_id"]), video_path=video_path,
                              transcript=row["transcript"], start=row.get("start"),
                              end=row.get("end"), video=str(row.get("video", video_path.stem))))
    return utts


def load_split(path: str | Path) -> list[Utterance]:
    """A folder -> LRS-style loader; a file -> manifest loader."""
    path = Path(path)
    if path.is_dir():
        utts = load_lrs_folder(path)
    elif path.is_file():
        utts = load_manifest(path)
    else:
        raise FileNotFoundError(path)
    if not utts:
        raise ValueError(f"no utterances found in {path}")
    ids = [u.utterance_id for u in utts]
    if len(set(ids)) != len(ids):
        raise ValueError("utterance ids are not unique")
    return utts


# ---------------------------------------------------------------- cutting

def cut_clip(src: Path, start: float, end: float, dst: Path) -> Path:
    """Cut [start, end] seconds out of src into dst with ffmpeg (re-encoded, so the
    cut is frame-accurate; 25 fps like LRS). Skips the work if dst already exists."""
    if end <= start:
        raise ValueError(f"end ({end}) must be after start ({start})")
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(src),
                    "-t", f"{end - start:.3f}", "-an", "-r", "25", "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", str(tmp)], check=True)
    tmp.replace(dst)  # only a finished file gets the real name (safe to resume)
    return dst


def clip_for(utt: Utterance, work_dir: Path) -> Path:
    """The video file the model should read for this utterance."""
    if utt.start is None and utt.end is None:
        return utt.video_path
    if utt.start is None or utt.end is None:
        raise ValueError(f"{utt.utterance_id}: give both start and end, or neither")
    safe = utt.utterance_id.replace("/", "__").replace("\\", "__")
    return cut_clip(utt.video_path, float(utt.start), float(utt.end), Path(work_dir) / f"{safe}.mp4")


# ---------------------------------------------------------------- evaluating

def read_done(jsonl_path: Path) -> dict[str, dict]:
    """Results already written by an earlier (maybe interrupted) run: {id: row}.
    A half-written last line (crash while writing) is ignored."""
    done = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[row["utterance_id"]] = row
    return done


def evaluate(utts: Iterable[Utterance], decode: Callable[[Path], dict], jsonl_path: Path,
             work_dir: Path | None = None, limit: int | None = None, method: str = "",
             log: Callable[[str], None] = print) -> dict:
    """Read every utterance (skipping ones already in jsonl_path), score, summarise.

    Each finished utterance is appended to jsonl_path at once, so stopping the
    run loses at most the clip in progress. `limit` = only the first N
    utterances (in sorted id order) count, done or not.
    Returns the summary (corpus WER, 95% ranges, sub/del/ins, timings).
    """
    utts = list(utts)[:limit] if limit else list(utts)
    jsonl_path = Path(jsonl_path)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(work_dir) if work_dir else jsonl_path.parent / "voxmm_clips"
    done = read_done(jsonl_path)
    wrong = [i for i, r in done.items() if method and r.get("method") not in (None, method)]
    if wrong:
        raise ValueError(f"{jsonl_path} holds results made with another method; use another file")

    todo = [u for u in utts if u.utterance_id not in done]
    log(f"{len(utts)} utterances: {len(utts) - len(todo)} already done, {len(todo)} to do")
    t_run = time.perf_counter()
    with jsonl_path.open("a", encoding="utf-8") as out:
        for k, u in enumerate(todo, 1):
            t = time.perf_counter()
            res = decode(clip_for(u, work_dir))
            main = score_pair(u.transcript, res["hyp"], MAIN_NORMALISER)
            alt = score_pair(u.transcript, res["hyp"], ALT_NORMALISER)
            row = {"utterance_id": u.utterance_id, "video": u.video, "method": method,
                   "ref": u.transcript, "hyp": res["hyp"], **main,
                   "digits_kept": {k2: alt[k2] for k2 in ("hyp_norm", "ref_norm", "errors", "sub", "del", "ins")},
                   "no_face": res.get("no_face", False), "n_frames": res.get("n_frames"),
                   "cpu_s": res.get("timings_s", {}), "wall_s": time.perf_counter() - t}
            out.write(json.dumps(row) + "\n")
            out.flush()
            done[u.utterance_id] = row
            log(f"[{k}/{len(todo)}] {u.utterance_id}: {main['errors']}/{main['ref_words']} errors, "
                f"{row['wall_s']:.1f} s  | {res['hyp']!r}")
    run_s = time.perf_counter() - t_run

    rows = [done[u.utterance_id] for u in utts]
    alt_rows = [{**r, **r["digits_kept"]} for r in rows]
    alt_sum = summarise(alt_rows, group_key="video")
    walls = [r["wall_s"] for r in rows]
    return {
        **summarise(rows, group_key="video"),
        "normaliser": MAIN_NORMALISER.describe(),
        "with_digits_kept": {**{k: alt_sum[k] for k in ("errors", "sub", "del", "ins", "wer",
                                                         "wer_95", "wer_95_by_group")},
                             "normaliser": ALT_NORMALISER.describe()},
        "no_face_utterances": sum(bool(r["no_face"]) for r in rows),
        "time_s": {"this_run": run_s, "per_utterance_mean": sum(walls) / len(walls) if walls else None,
                   "all_utterances_sum": sum(walls)},
        "limit": limit,
        "per_utterance_file": str(jsonl_path),
    }
