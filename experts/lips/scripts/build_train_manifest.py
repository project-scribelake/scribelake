"""Build the lips TRAINING manifest (jsonl) from downloaded sources.

One line per utterance:
  {"utterance_id", "video_path", "start", "end", "transcript", "source", "speaker",
   "split", "eye_px"?, "faces"?}
start/end are seconds inside video_path (GRID: whole clip, start 0, end None).
split: "train" or "heldout" (never train on heldout).

Sources (any subset):
  --ami-root data/ami         (scripts/download_ami.py: annotations/ + amicorpus/<m>/video/)
  --seamless-root data/seamless/<label>/<split>   (scripts/download_seamless.py --extract)
  --grid-root data/grid_train (scripts/download_grid_full.py)

Utterance rule (written before any training): words of ONE speaker joined while the gap
between words is <= 0.5 s; pieces longer than 6 s are cut at the biggest pause; pieces
shorter than 1 s are dropped.  AMI uses the speaker's own close-up camera (agent -> camera
from meetings.xml).  Seamless files are one participant each (their own transcript).

Held-out rules (no overlap with any test set):
  - AMI: official scenario-only partition: SA -> train, dev (SB) + test (SC) -> heldout;
          non-scenario meetings (EN/IB/IN) are left out (they share people with SB/SC).
  - Seamless: only split=train folders are train; dev/test folders -> heldout.
  - GRID: our stress-test talkers (s1 s2 s3 s4 s5 s14 s20 s22 s23) are refused;
          talkers s32 s33 -> heldout (validation), chosen before any training.
  - Never use data/grid/ (test), data/real/, data/real2/ (NASA test), LRS-VoxMM.

--probe-faces K: open K frames per utterance and record median eye distance in px
("eye_px": distance signal; near vs far) and median number of faces; with
--single-face, utterances whose camera shows no face or several faces are dropped.

Run:
  .venv/Scripts/python scripts/build_train_manifest.py --ami-root data/ami \
      --seamless-root data/seamless/naturalistic/train --grid-root data/grid_train \
      --probe-faces 3 --single-face --out data/train_manifest.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

GAP, MIN_S, MAX_S = 0.5, 1.0, 6.0
GRID_TEST = {"s1", "s2", "s3", "s4", "s5", "s14", "s20", "s22", "s23"}
GRID_HELDOUT = {"s32", "s33"}
FORBIDDEN = ("data/grid/", "data/real/", "data/real2/", "voxmm")


# ---------------------------------------------------------------- utterance cutting
def cut(words: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """words (start, end, text) of one speaker, time-sorted -> utterances (start, end, text)."""
    groups, cur = [], []
    for w in words:
        if cur and w[0] - cur[-1][1] > GAP:
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    out = []
    while groups:
        g = groups.pop(0)
        if g[-1][1] - g[0][0] > MAX_S and len(g) > 1:
            gaps = [g[i + 1][0] - g[i][1] for i in range(len(g) - 1)]
            # biggest pause, but each side must keep >= 1 word; fall back to the middle
            i = max(range(len(gaps)), key=lambda k: gaps[k]) if max(gaps) > 0 else len(g) // 2 - 1
            groups[:0] = [g[: i + 1], g[i + 1:]]
            continue
        dur = g[-1][1] - g[0][0]
        if MIN_S <= dur <= MAX_S:
            out.append((round(g[0][0], 3), round(g[-1][1], 3), " ".join(x[2] for x in g)))
    return out


def clean_word(t: str) -> str:
    return re.sub(r"[^\w' -]", "", t).strip()


# ---------------------------------------------------------------- AMI
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def ami_cameras(meetings_xml: Path) -> dict[str, dict[str, str]]:
    """meeting -> {agent letter: (camera name, participant id)} from meetings.xml."""
    out = {}
    for meet in ET.parse(meetings_xml).getroot().iter():
        if _local(meet.tag) != "meeting":
            continue
        mid = meet.get("observation") or meet.get("name")
        cams = {}
        for sp in meet:
            attrs = {_local(k): v for k, v in sp.attrib.items()}
            agent, cam = attrs.get("nxt_agent"), attrs.get("camera")
            if agent and cam:
                cams[agent] = (cam, attrs.get("global_name") or agent)
        if mid and cams:
            out[mid] = cams
    return out


def ami_words(words_xml: Path) -> list[tuple[float, float, str]]:
    out = []
    for el in ET.parse(words_xml).getroot().iter():
        if _local(el.tag) != "w" or el.get("punc") == "true":
            continue
        s, e, t = el.get("starttime"), el.get("endtime"), clean_word(el.text or "")
        if s and e and t:
            out.append((float(s), float(e), t))
    return sorted(out)


def ami(root: Path, plan: bool = False):
    from download_ami import split_of   # same partition table
    ann = root / "annotations"
    meetings_xml = next(ann.rglob("meetings.xml"))
    cams = ami_cameras(meetings_xml)
    for wx in sorted(ann.rglob("*.words.xml")):
        m, agent = wx.name.split(".")[:2]
        if agent not in cams.get(m, {}):
            continue
        cam, person = cams[m][agent]
        video = None
        for cand in (f"{m}.{cam}.avi", f"{m}.{cam}_orig.avi"):
            p = root / "amicorpus" / m / "video" / cand
            if p.exists():
                video = p
        if video is None and plan:   # planning stats: count utterances without the video
            video = root / "amicorpus" / m / "video" / f"{m}.{cam}.avi"
        if video is None:
            continue
        part = split_of(m)
        if part == "other":   # non-scenario meetings (EN/IB/IN) share people with the
            continue          # held-out scenario meetings, so they are left out
        split = "train" if part == "train" else "heldout"
        for k, (s, e, t) in enumerate(cut(ami_words(wx))):
            yield {"utterance_id": f"ami/{m}/{agent}/{k:05d}", "video_path": str(video),
                   "start": s, "end": e, "transcript": t, "source": "ami",
                   "speaker": person, "split": split}


# ---------------------------------------------------------------- Seamless
def seamless(root: Path):
    split = "train" if "train" in root.parts else "heldout"   # exact folder name
    for js in sorted(root.rglob("*.json")):
        video = js.with_suffix(".mp4")
        if not video.exists():
            continue
        utts = json.loads(js.read_text(encoding="utf-8")).get("metadata:transcript") or []
        words = sorted((float(w["start"]), float(w["end"]), clean_word(w["word"]))
                       for u in utts for w in u.get("words", [])
                       if w.get("start") is not None and clean_word(w.get("word", "")))
        speaker = js.stem.rsplit("_", 1)[-1]   # P<participant>
        for k, (s, e, t) in enumerate(cut(words)):
            yield {"utterance_id": f"seamless/{js.stem}/{k:05d}", "video_path": str(video),
                   "start": s, "end": e, "transcript": t, "source": "seamless",
                   "speaker": speaker, "split": split}


# ---------------------------------------------------------------- GRID
def grid(root: Path):
    for d in sorted(p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"s\d+", p.name)):
        if d.name in GRID_TEST:
            raise SystemExit(f"{d} is a stress-TEST talker; never train on it")
        split = "heldout" if d.name in GRID_HELDOUT else "train"
        for mpg in sorted(d.glob("*.mpg")):
            al = mpg.with_suffix(".align")
            if not al.exists():
                continue
            words = [ln.split()[2] for ln in al.read_text().splitlines()
                     if len(ln.split()) == 3 and ln.split()[2] not in ("sil", "sp")]
            yield {"utterance_id": f"grid/{d.name}/{mpg.stem}", "video_path": str(mpg),
                   "start": 0.0, "end": None, "transcript": " ".join(words),
                   "source": "grid", "speaker": d.name, "split": split}


# ---------------------------------------------------------------- face probe
def probe_faces(rows: list[dict], k: int, single: bool) -> list[dict]:
    import cv2
    import numpy as np
    from scribelake_lips.preprocess.face import FaceDetector

    # Only ONE video open at a time (rows from the same video are consecutive). Keeping every
    # capture open exhausts file handles / decoder memory on thousands of files and made later
    # reads fail silently. Unreadable videos are counted and reported, not dropped quietly.
    kept, cap, cur, unreadable = [], None, None, 0
    with FaceDetector() as det:
        for r in rows:
            if r["video_path"] != cur:
                if cap is not None:
                    cap.release()
                cur, cap = r["video_path"], cv2.VideoCapture(r["video_path"])
                if not cap.isOpened():
                    print(f"WARNING: cannot open {cur}")
            if not cap.isOpened():
                unreadable += 1
                if not single:
                    r["eye_px"], r["faces"] = None, 0.0
                    kept.append(r)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            end = r["end"] if r["end"] is not None else cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
            eyes, faces = [], []
            for t in np.linspace(r["start"], end, k + 2)[1:-1]:
                cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
                ok, bgr = cap.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                faces.append(len(det.detect_all(rgb)))
                pts = det(rgb)
                if pts is not None:
                    eyes.append(float(np.hypot(*(pts[0] - pts[1]))))
            r["eye_px"] = round(float(np.median(eyes)), 1) if eyes else None
            r["faces"] = float(np.median(faces)) if faces else 0.0
            if single and (r["eye_px"] is None or r["faces"] != 1.0):
                continue
            kept.append(r)
    if cap is not None:
        cap.release()
    if unreadable:
        print(f"WARNING: {unreadable} utterances are in videos that could not be opened")
    return kept


def manifest_row(r: dict, out: Path) -> dict:
    """Store video_path relative to the manifest's own folder.

    The loader (evaluate.voxmm.load_manifest) joins a relative video_path onto the manifest's
    folder. Writing the path as given (e.g. data/ami/...) next to data/train_manifest.jsonl
    made it resolve to data/data/ami/... and every clip failed.
    """
    import os
    video = Path(r["video_path"]).resolve()
    base = Path(out).resolve().parent
    try:
        rel = os.path.relpath(video, base)
    except ValueError:                      # different Windows drive: keep it absolute
        rel = str(video)
    return {**r, "video_path": Path(rel).as_posix()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ami-root", type=Path)
    ap.add_argument("--seamless-root", type=Path, action="append", default=[])
    ap.add_argument("--grid-root", type=Path)
    ap.add_argument("--plan", action="store_true",
                    help="AMI: count utterances from the annotations even if videos are missing")
    ap.add_argument("--probe-faces", type=int, default=0)
    ap.add_argument("--single-face", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("data/train_manifest.jsonl"))
    a = ap.parse_args()
    rows = []
    if a.ami_root:
        rows += list(ami(a.ami_root, a.plan))
    for r in a.seamless_root:
        rows += list(seamless(r))
    if a.grid_root:
        rows += list(grid(a.grid_root))
    for r in rows:
        if any(f in r["video_path"].replace("\\", "/") for f in FORBIDDEN):
            raise SystemExit(f"test data in training manifest: {r['video_path']}")
    if a.probe_faces:
        rows = probe_faces(rows, a.probe_faces, a.single_face)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(manifest_row(r, a.out)) + "\n")
    by = {}
    for r in rows:
        key = (r["source"], r["split"])
        n, secs = by.get(key, (0, 0.0))
        dur = (r["end"] - r["start"]) if r["end"] is not None else 3.0
        by[key] = (n + 1, secs + dur)
    for (src, sp), (n, secs) in sorted(by.items()):
        print(f"{src:9s} {sp:8s} {n:7d} utterances {secs / 3600:7.2f} h")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
