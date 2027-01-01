"""Test a trained student against the original on the RAW-FRAME stress test damage.

Run (from experts/lips):
  .venv/Scripts/python scripts/eval_student.py --checkpoint runs/robust_s0/last.pt
        [--source data/grid/s1 --source data/real2/manifest.jsonl ...] [--conditions clean,distance_15px,...]
        [--method greedy|beam] [--out data/results/student_robust_s0.jsonl]

Training damages cached crops (fast, train/damage_online.py); this test damages the raw
video frames and runs the face detector again (stress/damage.py, the same conditions as
scripts/stress_test.py), so train and test damage are different on purpose.
For every clip x condition it reads the clip with the ORIGINAL model and with the
STUDENT (same detector output, same frames) and writes one JSON line with both texts,
WER against the true text (when there is one) and agreement with the original's clean
reading. A stopped run resumes. Use clips the student was NOT trained on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.evaluate.wer import Normaliser, score_pair, summarise  # noqa: E402
from scribelake_lips.model import greedy_attention, beam_search  # noqa: E402
from scribelake_lips.model.tokenizer import default_tokenizer  # noqa: E402
from scribelake_lips.model_ext import load_robust  # noqa: E402
from scribelake_lips.preprocess.mouth import interpolate_landmarks  # noqa: E402
from scribelake_lips.preprocess.video import read_video  # noqa: E402
from scribelake_lips.stress.damage import BY_NAME, apply_condition, clean_geometry  # noqa: E402
from scribelake_lips.stress.metrics import frames_to_track, grid_clips, manifest_clips  # noqa: E402
from scribelake_lips.train.loop import load_student_for_eval  # noqa: E402

WEIGHTS = LIPS / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth"
DEFAULT_CONDITIONS = ("clean,distance_25px,distance_15px,distance_10px,block_left_50,block_left_75,blob_50,"
                      "blob_75,window1s_100,blur_0.1,burst_30,gap1s,combo_15px_block50")
NORM = Normaliser(digits_to_words=True)


def eye_px(track) -> np.ndarray:
    filled = interpolate_landmarks(track.raw_landmarks)
    if filled is None:
        return np.zeros(track.n_frames, np.float32)
    pts = np.stack([np.asarray(p, dtype=np.float64) for p in filled])
    return np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1).astype(np.float32)


@torch.no_grad()
def read(model, track, method: str, student: bool) -> str:
    if track.mouths.shape[0] == 0:
        return ""
    video = track.mouths.unsqueeze(0)
    if student:
        face = torch.from_numpy(eye_px(track)).unsqueeze(0)
        missing = torch.from_numpy(~track.face_present).unsqueeze(0)
        enc = model.encode_robust(video, None, face, None, missing if model.use_visibility else None)[0][0]
    else:
        enc = model.encode(video)[0]
    if method == "beam":
        hyps = beam_search(model, enc, beam_size=40, ctc_weight=0.1, penalty=0.0)
        ids = list(hyps[0].yseq[1:]) if hyps else []
    else:
        ids = list(greedy_attention(model, enc))
    return default_tokenizer().decode([int(i) for i in ids if int(i) != model.eos])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--source", action="append", default=[])
    ap.add_argument("--conditions", default=DEFAULT_CONDITIONS)
    ap.add_argument("--method", choices=["greedy", "beam"], default="greedy")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    original, _ = load_robust(a.weights, "cpu")
    student, ck = load_student_for_eval(a.weights, a.checkpoint, "cpu")
    work = LIPS / "data" / "stress" / "_clips"
    work.mkdir(parents=True, exist_ok=True)
    clips = []
    for s in a.source or [str(LIPS / "data" / "real2" / "manifest.jsonl")]:
        p = Path(s)
        clips += grid_clips(p) if p.is_dir() else manifest_clips(p, work)
    if a.limit:
        clips = clips[: a.limit]
    conds = [BY_NAME[c] for c in a.conditions.split(",") if c]
    out = a.out or LIPS / "data" / "results" / f"student_{a.checkpoint.parent.name}_{a.method}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["clip"], r["condition"]))
    print(f"{len(clips)} clips x {len(conds)} conditions; student mode {ck['mode']} step {ck['step']}; "
          f"resume {len(done)} rows -> {out}")
    with open(out, "a", encoding="utf-8") as f:
        for clip in clips:
            if all((clip.clip_id, c.name) in done for c in conds):
                continue
            frames = list(read_video(clip.path).frames)
            geom = clean_geometry(frames)
            clean_track = frames_to_track(frames)
            clean_orig = read(original, clean_track, a.method, False)
            for c in conds:
                if (clip.clip_id, c.name) in done:
                    continue
                got = apply_condition(frames, geom, c, clip.clip_id)
                if got is None:
                    f.write(json.dumps({"clip": clip.clip_id, "condition": c.name, "skipped": True}) + "\n")
                    continue
                track = frames_to_track(got[0])
                row = {"clip": clip.clip_id, "dataset": clip.dataset, "group": clip.group, "condition": c.name,
                       "truth": clip.transcript, "clean_original": clean_orig,
                       "face_found": float(track.face_present.mean()) if track.face_present.size else 0.0,
                       "original": read(original, track, a.method, False),
                       "student": read(student, track, a.method, True), "mode": ck["mode"], "step": ck["step"]}
                for who in ("original", "student"):
                    if clip.transcript:
                        row[f"{who}_wer"] = score_pair(clip.transcript, row[who], NORM)
                    row[f"{who}_self"] = score_pair(clean_orig, row[who], NORM) if clean_orig else None
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(clip.clip_id, c.name, "| orig:", row["original"][:50], "| student:", row["student"][:50])
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    summary = {}
    for c in conds:
        rs = [r for r in rows if r["condition"] == c.name and not r.get("skipped")]
        e = {}
        for who in ("original", "student"):
            w = [r[f"{who}_wer"] for r in rs if r.get(f"{who}_wer")]
            if w:
                e[f"{who}_wer"] = summarise(w)
        summary[c.name] = e
    (out.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary)[:2000])


if __name__ == "__main__":
    main()
