"""Distance x visibility stress test of the UNCHANGED lip model (baseline, no training).

Run:  .venv/Scripts/python scripts/stress_test.py [--method greedy|beam] [--conditions a,b,...]
          [--grid-dir data/grid/s14 ...] [--manifest x.jsonl ...] [--no-oracle] [--tag NAME]
Default clips: every data/grid/s*/ speaker, the NASA segments (data/real), and
data/real2/manifest.jsonl if it exists. Default conditions: all (stress/damage.py).

For every clip: decode at 25 fps, find the true mouth on the CLEAN frames, read the
clean clip, then for every condition damage the RAW frames and read them twice:
  route "detector": the normal pipeline (the face detector runs on the damaged frames)
  route "oracle":   the clean clip's face points, moved with the damage (no detector)
The gap between the two routes = what the face detector loses.

Writes (git-ignored):
  data/results/stress_<tag>.jsonl  one line per (clip, condition, route); a stopped run resumes
  data/results/stress_<tag>.json   per condition and route: WER vs truth (digits kept and
                                   digits->words), self-agreement with the clean text, face
                                   found, CTC confidence, feature cosine, 95% ranges, times
  data/stress/labels/<clip>/<condition>.json   per-frame true mouth width / visible share
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.evaluate.common import RESULTS, provenance  # noqa: E402
from scribelake_lips.evaluate.wer import Normaliser, score_pair, summarise  # noqa: E402
from scribelake_lips.model import default_tokenizer, load_vsr  # noqa: E402
from scribelake_lips.preprocess.video import read_video  # noqa: E402
from scribelake_lips.stress.damage import BY_NAME, CONDITIONS, apply_condition, clean_geometry  # noqa: E402
from scribelake_lips.stress.metrics import (default_clips, feature_cosine, frames_to_track,  # noqa: E402
                                            grid_clips, manifest_clips, oracle_track, run_model)

MAIN = Normaliser(digits_to_words=False)   # digits kept (GRID truths are words already)
ALT = Normaliser(digits_to_words=True)     # digits -> words ("82" -> "eighty two")
LABELS = LIPS / "data" / "stress" / "labels"
WORK = LIPS / "data" / "stress" / "work"
BEAM_SUBSET = ["clean", "distance_25px", "distance_15px", "block_left_50", "block_left_75"]


def label_summary(labels: dict) -> dict:
    face = np.array(labels["clean_face_present"], bool)
    w = np.array([np.nan if x is None else x for x in labels["mouth_width_px"]], float)
    eye = np.array([np.nan if x is None else x for x in labels.get("eye_distance_px", [None] * len(face))], float)
    v = np.array([np.nan if x is None else x for x in labels["visible_fraction"]], float)
    return {"mouth_px_median": float(np.nanmedian(w[face])) if face.any() else None,
            "eye_px_median": float(np.nanmedian(eye[face])) if face.any() and np.isfinite(eye[face]).any() else None,
            "visible_mean": float(np.nanmean(v[face])) if face.any() else None,
            "frozen_share": float(np.mean(labels["frozen"]))}


def scored(row: dict, truth: str, clean_hyp: str | None) -> dict:
    if truth:
        m, a = score_pair(truth, row["hyp"], MAIN), score_pair(truth, row["hyp"], ALT)
        row.update(wer=m["wer"], errors=m["errors"], sub=m["sub"], ins=m["ins"], ref_words=m["ref_words"],
                   **{"del": m["del"]}, wer_alt=a["wer"], errors_alt=a["errors"], ref_words_alt=a["ref_words"])
    if clean_hyp is not None:
        s = score_pair(clean_hyp, row["hyp"], ALT)
        row.update(self_errors=s["errors"], self_ref_words=s["ref_words"], self_wer=s["wer"])
    return row


def read_done(path: Path) -> dict:
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["clip"], r["condition"], r["route"])] = r
    return done


def summarise_rows(rows: list[dict]) -> dict:
    """Corpus numbers per (condition, route), for all clips and per dataset."""
    out = {}
    keys = sorted({(r["condition"], r["route"]) for r in rows}, key=lambda k: (
        [c.name for c in CONDITIONS].index(k[0]) if k[0] in BY_NAME else 99, k[1]))
    for cond, route in keys:
        sel = [r for r in rows if r["condition"] == cond and r["route"] == route]
        entry = {}
        for ds in ["all"] + sorted({r["dataset"] for r in sel}):
            rs = [r for r in sel if ds == "all" or r["dataset"] == ds]
            ran = [r for r in rs if not r.get("skipped")]
            e = {"clips": len(rs), "clips_run": len(ran), "clips_skipped": len(rs) - len(ran)}
            if not ran:
                entry[ds] = e
                continue
            truth = [r for r in ran if r.get("ref_words")]
            if truth:
                s = summarise(truth, group_key="group")
                e.update(wer=s["wer"], wer_95=s["wer_95"], wer_95_by_group=s.get("wer_95_by_group"),
                         errors=s["errors"], ref_words=s["ref_words"], clips_with_truth=len(truth))
                alt = summarise([{"errors": r["errors_alt"], "ref_words": r["ref_words_alt"], "sub": 0,
                                  "del": 0, "ins": 0} for r in truth])
                e.update(wer_digits_to_words=alt["wer"], wer_digits_to_words_95=alt["wer_95"])
            selfs = [r for r in ran if r.get("self_ref_words")]
            if selfs:
                s = summarise([{"errors": r["self_errors"], "ref_words": r["self_ref_words"], "sub": 0, "del": 0,
                                "ins": 0, "group": r["group"]} for r in selfs])
                e.update(self_disagreement=s["wer"], self_disagreement_95=s["wer_95"],
                         self_ref_words=s["ref_words"])
            e["face_found"] = float(np.mean([r["face_found"] for r in ran]))
            conf = [r["confidence"] for r in ran if r.get("confidence") is not None]
            e["confidence"] = float(np.mean(conf)) if conf else None
            cos = [r["cosine"] for r in ran if r.get("cosine") is not None]
            e["cosine"] = float(np.mean(cos)) if cos else None
            e["cosine_clips"] = len(cos)
            px = [r["label"]["mouth_px_median"] for r in ran if r["label"].get("mouth_px_median") is not None]
            e["mouth_px_median"] = float(np.median(px)) if px else None
            eyes = [r["label"]["eye_px_median"] for r in ran if r["label"].get("eye_px_median") is not None]
            e["eye_px_median"] = float(np.median(eyes)) if eyes else None
            vis = [r["label"]["visible_mean"] for r in ran if r["label"].get("visible_mean") is not None]
            e["visible_mean"] = float(np.mean(vis)) if vis else None
            e["seconds_mean"] = float(np.mean([r["seconds"] for r in ran]))
            entry[ds] = e
        out[f"{cond}|{route}"] = {"condition": cond, "route": route, **entry}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", choices=["greedy", "beam"], default="greedy")
    ap.add_argument("--conditions", default="", help="comma list (default: all; 'beam-subset' = "
                    + ",".join(BEAM_SUBSET) + ")")
    ap.add_argument("--grid-dir", type=Path, action="append", default=[])
    ap.add_argument("--manifest", type=Path, action="append", default=[])
    ap.add_argument("--datasets", default="", help="keep only these datasets (comma list, e.g. grid,nasa)")
    ap.add_argument("--clip-regex", default="", help="keep only clip ids matching this regex")
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--oracle-for", default="clean,distance,block_left,block_bottom,blob,window,combo",
                    help="condition families that also get the oracle route (others: detector only)")
    ap.add_argument("--per-speaker", type=int, default=0,
                    help="GRID: keep only the first N clips of each speaker (0 = all)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    if args.conditions == "beam-subset":
        conds = [BY_NAME[n] for n in BEAM_SUBSET]
    elif args.conditions:
        conds = [BY_NAME[n] for n in args.conditions.split(",")]
    else:
        conds = list(CONDITIONS)
    if args.grid_dir or args.manifest:
        clips = [c for d in args.grid_dir for c in grid_clips(d)]
        clips += [c for m in args.manifest for c in manifest_clips(m, WORK)]
    else:
        clips = default_clips(WORK)
    if args.per_speaker:
        kept, count = [], {}
        for c in clips:
            if c.dataset == "grid":
                count[c.group] = count.get(c.group, 0) + 1
                if count[c.group] > args.per_speaker and c.group != "s14":
                    continue
            kept.append(c)
        clips = kept
    if args.datasets:
        keep = set(args.datasets.split(","))
        clips = [c for c in clips if c.dataset in keep]
    if args.clip_regex:
        import re
        clips = [c for c in clips if re.search(args.clip_regex, c.clip_id)]
    tag = args.tag or args.method
    jsonl = RESULTS / f"stress_{tag}.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(jsonl)
    routes = ["detector"] if args.no_oracle else ["detector", "oracle"]
    print(f"{len(clips)} clips x {len(conds)} conditions x {routes}; method {args.method}; resume {len(done)} rows")

    model = load_vsr(LIPS / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth").eval()
    tok = default_tokenizer()
    t_all = time.perf_counter()
    with jsonl.open("a", encoding="utf-8") as fout:
        for ci, clip in enumerate(clips):
            oracle_fams = set(args.oracle_for.split(","))
            routes_for = {c.name: [r for r in routes if r == "detector" or c.family in oracle_fams] for c in conds}
            todo = [(c, r) for c in conds for r in routes_for[c.name] if (clip.clip_id, c.name, r) not in done]
            if not todo:
                continue
            frames = list(read_video(clip.path).frames)
            geom = clean_geometry(frames)
            clean = run_model(model, tok, frames_to_track(frames), args.method)
            clean_hyp = clean["hyp"] if clean["hyp"] else None
            for cond in conds:
                if all((clip.clip_id, cond.name, r) in done for r in routes_for[cond.name]):
                    continue
                t0 = time.perf_counter()
                got = apply_condition(frames, geom, cond, clip.clip_id)
                t_damage = time.perf_counter() - t0
                base = {"clip": clip.clip_id, "dataset": clip.dataset, "group": clip.group,
                        "condition": cond.name, "method": args.method, "truth": clip.transcript,
                        "clean_hyp": clean["hyp"]}
                if got is None:
                    for r in routes_for[cond.name]:
                        row = {**base, "route": r, "skipped": "clean mouth already at or below target size",
                               "clean_mouth_px": geom.median_width, "label": {}}
                        fout.write(json.dumps(row) + "\n")
                    fout.flush()
                    continue
                dframes, dgeom, labels = got
                lab_path = LABELS / clip.clip_id / f"{cond.name}.json"
                lab_path.parent.mkdir(parents=True, exist_ok=True)
                lab_path.write_text(json.dumps(labels), encoding="utf-8")
                for r in routes_for[cond.name]:
                    t1 = time.perf_counter()
                    if cond.name == "clean" and r == "detector":
                        res = clean
                    else:
                        track = frames_to_track(dframes) if r == "detector" else oracle_track(dframes, dgeom.raw)
                        res = run_model(model, tok, track, args.method)
                    row = {**base, "route": r, "hyp": res["hyp"], "face_found": res["face_found"],
                           "confidence": res["confidence"], "cosine": feature_cosine(res["enc"], clean["enc"]),
                           "n_frames": res["n_frames"], "label": label_summary(labels),
                           "seconds": time.perf_counter() - t1 + t_damage}
                    fout.write(json.dumps(scored(row, clip.transcript, clean_hyp)) + "\n")
                    fout.flush()
                    print(f"[{ci + 1}/{len(clips)}] {clip.clip_id} {cond.name} {r}: "
                          f"face {res['face_found']:.2f} self {row.get('self_wer')} wer {row.get('wer')} "
                          f"| {res['hyp'][:60]}", flush=True)

    rows = list(read_done(jsonl).values())
    rows = [r for r in rows if r["clip"] in {c.clip_id for c in clips} and r["condition"] in {c.name for c in conds}]
    summary = {"what": "lips stress test, unchanged model (baseline)", "method": args.method,
               "conditions": [c.params() | {"name": c.name} for c in conds], "routes": routes,
               "clips": [c.clip_id for c in clips], "normalisers": {"main": MAIN.describe(), "alt": ALT.describe(),
                                                                    "self_agreement": ALT.describe()},
               "results": summarise_rows(rows), "run_seconds_this_call": time.perf_counter() - t_all,
               "provenance": provenance()}
    out = RESULTS / f"stress_{tag}.json"
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
