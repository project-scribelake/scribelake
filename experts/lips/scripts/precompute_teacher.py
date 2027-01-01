"""Prepare training data: cache clean mouth chunks, then the ORIGINAL model's outputs on them.

Run (from experts/lips):
  .venv/Scripts/python scripts/precompute_teacher.py --source data/train_manifest.jsonl [--source data/grid/s1 ...]
        [--cache-dir data/train_cache] [--chunk-seconds 4] [--stage all|cache|teacher] [--device cuda] [--topk 32]

Stage "cache" (CPU, MediaPipe; slow, run once, resumable): every clip -> 96x96 mouth
crops cut into chunks of at most --chunk-seconds; chunks with less than --min-face real
face frames are skipped. Writes <cache>/chunks/*.npz and <cache>/index.jsonl.
Default --store grey (one channel): measured on 4 GRID s2 clips, RGB took 6.8 MB for
4 x 3 s chunks (about 1.7 MB per chunk, so ~40 GB per 20 h of video); grey is ~3x smaller.

Stage "teacher" (GPU or CPU, resumable): the frozen original model reads every CLEAN
chunk; writes <cache>/teacher/<chunk>.npz with the encoder output [T,768] fp16 and the
CTC top-K log-probs ([T,K] int16 ids + fp16 values). Size per 4 s chunk (100 frames):
encoder 150 KB + top-32 CTC 12.8 KB (the full CTC distribution would be 1 MB, so we keep
only the top K; the KL loss adds one "everything else" bucket).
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

from scribelake_lips.model_ext import load_robust  # noqa: E402
from scribelake_lips.train.data import (build_cache, load_chunk, load_sources, read_index,  # noqa: E402
                                        teacher_path, teacher_targets)

WEIGHTS = LIPS / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth"


def run_teacher(cache_dir: Path, weights: Path, device: str, topk: int) -> dict:
    rows = read_index(cache_dir)
    out_dir = cache_dir / "teacher"
    out_dir.mkdir(parents=True, exist_ok=True)
    model, _ = load_robust(weights, device)            # no new layers = the original model
    model.eval()
    todo = [r for r in rows if not teacher_path(out_dir, r["chunk"]).exists()]
    print(f"teacher: {len(rows)} chunks, {len(todo)} to do, device {device}")
    t0, frames = time.perf_counter(), 0
    for k, r in enumerate(todo):
        ch = load_chunk(cache_dir, r["chunk"])
        tg = teacher_targets(model, ch["crops"], topk=topk, device=device)
        tmp = out_dir / f"{r['chunk']}.tmp.npz"
        np.savez(tmp, **tg)
        tmp.replace(teacher_path(out_dir, r["chunk"]))
        frames += ch["crops"].shape[0]
        if (k + 1) % 50 == 0 or k + 1 == len(todo):
            el = time.perf_counter() - t0
            print(f"  {k + 1}/{len(todo)}  {frames / max(el, 1e-9):.0f} frames/s")
    size = sum(p.stat().st_size for p in out_dir.glob("*.npz"))
    return {"chunks": len(rows), "teacher_mb": round(size / 2 ** 20, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", default=[], help="manifest .jsonl or GRID speaker folder (repeat)")
    ap.add_argument("--cache-dir", type=Path, default=LIPS / "data" / "train_cache")
    ap.add_argument("--chunk-seconds", type=float, default=4.0)
    ap.add_argument("--min-face", type=float, default=0.9)
    ap.add_argument("--detector", default="reference", choices=["reference", "small_faces"])
    ap.add_argument("--stage", default="all", choices=["all", "cache", "teacher"])
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--store", choices=["rgb", "grey"], default="grey",
                    help="grey = one channel, about 3x smaller cache (default); rgb = exact original crops")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (quick checks)")
    args = ap.parse_args()

    if args.stage in ("all", "cache"):
        if not args.source:
            ap.error("--source is required for the cache stage")
        clips = load_sources(args.source)
        if args.limit:
            clips = clips[: args.limit]
        print(f"cache: {len(clips)} clips -> {args.cache_dir}")
        rows = build_cache(clips, args.cache_dir, args.chunk_seconds, args.min_face, args.detector,
                           store=args.store)
        frames = sum(r["frames"] for r in rows)
        print(json.dumps({"chunks": len(rows), "hours": round(frames / 25 / 3600, 3),
                          "groups": len({r['group'] for r in rows})}))
    if args.stage in ("all", "teacher"):
        print(json.dumps(run_teacher(args.cache_dir, args.weights, args.device, args.topk)))


if __name__ == "__main__":
    main()
