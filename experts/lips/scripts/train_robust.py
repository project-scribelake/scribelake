"""Train the lips student (self-distillation with synthetic damage).

Run (from experts/lips), the two runs of the ablation with the SAME seed:
  .venv/Scripts/python scripts/train_robust.py --config configs/train_4gb.json --mode robust --out runs/robust_s0
  .venv/Scripts/python scripts/train_robust.py --config configs/train_4gb.json --mode plain  --out runs/plain_s0

A stopped run resumes from <out>/last.pt when started again with the same command
(use --fresh to start over). Outputs in <out>: config.json, log.jsonl (one JSON line per
log step: loss parts, lr, seconds/step, peak GPU memory), last.pt, step_XXXXXX.pt.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.train.loop import MODES, load_config, train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=LIPS / "configs" / "train_4gb.json")
    ap.add_argument("--mode", choices=MODES, default=None)
    ap.add_argument("--out", dest="out_dir", default=None)
    ap.add_argument("--cache-dir", default=None, help="default: config cache_dir")
    ap.add_argument("--teacher-dir", default=None, help="default: <cache-dir>/teacher")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--max-chunk-frames", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing last.pt")
    a = ap.parse_args()
    over = {"mode": a.mode, "out_dir": a.out_dir, "seed": a.seed, "device": a.device, "max_steps": a.max_steps,
            "batch_size": a.batch_size, "grad_accum": a.grad_accum, "max_chunk_frames": a.max_chunk_frames,
            "num_workers": a.num_workers, "cache_dir": a.cache_dir,
            "teacher_dir": a.teacher_dir or (str(Path(a.cache_dir) / "teacher") if a.cache_dir else None)}
    if a.no_fp16:
        over["fp16"] = False
    if a.no_checkpointing:
        over["checkpointing"] = False
    cfg = load_config(a.config, over)
    for k in ("weights", "cache_dir", "teacher_dir", "out_dir"):      # paths relative to experts/lips
        if cfg.get(k) and not Path(cfg[k]).is_absolute():
            cfg[k] = str(LIPS / cfg[k])
    print(json.dumps(train(cfg, resume=not a.fresh)))


if __name__ == "__main__":
    main()
