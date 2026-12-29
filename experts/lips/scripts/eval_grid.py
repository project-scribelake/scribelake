"""Score our lip reader on the 10 local GRID clips (speaker s14).

Run:  .venv/Scripts/python scripts/eval_grid.py [--method beam|greedy] [--threads 4]
Needs: data/weights (scripts/download_weights.py) and data/grid (scripts/download_grid.py).
Writes: data/results/grid_s14.json (git-ignored): per-clip ref/hyp/errors,
        corpus WER + 95% range, settings, versions, CPU time, code commit,
        checkpoint MD5, and whether our text equals the original code's text.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.evaluate.common import RESULTS, Decoder  # noqa: E402
from scribelake_lips.evaluate.grid import evaluate_grid  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=["beam", "greedy"], default="beam")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for torch")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    out = args.out or RESULTS / ("grid_s14.json" if args.method == "beam" else f"grid_s14_{args.method}.json")
    result = evaluate_grid(Decoder(method=args.method))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    lo, hi = result["wer_95"]
    rc = result["reference_check"]
    print(f"\nWER {result['wer']:.3f}  (95% range {lo:.3f}-{hi:.3f}; {result['errors']}/{result['ref_words']} words)")
    print(f"same text as original code: {rc['clips_matching']}/{rc['clips_checked']} clips")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
