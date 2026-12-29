"""Score our lip reader on the LRS-VoxMM test set (real YouTube conversations).

Run:  .venv/Scripts/python scripts/eval_voxmm.py --data PATH [--limit N] [--method beam|greedy]
  PATH  the LRS-style test folder (<video>/<segment>.mp4 + .txt) or a .jsonl
        manifest (see src/scribelake_lips/evaluate/voxmm.py). The data is NOT
        here yet: access must be requested from KAIST (see docs/LRS_VOXMM.md).
Writes (git-ignored, data/results/):
  voxmm_test[_greedy].jsonl  one line per utterance, appended as it goes;
                             run again with the same command to resume
  voxmm_test[_greedy].json   corpus WER, 95% ranges, settings, versions, time
"""

import argparse
import json
import sys
from pathlib import Path

import torch

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.evaluate.common import RESULTS, Decoder, provenance  # noqa: E402
from scribelake_lips.evaluate.voxmm import evaluate, load_split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="test folder or .jsonl manifest")
    parser.add_argument("--method", choices=["beam", "greedy"], default="beam")
    parser.add_argument("--limit", type=int, default=None, help="only the first N utterances")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for torch")
    parser.add_argument("--name", default=None, help="results file name (default voxmm_test[_greedy])")
    parser.add_argument("--work-dir", type=Path, default=None, help="where cut clips go (if start/end given)")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    name = args.name or ("voxmm_test" if args.method == "beam" else f"voxmm_test_{args.method}")
    utts = load_split(args.data)
    decoder = Decoder(method=args.method)
    result = evaluate(utts, decoder, jsonl_path=RESULTS / f"{name}.jsonl", work_dir=args.work_dir,
                      limit=args.limit, method=args.method)
    result = {"dataset": f"LRS-VoxMM test ({args.data})", "utterances_in_split": len(utts),
              **result, "decoding": decoder.settings(), "model_load_s": decoder.load_s,
              "provenance": provenance()}
    out = RESULTS / f"{name}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    lo, hi = result["wer_95"]
    glo, ghi = result["wer_95_by_group"]
    print(f"\nWER {result['wer']:.3f} on {result['utterances']} utterances "
          f"(95% range {lo:.3f}-{hi:.3f}; by video {glo:.3f}-{ghi:.3f})")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
