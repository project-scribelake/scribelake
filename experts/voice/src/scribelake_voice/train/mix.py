"""Average a trained model with OpenAI's model it started from.

    python -m scribelake_voice.train.mix --checkpoint runs/G/model.pt --share 25 --out runs/G25

Fine-tuning on one kind of speech (here old audiobooks) makes a model better on that kind
and can make it worse on everything else. Averaging the weights of both models can keep a
part of the gain and bring back most of what was lost. It needs no training. The idea is
published (WiSE-FT, "Robust fine-tuning of zero-shot models"). This is our own small version.

Layers that only the trained model has (CTC and tag head) are copied unchanged. They were
trained on the encoder of that model, so measure them again after mixing: in our test the
word times stayed good and the tags did not (README.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from scribelake_voice.train.finetune import ROOT, save_atomic


def mix(checkpoint: Path, base: Path, share: float) -> dict:
    """A checkpoint like `checkpoint`: share (0 to 1) of its weights + (1 - share) of the weights of `base`."""
    if not 0 <= share <= 1:
        raise ValueError(f"share must be between 0 and 1, got {share}")
    trained, start = (torch.load(p, map_location="cpu", weights_only=True) for p in (checkpoint, base))
    ours, theirs = trained["model_state_dict"], start["model_state_dict"]
    if trained["dims"] != start["dims"] or not set(theirs) <= set(ours):
        raise ValueError(f"{checkpoint} was not trained from {base}: they hold different layers")
    meta = trained.get("meta") or {}
    if (meta.get("arch") or {}).get("positions", "abs") != "abs":
        raise ValueError("a model with rotary positions cannot be averaged with one that has added positions")
    mixed = {k: (share * v.float() + (1 - share) * theirs[k].float()).to(v.dtype) if k in theirs else v
             for k, v in ours.items()}
    return {**trained, "model_state_dict": mixed, "meta": {**meta, "mixed_with_base": 1 - share}}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Average a trained model with the model it started from.")
    p.add_argument("--checkpoint", required=True, help="trained model")
    p.add_argument("--base", default=str(ROOT / "data/weights/base.en.pt"), help="the model it was trained from")
    p.add_argument("--share", type=float, required=True, help="percent of the trained model, 0 to 100")
    p.add_argument("--out", required=True, help="output folder")
    a = p.parse_args(argv)
    if 0 < a.share < 1:
        raise SystemExit(f"--share is in percent: {a.share} would be almost only the base model. Did you mean {100 * a.share:g}?")
    path = Path(a.out) / "model.pt"
    if path.exists():
        raise SystemExit(f"{path} already exists: choose another --out")
    save_atomic(mix(a.checkpoint, a.base, a.share / 100), path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
