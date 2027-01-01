"""Does lips training fit on this GPU, and how fast is it?  Run this FIRST (about 5-10 minutes).

Run (from experts/lips):
  .venv/Scripts/python scripts/gpu_fit_test.py                 # real weights, cuda, the ladder below
  .venv/Scripts/python scripts/gpu_fit_test.py --mode plain
  .venv/Scripts/python scripts/gpu_fit_test.py --device cpu --steps 2 --frames 25 --no-ladder   # smoke check

It needs NO training data: it trains a few steps on random mouth pictures with random
teacher targets (same shapes as real ones), which costs the same memory and time.
For each setting it prints peak GPU memory and seconds per training step (one chunk).
Ladder (largest first): batch 2 x 150 frames (6 s), 2 x 100, 1 x 150, 1 x 100, 1 x 75, 1 x 50;
each with gradient checkpointing on; if one runs out of memory the next is tried.
Send the printed JSON lines back.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.train.loop import build_student, student_forward  # noqa: E402
from scribelake_lips.train.losses import total_loss  # noqa: E402

WEIGHTS = LIPS / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth"
LADDER = [(2, 150), (2, 100), (1, 150), (1, 100), (1, 75), (1, 50)]
SUGGEST = ("Out of memory. Try, in this order: --frames 75 (3 s chunks), batch 1, keep checkpointing on, "
           "close other GPU programs (browser, games), then set max_chunk_frames in configs/train_4gb.json "
           "to the largest setting that fitted.")


def fake_batch(b: int, t: int, vocab: int, device: str, k: int = 32) -> dict:
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(b, t, vocab, generator=g)
    vals, idx = torch.log_softmax(logits, -1).topk(k, -1)
    batch = {
        "video": torch.randn(b, t, 1, 88, 88, generator=g),
        "face_px": 10 + 60 * torch.rand(b, t, generator=g),
        "visible": torch.rand(b, t, generator=g),
        "missing": torch.rand(b, t, generator=g) < 0.1,
        "t_enc": torch.randn(b, t, 768, generator=g).half(),
        "t_idx": idx, "t_logp": vals.half(),
        "mask": torch.ones(b, 1, t, dtype=torch.bool),
    }
    return {k2: v.to(device) for k2, v in batch.items()}


def try_setting(model, params, b: int, t: int, steps: int, device: str, fp16: bool, ckpt: bool) -> dict:
    use_amp = fp16 and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    opt = torch.optim.AdamW(params, lr=1e-4)
    batch = fake_batch(b, t, model.ctc.ctc_lo.out_features, device)
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    times = []
    for s in range(steps + 1):                      # step 0 = warm-up, not timed
        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out = student_forward(model, batch, ckpt=ckpt)
        loss, _ = total_loss(out, batch)
        (scaler.scale(loss) if scaler else loss).backward()
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        if s:
            times.append(time.perf_counter() - t0)
    rec = {"batch": b, "frames": t, "seconds_of_video": t / 25, "checkpointing": ckpt, "fp16": use_amp,
           "sec_per_step": round(sum(times) / len(times), 3), "loss_finite": bool(torch.isfinite(loss))}
    if device.startswith("cuda"):
        rec["peak_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        rec["reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["robust", "plain"], default="robust")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--random-weights", action="store_true", help="no checkpoint needed (same memory/speed)")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--no-ladder", action="store_true", help="only --batch x --frames")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--no-checkpointing", action="store_true")
    a = ap.parse_args()

    if a.device.startswith("cuda"):
        if not torch.cuda.is_available():
            sys.exit("CUDA is not available: install the CUDA build of torch (see TRAIN_ON_GPU.md) or use --device cpu")
        p = torch.cuda.get_device_properties(0)
        print(json.dumps({"gpu": p.name, "total_mb": round(p.total_memory / 2 ** 20), "torch": torch.__version__,
                          "cuda": torch.version.cuda}))
    weights = None if (a.random_weights or not a.weights.exists()) else a.weights
    if weights is None:
        print(json.dumps({"note": "random weights (no checkpoint found or --random-weights): memory/speed are the same"}))
    model = build_student(weights, a.mode, a.device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(json.dumps({"mode": a.mode, "trainable": sum(p.numel() for p in params),
                      "frozen_on_device": sum(p.numel() for p in model.parameters() if not p.requires_grad)}))
    settings = [(a.batch, a.frames)] if a.no_ladder else LADDER
    fitted = None
    for b, t in settings:
        try:
            rec = try_setting(model, params, b, t, a.steps, a.device, not a.no_fp16, not a.no_checkpointing)
            print(json.dumps(rec))
            fitted = fitted or rec
        except torch.cuda.OutOfMemoryError:
            print(json.dumps({"batch": b, "frames": t, "result": "out of memory"}))
            torch.cuda.empty_cache()
            if a.no_ladder:
                print(SUGGEST)
    if fitted:
        print(json.dumps({"largest_that_fitted": {"batch_size": fitted["batch"],
                                                  "max_chunk_frames": fitted["frames"]}}))
    else:
        print(SUGGEST)


if __name__ == "__main__":
    main()
