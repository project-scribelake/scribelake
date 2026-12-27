"""Fine-tune PANNs CNN14 to say when music and when speech is playing.

    python -m scribelake_music.train.finetune --out runs/ft2                 # full run
    python -m scribelake_music.train.finetune --out runs/ft2 --resume        # go on after a stop
    python -m scribelake_music.train.finetune --out runs/mem --max-steps 20 --no-val   # memory test

One step = one weight update, made from batch-size * grad-accum clips.

Rules that keep the result honest
---------------------------------
* The test set is never opened. A frozen set that is not "val" is refused, and so
  is a val set made from another splits file (its songs could be in training).
* Step 0 is the original PANNs. The best checkpoint is the one with the highest
  mean music F1 on validation among those that are no worse than step 0 in two
  things: false alarms on speech, and speech F1 (which counts speech "heard" in
  music without singing). If there is none, no best.pt is written and we say so.
* --max-steps is also the length of the learning-rate schedule, so a resumed run
  must use the same value. To stop early on purpose, use --stop-after-steps.

Resuming is exact: clip number i is the same whenever it is made, and last.pt
holds everything else (weights, optimizer, scaler, random states). On a GPU,
some operations are not repeatable to the last bit, so there it is exact up to
rounding.

Files in --out: last.pt (everything needed to resume), best.pt (weights only) and
metrics.json. All are written to a temporary file first and then renamed, so a
crash never leaves a half-written one.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import evaluate as E
from . import metrics as M
from .detector import FORMAT, MusicSpeechDetector
from .mix import TrainMix, frozen_info
from .splits import load_splits, splits_hash

ROOT = Path(__file__).resolve().parents[3]  # experts/music
WARMUP_TIMING_STEPS = 5  # the first steps of a session are slower; not counted in the timing
MAX_SKIPPED_IN_A_ROW = 20
# Settings that change the result. A resumed run must have the same ones.
FIXED_ARGS = ("batch_size", "grad_accum", "amp", "max_steps", "eval_every", "seed", "lr", "head_lr",
              "warmup_frac", "weight_decay", "no_val")


class RunError(Exception):
    """The run cannot start or go on. The message says why and what to do."""


# ------------------------------------------------------------------------ loss

def masked_bce(logits: Tensor, targets: Tensor, mask: Tensor, unmasked: Optional[Tensor] = None) -> Tensor:
    """Binary cross-entropy. Per output the mean over its unmasked steps, then the mean of both outputs.

    All inputs [B, steps, 2]. `unmasked` [2] is the number of unmasked steps per
    output to divide by. With gradient accumulation it must be counted over ALL
    micro-batches; their losses then simply add up to the loss of the full batch.
    An output without any unmasked step contributes 0 (and no gradient).
    """
    if unmasked is None:
        unmasked = mask.sum(dim=(0, 1))
    with torch.autocast(logits.device.type, enabled=False):
        loss = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
        return ((loss * mask).sum(dim=(0, 1)) / unmasked.clamp(min=1)).mean()


# ------------------------------------------------------- optimizer and schedule

def lr_factor(step: int, total: int, warmup_frac: float) -> float:
    """Share of the full learning rate at `step` (0-based): straight up, then a cosine down to 0."""
    warmup = round(warmup_frac * total)
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def make_optimizer(model: nn.Module, lr: float, head_lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW with four groups: (pretrained layers, new head) x (weight decay, none).

    Weight decay pulls weights towards 0. That makes no sense for biases and for
    the BatchNorm scales, whose neutral value is 1. All of those are 1-D.
    """
    groups = []
    for is_head, base_lr in ((False, lr), (True, head_lr)):
        for decays in (True, False):
            params = [p for name, p in model.named_parameters() if p.requires_grad
                      and name.startswith("fc_audioset.") == is_head and (p.ndim > 1) == decays]
            groups.append({"params": params, "lr": base_lr, "base_lr": base_lr,
                           "weight_decay": weight_decay if decays else 0.0})
    return torch.optim.AdamW(groups)


# -------------------------------------------------------------------- one step

def train_step(model: MusicSpeechDetector, micro_batches: Sequence[Dict[str, Tensor]], optimizer, scaler,
               autocast: Callable = nullcontext) -> dict:
    """One weight update from one or more micro-batches (already on the device).

    Returns {"loss", "grad_norm" (None if not finite), "skipped"}. Raises
    FloatingPointError before touching the weights if the loss is not finite.
    """
    unmasked = sum(b["loss_mask"].sum(dim=(0, 1)) for b in micro_batches)
    total = 0.0
    for batch in micro_batches:
        with autocast():
            logits = model.step_logits(batch["audio"])
        loss = masked_bce(logits, batch["steps"], batch["loss_mask"], unmasked)
        scaler.scale(loss).backward()
        total = total + loss.detach()
    total = float(total)
    if not math.isfinite(total):
        raise FloatingPointError(f"the loss is {total}")
    scaler.unscale_(optimizer)
    norm = float(nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 1.0))
    if not math.isfinite(norm) and not scaler.is_enabled():
        # Clipping by an infinite norm would write nan into the weights.
        raise FloatingPointError(f"the loss is {total} but the gradient norm is {norm}")
    scale = scaler.get_scale()
    scaler.step(optimizer)  # does nothing if fp16 gradients overflowed ...
    scaler.update()  # ... and then lowers the scale, which is how we notice
    optimizer.zero_grad(set_to_none=True)
    return {"loss": total, "grad_norm": norm if math.isfinite(norm) else None,
            "skipped": bool(scaler.get_scale() < scale)}


# ------------------------------------------------------------------ best so far

def is_new_best(summary: dict, baseline: dict, best: Optional[dict]) -> bool:
    """Does this validation beat the best so far, without being worse than step 0 on speech?"""
    if summary["speech_only_false_alarm_pct"] > baseline["speech_only_false_alarm_pct"] \
            or summary["speech_f1"] < baseline["speech_f1"]:
        return False
    return best is None or summary["mean_music_f1"] > best["mean_music_f1"]


# ---------------------------------------------------------------- saving files

def replace_file(tmp: Path, path: Path) -> None:
    """os.replace, but patient: on Windows a virus scanner or editor can hold a file for a moment."""
    for attempt in range(10):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.5)


def save_torch(content: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(content, tmp)
    replace_file(tmp, path)


def save_json(content: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(content, indent=1), encoding="utf-8")
    replace_file(tmp, path)


def cpu_weights(model: nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def get_rng() -> dict:
    """All random states as tensors and plain values, so weights_only=True can read them."""
    name, keys, pos, has_gauss, cached = np.random.get_state()
    version, state, gauss = random.getstate()
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": [name, keys.tolist(), int(pos), int(has_gauss), float(cached)],
            "python": [version, list(state), gauss]}


def set_rng(rng: dict) -> None:
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and len(rng["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(rng["cuda"])
    name, keys, pos, has_gauss, cached = rng["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    version, state, gauss = rng["python"]
    random.setstate((version, tuple(state), gauss))


# ------------------------------------------------------------------------ data

def open_val(folder: Path, train_splits_hash: str) -> tuple:
    """(clips, hash of set.json) of the frozen validation set. Looks at the split name before the clips."""
    try:
        info = frozen_info(folder)
    except FileNotFoundError as e:
        raise RunError(f"{e}\nFreeze it first: python -m scribelake_music.train.mix freeze --split val "
                       f"--out {folder}\nFor a memory test without it, add --no-val.") from e
    if info["split"] != "val":
        raise RunError(f"{folder} is a frozen {info['split']!r} set. Training may only look at 'val'.")
    if info["splits_hash"] != train_splits_hash:
        raise RunError(f"{folder} was made from another splits file than --splits, "
                       "so its songs or speakers could also be in the training data.")
    # Same number as "set_json_sha256" in the result files of evaluate.py.
    return E.load_set(folder), E.sha256(folder / "set.json")


def make_loader(dataset, start_step: int, stop_step: int, batch_size: int, grad_accum: int, workers: int,
                pin: bool) -> torch.utils.data.DataLoader:
    """Micro-batches for steps start_step to stop_step - 1, always in the same order.

    Step s uses items s*B to s*B + B - 1, where B = batch_size * grad_accum. So
    batch 8 with 2 micro-batches sees the same clips per step as batch 16, and
    resuming only means starting at a later item.
    """
    per_step = batch_size * grad_accum
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, sampler=range(start_step * per_step, stop_step * per_step),
        num_workers=workers, persistent_workers=workers > 0, prefetch_factor=4 if workers else None,
        pin_memory=pin,
        # The loader draws one number when it starts. With its own generator it
        # leaves the random state of dropout alone, so resuming stays exact.
        generator=torch.Generator().manual_seed(0))


# --------------------------------------------------------------------- reports

def _mean(values: List[Optional[float]]) -> Optional[float]:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def loss_history(steps: Dict[str, list], every: int) -> List[dict]:
    """One row per `every` steps: means over that window."""
    rows = []
    for a in range(0, len(steps["loss"]), every):
        part = {k: v[a:a + every] for k, v in steps.items()}
        rows.append({"step": a + len(part["loss"]), "lr": part["lr"][-1],
                     **{k: _mean(part[k]) for k in ("loss", "grad_norm", "compute_s", "data_wait_s")}})
    return rows


def timing(steps: Dict[str, list], sessions: List[int]) -> dict:
    """Seconds per step without the first few steps of each session (start or resume).

    compute = copy to the device, forward, backward, update. data wait = how long
    the GPU had nothing to do because the next batch was not ready.
    """
    n = len(steps["compute_s"])
    slow = {i for s in sessions for i in range(s, s + WARMUP_TIMING_STEPS)}
    keep = [i for i in range(n) if i not in slow]
    if not keep:
        return {"steps_measured": 0}
    compute = np.array([steps["compute_s"][i] for i in keep])
    wait = np.array([steps["data_wait_s"][i] for i in keep])
    return {"steps_measured": len(keep), "compute_s_median": float(np.median(compute)),
            "compute_s_mean": float(compute.mean()), "data_wait_s_mean": float(wait.mean()),
            "total_s_mean": float((compute + wait).mean()),
            "data_wait_pct": float(100 * wait.sum() / (compute + wait).sum())}


def print_report(result: dict) -> None:
    t = result["timing"]
    if t["steps_measured"]:
        print(f"time per step: {t['total_s_mean']:.3f} s = {t['compute_s_mean']:.3f} s compute "
              f"(median {t['compute_s_median']:.3f}) + {t['data_wait_s_mean']:.3f} s waiting for data "
              f"({t['data_wait_pct']:.0f}%), over {t['steps_measured']} steps after warm-up")
        if t["data_wait_pct"] > 10:
            print("  the model often waits for data: try more --workers")
    else:
        print(f"time per step: not measured, the first {WARMUP_TIMING_STEPS} steps are left out")
    m = result["peak_gpu_memory"]
    if m is None:
        print("peak GPU memory: not measured (no GPU used)")
    else:
        print(f"peak GPU memory: {m['allocated_gib']:.2f} GiB allocated, {m['reserved_gib']:.2f} GiB reserved, "
              f"of {m['total_gib']:.2f} GiB")
        if m["reserved_gib"] > 0.9 * m["total_gib"]:
            # On Windows the driver can move GPU memory to normal RAM instead of failing.
            print("  almost full. Windows may then use normal RAM, which is very slow: "
                  "prefer --batch-size 8 --grad-accum 2")


# ------------------------------------------------------------------------- run

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="run folder; must be new or empty without --resume")
    p.add_argument("--base", type=Path, default=ROOT / "data/weights/Cnn14_DecisionLevelMax_mAP=0.385.pth",
                   help="original PANNs weights")
    p.add_argument("--splits", type=Path, default=ROOT / "data/splits.json")
    p.add_argument("--musan", type=Path, help="replaces the dataset folder stored in the splits file")
    p.add_argument("--librispeech", type=Path, help="replaces the dataset folder stored in the splits file")
    p.add_argument("--val-set", type=Path, default=ROOT / "data/frozen2/val", help="frozen validation folder")
    p.add_argument("--no-val", action="store_true", help="no validation and no best.pt, for a memory test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1, help="micro-batches per step")
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], help="default: bf16 on a GPU, none on CPU")
    p.add_argument("--max-steps", type=int, default=6000, help="length of the run and of the learning-rate schedule")
    p.add_argument("--stop-after-steps", type=int,
                   help="save and stop once this step is reached; does not change the schedule")
    p.add_argument("--eval-every", type=int, default=500, help="validate and save every N steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-5, help="for the pretrained layers")
    p.add_argument("--head-lr", type=float, default=1e-4, help="for the 2-output head")
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=4, help="processes that mix clips; 0 = in this process")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--resume", action="store_true", help="go on from last.pt in --out")
    a = p.parse_args(argv)
    for name in ("batch_size", "grad_accum", "max_steps", "eval_every", "log_every"):
        if getattr(a, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be at least 1")
    if a.stop_after_steps is not None and a.stop_after_steps < 1:
        p.error("--stop-after-steps must be at least 1")
    if a.workers < 0 or not 0 <= a.warmup_frac < 1:
        p.error("--workers must be 0 or more, and --warmup-frac from 0 to below 1")
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("--device cuda, but torch sees no GPU")
    if a.amp is None:
        a.amp = "bf16" if a.device == "cuda" else "none"
    if a.amp == "fp16" and a.device == "cpu":
        p.error("--amp fp16 needs a GPU")
    if a.amp == "bf16" and a.device == "cuda" and not torch.cuda.is_bf16_supported():
        p.error("this GPU has no bf16; use --amp fp16")
    return a


def load_last(out: Path, fixed: dict) -> dict:
    """Read last.pt and refuse it if this command would not continue the same run."""
    path = out / "last.pt"
    if not path.is_file():
        raise RunError(f"--resume: there is no {path}. The run stopped before its first save; "
                       "delete the folder and start again without --resume.")
    last = torch.load(path, map_location="cpu", weights_only=True)
    if last.get("format") != FORMAT or "fixed" not in last:
        raise RunError(f"{path} is not a resume file of this program")
    old = last["fixed"]
    different = [f"  {k}: was {old.get(k)!r}, now {fixed.get(k)!r}"
                 for k in sorted({*old, *fixed}) if old.get(k) != fixed.get(k)]
    if different:
        raise RunError("--resume: this would not continue the same run:\n" + "\n".join(different))
    return last


def run(a: argparse.Namespace) -> dict:
    last_path, best_path, metrics_path = a.out / "last.pt", a.out / "best.pt", a.out / "metrics.json"
    if not a.resume and a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        raise RunError(f"{a.out} is not empty. Choose another --out, or add --resume to go on with that run.")
    if not a.splits.is_file():
        raise RunError(f"{a.splits} not found; first run python -m scribelake_music.train.splits")
    if not a.base.is_file():
        raise RunError(f"{a.base} not found; first run scripts/download_weights.py")
    splits = load_splits(a.splits, a.musan, a.librispeech)
    split_hash = splits_hash(splits)
    val_clips, val_hash = (None, None) if a.no_val else open_val(a.val_set, split_hash)
    # Everything that must not change between the sessions of one run.
    fixed = {**{k: getattr(a, k) for k in FIXED_ARGS}, "device": a.device, "split_hash": split_hash,
             "val_set_sha256": val_hash, "base_sha256": E.sha256(a.base)}
    last = load_last(a.out, fixed) if a.resume else None

    cuda = a.device == "cuda"
    model = MusicSpeechDetector.from_panns(a.base)
    if last:
        model.load_state_dict(last["model"], strict=True)
    model.to(a.device).train()
    optimizer = make_optimizer(model, a.lr, a.head_lr, a.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp == "fp16")
    # Plain numbers only. Saved in last.pt, so a resumed run has the full history.
    history = {"steps": {k: [] for k in ("loss", "grad_norm", "lr", "compute_s", "data_wait_s")},
               "val": [], "best": None, "sessions": [], "skipped_steps": [], "seconds": 0.0,
               "peak_allocated": 0, "peak_reserved": 0}
    step = 0
    if last:
        optimizer.load_state_dict(last["optimizer"])
        scaler.load_state_dict(last["scaler"])
        history, step = last["history"], last["step"]
    history["sessions"].append(step)
    started, seconds_before = time.perf_counter(), history["seconds"]
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    info = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, "seed": a.seed,
            "git": E.git_state(), "split_hash": split_hash, "val_set_sha256": val_hash,
            "base_sha256": fixed["base_sha256"], "device": a.device,
            "gpu": torch.cuda.get_device_name() if cuda else None, "torch": str(torch.__version__)}  # str: weights_only refuses its own class

    def report() -> dict:
        """Bring the totals up to date and write metrics.json."""
        history["seconds"] = seconds_before + time.perf_counter() - started
        memory = None
        if cuda:
            history["peak_allocated"] = max(history["peak_allocated"], torch.cuda.max_memory_allocated())
            history["peak_reserved"] = max(history["peak_reserved"], torch.cuda.max_memory_reserved())
            memory = {"allocated_gib": history["peak_allocated"] / 2**30,
                      "reserved_gib": history["peak_reserved"] / 2**30,
                      "total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30}
        best = history["best"]
        if best is not None:
            note = f"best.pt is step {best['step']}"
        elif a.no_val:
            note = "no validation in this run, so no best checkpoint"
        elif step == 0:
            note = "no training step yet"
        else:
            note = ("NO CHECKPOINT QUALIFIES: every one so far has more false alarms on speech, or a lower "
                    "speech F1, than the original PANNs. best.pt was not written.")
        result = {**info, "step": step, "finished": step == a.max_steps, "best": best, "best_note": note,
                  "timing": timing(history["steps"], history["sessions"]), "peak_gpu_memory": memory,
                  "train_seconds": history["seconds"], "sessions_started_at_step": history["sessions"],
                  "skipped_fp16_steps": history["skipped_steps"], "val_history": history["val"],
                  "loss_history": loss_history(history["steps"], a.log_every)}
        save_json(result, metrics_path)
        return result

    def save_best() -> None:
        save_torch({"format": FORMAT, "model": cpu_weights(model),
                    "meta": {**info, "step": step, "val": history["best"]}}, best_path)

    def save() -> None:
        """last.pt first: if we crash before best.pt, resuming can write it from last.pt."""
        report()
        save_torch({"format": FORMAT, "model": cpu_weights(model), "step": step, "fixed": fixed,
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "rng": get_rng(),
                    "history": history, "args": info["args"], "git": info["git"]}, last_path)
        if history["best"] is not None and history["best"]["step"] == step:
            save_best()

    def validate() -> None:
        """Score the validation set in float32, and update the best so far."""
        model.eval()
        scored = E.score_set(model, val_clips, a.batch_size, a.device)
        model.train()
        row = {"step": step, **M.summarise(scored.scores, scored.labels, sung_by_condition=scored.sung)}
        history["val"].append(row)
        # Step 0 is the original itself: the reference, never a candidate.
        new_best = step > 0 and is_new_best(row, history["val"][0], history["best"])
        if new_best:
            history["best"] = row
        false_speech = row["music_as_speech_pct"]
        print(f"step {step}  val: mean music F1 {row['mean_music_f1']:.2f}  "
              f"false alarms on speech {row['speech_only_false_alarm_pct']:.2f}%  "
              f"music marked as speech {'n/a' if false_speech is None else f'{false_speech:.2f}%'}  "
              f"speech F1 {row['speech_f1']:.2f}{'  (original PANNs)' if step == 0 else ''}"
              f"{'  new best' if new_best else ''}", flush=True)

    if last:
        print(f"resuming {a.out} at step {step} of {a.max_steps}", flush=True)
        if history["best"] is not None and history["best"]["step"] == step:
            save_best()  # in case we crashed between last.pt and best.pt
        set_rng(last["rng"])
        last = None  # frees a second copy of the weights and the optimizer state
    else:
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        if not a.no_val:
            validate()
            save()

    stop = min(a.max_steps, a.stop_after_steps or a.max_steps)
    if step < stop:
        dtype = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[a.amp]
        autocast = (lambda: torch.autocast(a.device, dtype=dtype)) if dtype else nullcontext
        dataset = TrainMix(splits, seed=a.seed, length=a.max_steps * a.batch_size * a.grad_accum)
        batches = iter(make_loader(dataset, step, stop, a.batch_size, a.grad_accum, a.workers, pin=cuda))
        while step < stop:
            t0 = time.perf_counter()
            micro = [next(batches) for _ in range(a.grad_accum)]
            t1 = time.perf_counter()
            factor = lr_factor(step, a.max_steps, a.warmup_frac)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
            micro = [{k: v.to(a.device, non_blocking=True) for k, v in b.items()} for b in micro]
            try:
                done = train_step(model, micro, optimizer, scaler, autocast)
            except FloatingPointError as e:
                raise RunError(f"step {step + 1}: {e}. Stopped before changing the weights. "
                               f"last.pt, if there is one, is from an earlier, healthy step.") from e
            if cuda:
                torch.cuda.synchronize()  # otherwise we would time only the queueing of the work
            step += 1
            for key, value in (("loss", done["loss"]), ("grad_norm", done["grad_norm"]), ("lr", a.lr * factor),
                               ("compute_s", time.perf_counter() - t1), ("data_wait_s", t1 - t0)):
                history["steps"][key].append(value)
            if done["skipped"]:
                history["skipped_steps"].append(step)
                recent = range(step - MAX_SKIPPED_IN_A_ROW + 1, step + 1)
                if history["skipped_steps"][-MAX_SKIPPED_IN_A_ROW:] == list(recent):
                    raise RunError(f"step {step}: {MAX_SKIPPED_IN_A_ROW} fp16 steps in a row overflowed, "
                                   "so nothing is being learned. Use --amp bf16 or none.")

            if step % a.log_every == 0 or step == stop:
                row = report()["loss_history"][-1]
                print(f"step {step}/{a.max_steps}  loss {row['loss']:.4f}  lr {row['lr']:.2e}  "
                      f"{row['compute_s']:.2f} s/step + {row['data_wait_s']:.2f} s data wait", flush=True)
            validates = not a.no_val and (step % a.eval_every == 0 or step == a.max_steps)
            if validates:
                validate()
            if validates or step % a.eval_every == 0 or step == stop:
                save()

    result = report()
    print_report(result)
    if step == a.max_steps:
        print(f"finished {step} steps in {result['train_seconds']:.0f} s. {result['best_note']}")
    else:
        print(f"stopped at step {step} of {a.max_steps}; go on with --resume. {result['best_note']}")
    return result


def main(argv=None) -> dict:
    a = parse_args(argv)
    try:
        return run(a)
    except RunError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(1) from e
    except torch.OutOfMemoryError as e:
        print(f"error: the GPU ran out of memory.\n{e}\n"
              "Close other programs that use the GPU, or start a NEW run (another --out) with\n"
              "    --batch-size 8 --grad-accum 2\n"
              "It sees the same clips per step and needs about half the memory. It cannot --resume a run\n"
              "made with batch 16. Nothing half-written was saved; an existing last.pt is still good.",
              file=sys.stderr)
        raise SystemExit(2) from e


if __name__ == "__main__":
    main()
