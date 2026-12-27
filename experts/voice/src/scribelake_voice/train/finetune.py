"""Fine-tune our Whisper on speech with background music/noise.

    python -m scribelake_voice.train.finetune --train-root data/librispeech/LibriSpeech/train-clean-100 ...

Principle: teacher forcing. We show the model the audio and the *correct* text
so far, and ask it to predict the next piece of text at every position; the
loss is cross-entropy (how surprised the model is by the right answer).

The decoder sequence is  <sot> <notimestamps> " the words" <eot>.  The first
two tokens are just the fixed start-up prompt: the model never has to guess
them, so we MASK them out of the loss (label -100). Otherwise the loss would
reward/penalise something that has nothing to do with listening.

A stopped run can be continued: run the same command again with --resume. It
picks up from the last save (every --eval-every steps) and gives the same result
as a run that never stopped (on the GPU: up to its own rounding, which also
differs a little between two identical runs).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from scribelake_voice.model.ctc import char_log_probs, ctc_loss
from scribelake_voice.model.heads import tag_labels, tag_logits, tag_loss
from scribelake_voice.model.mel import log_mel_spectrogram
from scribelake_voice.model.rotary import ramp_mix
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import Whisper, load_whisper
from scribelake_voice.train.data import (
    BatchBuilder, BatchConfig, LibriSpeech, NoiseSources, SoundFolder,
)
from scribelake_voice.train.speed import use_full_speed

IGNORE = -100
SILENT_TEXT_WEIGHT = 0.1  # for the text loss of a batch in which nobody speaks
ROOT = Path(__file__).resolve().parents[3]  # experts/voice


class TrainBatch(NamedTuple):
    """One batch, ready for the model."""

    mel: torch.Tensor  # [batch, mels, spectrogram steps]
    inputs: torch.Tensor  # decoder tokens [batch, length]
    targets: torch.Tensor  # the next token at every position, -100 = not scored
    texts: List[str]  # for the CTC loss
    tags: Optional[torch.Tensor] = None  # speech/music/noise per 20 ms [batch, frames, 3], only with a tag head

    def to(self, device: str) -> "TrainBatch":
        return TrainBatch(*(x.to(device) if isinstance(x, torch.Tensor) else x for x in self))


def build_labels(tokenizer, texts: List[str], n_ctx: int = 448) -> Tuple[torch.Tensor, torch.Tensor]:
    """Texts -> (decoder inputs, targets), both [batch, length].

    Sequence = sot_sequence_including_notimestamps + tokens(" " + text) + eot.
    inputs = sequence[:-1], targets = sequence[1:] (predict the next token).
    Targets for the prompt part are -100 (ignored by the loss). Sequences are
    cut to the decoder's context (n_ctx tokens) and padded: inputs with eot,
    targets with -100. An empty text has only eot as its target: write nothing.
    """
    prompt = list(tokenizer.sot_sequence_including_notimestamps)
    seqs = []
    for t in texts:
        words = tokenizer.encode(" " + t.strip()) if t.strip() else []
        ids = prompt + words + [tokenizer.eot]
        seqs.append(ids[: n_ctx + 1])
    width = max(len(s) for s in seqs) - 1
    inputs = torch.full((len(seqs), width), tokenizer.eot, dtype=torch.long)
    targets = torch.full((len(seqs), width), IGNORE, dtype=torch.long)
    for b, s in enumerate(seqs):
        inputs[b, : len(s) - 1] = torch.tensor(s[:-1])
        targets[b, : len(s) - 1] = torch.tensor(s[1:])
        targets[b, : len(prompt) - 1] = IGNORE  # mask the prompt: predicting it is not "listening"
    return inputs, targets


def compute_loss(model: Whisper, mel: torch.Tensor, inputs: torch.Tensor, targets: torch.Tensor,
                 features: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The decoder's loss. Pass `features` if the encoder has already run on `mel`.

    It is an average per token. If no clip in the batch has any text, that is an average
    over nothing but end tokens, and one of them would pull as hard as a whole clip of
    speech in another batch. SILENT_TEXT_WEIGHT turns that down.
    """
    logits = model(mel, inputs) if features is None else model.logits(inputs, features)
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=IGNORE)
    if (targets != IGNORE).sum() == len(targets):  # one target per clip: the end token
        loss = SILENT_TEXT_WEIGHT * loss
    return loss


def compute_losses(model: Whisper, batch: TrainBatch, ctc_weight: float = 0.0,
                   tag_weight: float = 0.0, heads_only: bool = False) -> Dict[str, torch.Tensor]:
    """{"loss": what we train on}, plus its parts when there is more than one.

    With a weight: loss = text_loss + ctc_weight * ctc_loss + tag_weight * tag_loss. All
    read the same encoder output, so the encoder runs once. To compare with a run without
    added heads on the same clips, compare this run's text_loss with that run's loss.
    heads_only: the text cannot change, so the decoder does not run and there is no text_loss.
    """
    if not (ctc_weight or tag_weight):
        return {"loss": compute_loss(model, batch.mel, batch.inputs, batch.targets)}
    features = model.encoder(batch.mel)
    parts = {} if heads_only else {
        "text_loss": compute_loss(model, batch.mel, batch.inputs, batch.targets, features)}
    loss = parts.get("text_loss", 0.0)
    if ctc_weight:
        parts["ctc_loss"] = ctc_loss(char_log_probs(model.ctc_head, features), batch.texts)
        loss = loss + ctc_weight * parts["ctc_loss"]
    if tag_weight:
        parts["tag_loss"] = tag_loss(tag_logits(model, features), batch.tags)
        loss = loss + tag_weight * parts["tag_loss"]
    return {"loss": loss, **parts}


def show(parts: Dict[str, float]) -> str:
    return "  ".join(f"{name} {value:.4f}" for name, value in parts.items())


def batch_to_tensors(batch, tokenizer, model: Whisper) -> TrainBatch:
    mel = torch.stack([log_mel_spectrogram(a, n_mels=model.dims.n_mels) for a in batch.audio])
    tags = None
    if model.tag_head is not None:  # one label per encoder frame = two spectrogram steps
        tags = tag_labels(batch.speech, batch.music, batch.noise, (mel.shape[-1] + 1) // 2)
    return TrainBatch(mel, *build_labels(tokenizer, batch.texts, model.dims.n_text_ctx), batch.texts, tags)


def prepare_ahead(prepare: Callable, first: int, last: int, ahead: int) -> Iterator:
    """Yield prepare(first), ..., prepare(last - 1), made up to `ahead` items early.

    Reading and mixing audio takes about as long as the GPU needs to train on it, so
    ONE background thread does it while the GPU works. A thread, not extra processes:
    those ran a 16 GB Windows laptop out of memory. Order and content do not change.
    """
    if ahead <= 0:
        yield from map(prepare, range(first, last))
        return
    pool, waiting = ThreadPoolExecutor(max_workers=1), deque()
    try:
        for i in range(first, last):
            while len(waiting) < ahead and i + len(waiting) < last:
                waiting.append(pool.submit(prepare, i + len(waiting)))
            yield waiting.popleft().result()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def save_checkpoint(model: Whisper, path: Path, meta: Optional[dict] = None) -> None:
    """OpenAI-compatible: {"dims": dict, "model_state_dict": ...} (+ ignored extra "meta")."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt = {"dims": asdict(model.dims), "model_state_dict": state,
            "meta": {**(meta or {}), "arch": asdict(model.arch)}}
    save_atomic(ckpt, path)


def save_atomic(obj, path: Path) -> None:
    """Write to a temporary file, then swap it in: a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    for wait in (0.5, 1, 2, 4, 8, None):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: another program (a virus scanner) has the file open
            if wait is None:
                raise
            time.sleep(wait)


# Settings that may differ when a run is continued: they do not change the training.
RESUME_MAY_DIFFER = {"resume", "out", "log_every", "prepare_ahead"}


def save_state(path: Path, progress: dict, metrics: dict, model, opt, scaler) -> None:
    """Everything needed to continue a run, in one file (about 0.9 GB for base.en)."""
    save_atomic({
        "progress": progress, "metrics": metrics,
        "model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
        "random": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                   "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
    }, path)


def load_state(path: Path, args: dict, model, opt, scaler) -> Tuple[dict, dict]:
    """Restore a save_state file in place. -> (progress, metrics)."""
    # weights_only=False because of the random states. This file is always our own.
    s = torch.load(path, map_location="cpu", weights_only=False)
    before = {**vars(build_parser().parse_args(["--train-root", "", "--out", ""])), **s["metrics"]["args"]}
    changed = [k for k in args if k not in RESUME_MAY_DIFFER and _plain(before[k]) != _plain(args[k])]
    if changed:
        raise ValueError("cannot resume with different settings: "
                         + ", ".join(f"{k} was {before[k]}, now {args[k]}" for k in changed))
    model.load_state_dict(s["model"], strict=True)
    opt.load_state_dict(s["optimizer"])
    scaler.load_state_dict(s["scaler"])
    random.setstate(s["random"]["python"])
    np.random.set_state(s["random"]["numpy"])
    torch.set_rng_state(s["random"]["torch"])
    if s["random"]["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["random"]["cuda"])
    return s["progress"], s["metrics"]


def _plain(value):
    return list(value) if isinstance(value, tuple) else value


def lr_at(step: int, max_steps: int, warmup: int, base_lr: float) -> float:
    """Linear warmup from 0, then linear decay to 0 at max_steps."""
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    return base_lr * max(0.0, (max_steps - step) / max(max_steps - warmup, 1))


@torch.no_grad()
def validate(model, batches: list, device: str, amp_ctx, ctc_weight: float = 0.0,
             tag_weight: float = 0.0, heads_only: bool = False) -> Dict[str, float]:
    model.eval()
    totals = {"loss": 0.0}
    for batch in batches:
        batch = batch.to(device)
        with amp_ctx():
            for name, part in compute_losses(model, batch, ctc_weight, tag_weight, heads_only).items():
                totals[name] = totals.get(name, 0.0) + part.item()
    model.train()
    return {name: total / max(len(batches), 1) for name, total in totals.items()}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default=str(ROOT / "data/weights/base.en.pt"), help="starting checkpoint")
    p.add_argument("--train-root", required=True)
    p.add_argument("--val-root", default=None, help="optional; enables validation loss")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--music-dir", default=None)
    p.add_argument("--noise-dir", default=None)
    p.add_argument("--val-music-dir", default=None, help="music for the validation loss (default: --music-dir)")
    p.add_argument("--val-noise-dir", default=None, help="noise for the validation loss (default: --noise-dir)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--amp", default="none", choices=["none", "bf16", "fp16"])
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=None, help="default: 10%% of max-steps")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--freeze-encoder-layers", type=int, default=0,
                   help="freeze the first N encoder layers and the convolutions before them (0 = nothing)")
    p.add_argument("--ctc-weight", type=float, default=0.0, help="add a CTC head with this loss weight (0 = no head)")
    p.add_argument("--ctc-lr", type=float, default=3e-3, help="learning rate of the CTC head, which starts untrained")
    p.add_argument("--tag-weight", type=float, default=0.0,
                   help="add a speech/music/noise tag head with this loss weight (0 = no head)")
    p.add_argument("--tag-lr", type=float, default=1e-3, help="learning rate of the tag head, which starts untrained")
    p.add_argument("--heads-only", action="store_true",
                   help="train only the CTC and tag heads and keep the rest of --base exactly as it is")
    p.add_argument("--length-mode", default="fixed30", choices=["fixed30", "variable"])
    p.add_argument("--length-range", type=float, nargs=2, default=(2.0, 60.0), metavar=("MIN_S", "MAX_S"))
    p.add_argument("--positions", default="abs", choices=["abs", "rope"],
                   help="how the encoder knows time: added positions (OpenAI) or rotary ones")
    p.add_argument("--rope-ramp", type=float, default=0.3,
                   help="with rope: share of max-steps over which rotary takes over (0 = at once)")
    p.add_argument("--noise-prob", type=float, default=0.5)
    p.add_argument("--music-prob", type=float, default=0.5)
    p.add_argument("--clean-prob", type=float, default=0.2)
    p.add_argument("--snr-range", type=float, nargs=2, default=(-5.0, 20.0), metavar=("MIN_DB", "MAX_DB"))
    p.add_argument("--partial-background", action="store_true", help="music/noise under a random part of a clip")
    p.add_argument("--background-only-prob", type=float, default=0.0,
                   help="share of clips without speech, half music and half noise")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue a stopped run in --out")
    p.add_argument("--eval-every", type=int, default=100, help="validate and save every N steps")
    p.add_argument("--val-batches", type=int, default=4)
    p.add_argument("--prepare-ahead", type=int, default=8,
                   help="batches kept ready by one background thread (0 = no background work)")
    p.add_argument("--log-every", type=int, default=10)
    return p


def main(argv=None) -> dict:
    a = build_parser().parse_args(argv)
    if a.heads_only and not (a.ctc_weight or a.tag_weight):
        raise SystemExit("--heads-only needs --ctc-weight or --tag-weight: there is nothing else to train")
    if a.heads_only and a.positions == "rope":
        raise SystemExit("--heads-only keeps the model as it is, and --positions rope would change it")
    use_full_speed()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model = load_whisper(a.base, device="cpu")
    added_lr = {"ctc_head": a.ctc_lr} if a.ctc_weight else {}  # added layers this run trains
    if a.tag_weight:
        added_lr["tag_head"] = a.tag_lr
    for name in added_lr:
        if getattr(model, name) is None:  # one that --base already has goes on from there
            model.add_layer(name, a.seed)
    if model.arch.positions == "rope" and a.positions != "rope":
        raise SystemExit("--base was trained with rotary positions: add --positions rope")
    base_mix = model.arch.rope_mix  # above 0 only if --base is already (partly) rotary: never go back
    model.encoder.variable_length = a.length_mode == "variable"
    model.encoder.freeze_layers(a.freeze_encoder_layers)
    if a.heads_only:
        model.requires_grad_(False)
        for name in added_lr:
            getattr(model, name).requires_grad_(True)
    model.encoder.use_fast_attention()  # same output, far less memory on long clips
    model.to(device).train()
    tok = get_tokenizer()

    def make_builder(root, seed, music_dir, noise_dir):
        ds = LibriSpeech(root)
        src = NoiseSources(
            dataset=ds,
            noise_dir=SoundFolder(noise_dir) if noise_dir else None,
            music_dir=SoundFolder(music_dir) if music_dir else None,
        )
        cfg = BatchConfig(a.batch_size, a.clean_prob, a.noise_prob, a.music_prob, tuple(a.snr_range),
                          a.length_mode, tuple(a.length_range), a.partial_background, a.background_only_prob)
        return BatchBuilder(ds, cfg, src, seed)

    missing = [f"--val-{kind}-dir" for kind in ("music", "noise")
               if getattr(a, f"{kind}_dir") and not getattr(a, f"val_{kind}_dir")]
    if a.val_root and missing:
        print(f"WARNING: no {' and '.join(missing)}, so validation uses the training sounds and its loss may look "
              "too good", flush=True)
    train_b = make_builder(a.train_root, a.seed, a.music_dir, a.noise_dir)
    val_b = make_builder(a.val_root, a.seed + 1, a.val_music_dir or a.music_dir,
                         a.val_noise_dir or a.noise_dir) if a.val_root else None

    # An added layer starts untrained, so it needs a much higher learning rate than the rest.
    names = tuple(f"{name}." for name in added_lr)
    pretrained = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith(names)]
    groups = [{"params": pretrained, "base_lr": a.lr}] if pretrained else []  # none with --heads-only
    groups += [{"params": list(getattr(model, name).parameters()), "base_lr": lr} for name, lr in added_lr.items()]
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01)
    warmup = a.warmup_steps if a.warmup_steps is not None else max(1, a.max_steps // 10)

    use_amp = a.amp != "none" and device == "cuda"  # autocast on CUDA only
    dtype = torch.bfloat16 if a.amp == "bf16" else torch.float16

    def amp_ctx():
        return torch.autocast("cuda", dtype=dtype) if use_amp else torch.autocast("cpu", enabled=False)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and a.amp == "fp16")

    ckpt_path, state_path = out / "model.pt", out / "state.pt"
    meta = {"length_mode": a.length_mode, "freeze_encoder_layers": a.freeze_encoder_layers,
            "max_steps": a.max_steps, **({"heads_only": True, "base": a.base} if a.heads_only else {})}
    metrics = {"args": vars(a), "device": device, "train": [], "val": []}
    # step = finished steps, data_seconds = time spent waiting for audio (part of seconds)
    progress = {"step": 0, "seconds": 0.0, "data_seconds": 0.0, "loss_sum": 0.0, "loss_n": 0}
    if state_path.exists():
        if not a.resume:
            raise SystemExit(f"{out} already holds a run. Add --resume to continue it, or choose another --out.")
        progress, metrics = load_state(state_path, vars(a), model, opt, scaler)
        print(f"resuming after step {progress['step']}", flush=True)
    elif a.resume:
        print("nothing to resume yet: starting from step 0", flush=True)
    t0 = time.time() - progress["seconds"]

    def set_positions(step):
        if a.positions == "rope":
            model.set_positions("rope", max(base_mix, ramp_mix(step, a.max_steps, a.rope_ramp)))

    def write_metrics():
        metrics["seconds"], metrics["data_seconds"] = time.time() - t0, progress["data_seconds"]
        if device == "cuda":  # reserved = what PyTorch really holds on the card, always >= allocated
            for key, now in (("peak_gpu_memory_gb", torch.cuda.max_memory_allocated()),
                             ("peak_gpu_reserved_gb", torch.cuda.max_memory_reserved())):
                metrics[key] = max(metrics.get(key, 0.0), now / 1e9)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    set_positions(progress["step"])
    # The same validation clips every time, so prepare them once.
    val_set = [batch_to_tensors(val_b.build(10_000_000 + i), tok, model) for i in range(a.val_batches)] if val_b else []
    if val_b is not None and progress["step"] == 0:
        first_val = validate(model, val_set, device, amp_ctx, a.ctc_weight, a.tag_weight, a.heads_only)
        metrics["val"].append({"step": 0, **first_val})
        print(f"step 0  val_{show(first_val)}", flush=True)

    batches = prepare_ahead(lambda i: batch_to_tensors(train_b.build(i), tok, model),
                            progress["step"] * a.grad_accum, a.max_steps * a.grad_accum, a.prepare_ahead)
    for step in range(progress["step"], a.max_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.max_steps, warmup, g.get("base_lr", a.lr))
        set_positions(step)
        for _ in range(a.grad_accum):
            t_data = time.time()
            batch = next(batches).to(device)
            progress["data_seconds"] += time.time() - t_data
            with amp_ctx():
                parts = compute_losses(model, batch, a.ctc_weight, a.tag_weight, a.heads_only)
            scaler.scale(parts["loss"] / a.grad_accum).backward()
            for name, part in parts.items():
                value = part.item()
                if not math.isfinite(value):
                    raise RuntimeError(f"{name} became {value} at step {step + 1}")
                progress[f"{name}_sum"] = progress.get(f"{name}_sum", 0.0) + value
            progress["loss_n"] += 1
        scaler.unscale_(opt)
        for g in opt.param_groups:  # one by one, so an added layer's large gradients do not shrink the others
            torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        done, last = step + 1, step + 1 == a.max_steps
        if done % a.log_every == 0 or last:
            avg = {name: progress[f"{name}_sum"] / progress["loss_n"] for name in parts}
            metrics["train"].append({"step": done, **avg, "lr": opt.param_groups[0]["lr"],
                                     "seconds": time.time() - t0})
            print(f"step {done}/{a.max_steps}  {show(avg)}  lr {opt.param_groups[0]['lr']:.2e}  "
                  f"{time.time() - t0:.0f}s", flush=True)
            progress.update({f"{name}_sum": 0.0 for name in parts}, loss_n=0)
        if done % a.eval_every == 0 or last:
            if val_b is not None:
                v = validate(model, val_set, device, amp_ctx, a.ctc_weight, a.tag_weight, a.heads_only)
                metrics["val"].append({"step": done, **v})
                print(f"step {done}  val_{show(v)}", flush=True)
            save_checkpoint(model, ckpt_path, {**meta, "step": done})  # step < max_steps: not finished
            progress["step"], progress["seconds"] = done, time.time() - t0
            write_metrics()
            save_state(state_path, progress, metrics, model, opt, scaler)
        else:
            write_metrics()

    metrics["checkpoint"] = str(ckpt_path)
    write_metrics()
    print(f"saved {ckpt_path}")
    return metrics


if __name__ == "__main__":
    main()
