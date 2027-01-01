"""Student model, forward pass with memory savers, and the training loop (4 GB GPU).

Modes (same data, same damage, same steps, same seed -> a fair ablation):
  robust  RobustVSRModel with FiLM + attention pooling + visibility head (+ missing-frame
          mask); the 250 M original weights are frozen; only ext_* (98,190 numbers) train.
  plain   the original architecture, no new layers; instead the affine weights of every
          LayerNorm in the Conformer encoder train (12 blocks x 5 norms x 1,536 + final
          norm 1,536 = 93,696 numbers, close to robust's 98,190). This answers "does the
          damaged data alone do the work, without our layers?".

Memory savers: the decoder (64 M) is removed from the GPU (distillation needs only
encoder + CTC head); fp16 autocast + GradScaler on CUDA; gradient checkpointing over
the ResNet stages and the 12 Conformer blocks; batch 1-2 + gradient accumulation.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Subset

from ..model_ext import freeze_base, load_robust, set_base_eval
from ..model_ext.film import size_condition
from .data import DamagedChunks, collate, is_val, read_index
from .damage_online import DamageConfig
from .losses import total_loss

MODES = ("robust", "plain")


# --------------------------------------------------------------------------- model

def plain_trainable(name: str) -> bool:
    """Encoder LayerNorm affine weights (the plain-mode budget)."""
    return name.startswith("encoder.") and (".norm_" in name or name.startswith("encoder.after_norm."))


def build_student(weights: str | Path | None, mode: str, device: str = "cpu", keep_decoder: bool = False,
                  model_kwargs: dict | None = None):
    """Original checkpoint -> student for `mode`. weights=None -> random weights of the size
    given by model_kwargs (smoke tests and the fit test without weights only)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    flags = dict(use_film=True, use_attn_pool=True, use_visibility=True) if mode == "robust" else {}
    if not weights:
        from ..model_ext import RobustVSRModel
        torch.manual_seed(0)
        model = RobustVSRModel(**flags, **(model_kwargs or {}))
    else:
        model, _ = load_robust(weights, "cpu", **flags)
    if mode == "robust":
        freeze_base(model)
    else:
        for n, p in model.named_parameters():
            p.requires_grad_(plain_trainable(n))
    if not keep_decoder:
        del model.decoder                       # not needed for distillation; saves ~250 MB fp32
    model.to(device)
    model.train()
    set_base_eval(model)                        # BatchNorm statistics frozen, no dropout
    return model


def trainable_state(model: nn.Module) -> dict:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_student_for_eval(weights: str | Path, checkpoint_path: str | Path, device: str = "cpu"):
    """Original weights + trained parameters from a training checkpoint -> eval model (with decoder)."""
    ck = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    mode = ck["mode"]
    flags = dict(use_film=True, use_attn_pool=True, use_visibility=True) if mode == "robust" else {}
    model, _ = load_robust(weights, "cpu", **flags)
    missing = [k for k in ck["trainable"] if k not in dict(model.named_parameters())]
    if missing:
        raise RuntimeError(f"checkpoint has unknown parameters: {missing[:5]}")
    with torch.no_grad():
        params = dict(model.named_parameters())
        for k, v in ck["trainable"].items():
            params[k].copy_(v)
    return model.to(device).eval(), ck


# --------------------------------------------------------------------------- forward

def _frontend(model, video, cond, ckpt: bool):
    fe = model.frontend
    b = video.shape[0]
    x = fe.frontend3D(video.transpose(1, 2))
    t = x.shape[2]
    x = x.transpose(1, 2).reshape(b * t, x.shape[1], x.shape[3], x.shape[4])
    cond_flat = None if cond is None else cond.reshape(b * t, cond.shape[-1])
    trunk = fe.trunk
    for i, layer in enumerate((trunk.layer1, trunk.layer2, trunk.layer3, trunk.layer4)):
        if ckpt and torch.is_grad_enabled() and x.requires_grad:
            x = checkpoint(layer, x, use_reentrant=False)
        else:
            x = layer(x)
        if model.use_film and cond_flat is not None:
            x = model.ext_film(i, x, cond_flat)
    x = model.ext_pool(x) if model.use_attn_pool else trunk.avgpool(x).flatten(1)
    return x.view(b, t, x.shape[1])


def student_forward(model, batch: dict, ckpt: bool = True, use_missing_mask: bool = True) -> dict:
    """Same maths as RobustVSRModel.encode_robust (tested), plus checkpointing.

    Returns {enc [B,T,768], logp [B,T,V], q [B,T] or None}.
    """
    video, mask = batch["video"], batch["mask"]
    cond = size_condition(batch["face_px"]) if getattr(model, "use_film", False) else None
    front = _frontend(model, video, cond, ckpt)
    q = model.ext_vis(front) if getattr(model, "use_visibility", False) else None
    x = model.proj_encoder(front)
    if use_missing_mask and getattr(model, "use_visibility", False) and "missing" in batch:
        mask = mask & (~batch["missing"]).unsqueeze(1)
    enc = model.encoder
    x, pos_emb = enc.pos_enc(x)
    for i, blk in enumerate(enc.encoders):
        bias = model.ext_vis.key_bias(q, i) if q is not None else None
        if ckpt and torch.is_grad_enabled():
            x = checkpoint(model._block, blk, x, pos_emb, mask, bias, use_reentrant=False)
        else:
            x = model._block(blk, x, pos_emb, mask, bias)
    x = enc.after_norm(x)
    return {"enc": x, "logp": model.ctc(x), "q": q}


# --------------------------------------------------------------------------- config

DEFAULT_CONFIG = {
    "weights": "data/weights/vsr_trlrs2lrs3vox2avsp_base.pth",
    "cache_dir": "data/train_cache",
    "teacher_dir": "data/train_cache/teacher",
    "out_dir": "runs/robust",
    "mode": "robust",
    "seed": 0,
    "device": "cuda",
    "fp16": True,
    "checkpointing": True,
    "batch_size": 1,
    "grad_accum": 8,
    "max_chunk_frames": 100,            # 4 s at 25 fps; longer chunks are cut at a random start
    "max_steps": 20000,                 # optimiser steps (each = batch_size x grad_accum chunks)
    "lr": 1e-3,
    "weight_decay": 0.0,
    "warmup_steps": 500,
    "grad_clip": 1.0,
    "num_workers": 2,
    "pin_memory": True,
    "log_every": 20,
    "save_every": 500,
    "eval_every": 1000,
    "val_fraction": 0.05,
    "val_max_chunks": 200,
    "use_missing_mask": True,
    "loss_weights": {"enc_mse": 1.0, "enc_cos": 1.0, "ctc_kl": 1.0, "vis_bce": 0.5, "ctc_sup": 0.0},
    "damage": {},
    "model_kwargs": {},                 # only used when weights is empty/null (tests)
}


def load_config(path: str | Path | None, overrides: dict | None = None) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path:
        user = json.loads(Path(path).read_text(encoding="utf-8"))
        user.pop("_comment", None)
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    return cfg


# --------------------------------------------------------------------------- loop helpers

def to_device(batch: dict, device: str, max_frames: int | None, rng: random.Random | None = None) -> dict:
    out = {}
    t = batch["video"].shape[1]
    a = 0
    if max_frames and t > max_frames:
        a = (rng or random).randint(0, t - max_frames)
    sl = slice(a, a + max_frames) if max_frames and t > max_frames else slice(None)
    for k, v in batch.items():
        if not torch.is_tensor(v):
            out[k] = v
        elif k in ("tokens", "token_lengths"):
            out[k] = v.to(device)
        elif k == "lengths":
            out[k] = (v - a).clamp(0, max_frames or t).to(device) if sl.start is not None else v.to(device)
        elif k == "mask":
            out[k] = v[:, :, sl].to(device, non_blocking=True)
        else:
            out[k] = v[:, sl].to(device, non_blocking=True)
    if sl.start is not None:
        out.pop("tokens", None)        # a cut chunk no longer matches its transcript
        out.pop("token_lengths", None)
    return out


def lr_at(step: int, cfg: dict) -> float:
    w = max(1, cfg["warmup_steps"])
    if step < w:
        return cfg["lr"] * (step + 1) / w
    p = (step - w) / max(1, cfg["max_steps"] - w)
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def peak_mb(device: str) -> float | None:
    if device.startswith("cuda") and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    return None


def split_rows(rows: list[dict], cfg: dict) -> tuple[list[dict], list[dict]]:
    # split seed fixed at 0: the same validation videos for every run and every seed
    train = [r for r in rows if not is_val(r["group"], cfg["val_fraction"], 0)]
    val = [r for r in rows if is_val(r["group"], cfg["val_fraction"], 0)]
    return train, val[: cfg["val_max_chunks"]]


def save_checkpoint(path: Path, model, opt, scaler, step: int, epoch: int, pos: int, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"trainable": trainable_state(model), "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "step": step, "epoch": epoch, "pos": pos, "mode": cfg["mode"], "config": cfg,
                "torch_rng": torch.get_rng_state(), "py_rng": random.getstate(),
                "np_rng": np.random.get_state()}, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate_loss(model, loader, cfg: dict, device: str) -> dict:
    sums, n = {}, 0
    for batch in loader:
        b = to_device(batch, device, None)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=cfg["fp16"] and device.startswith("cuda")):
            out = student_forward(model, b, ckpt=False, use_missing_mask=cfg["use_missing_mask"])
        total, parts = total_loss(out, b, cfg["loss_weights"])
        for k, v in {**parts, "total": float(total)}.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
    return {k: round(v / max(1, n), 6) for k, v in sums.items()}


# --------------------------------------------------------------------------- train

def train(cfg: dict, resume: bool = True, log=print, rows: list[dict] | None = None,
          max_steps_override: int | None = None) -> dict:
    """Train one run. Writes out_dir/{config.json, log.jsonl, last.pt, step_XXXXXX.pt}."""
    device = cfg["device"]
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device is cuda but torch.cuda.is_available() is False "
                           "(install the CUDA build of torch, see TRAIN_ON_GPU.md)")
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    rows = rows if rows is not None else read_index(Path(cfg["cache_dir"]))
    if not rows:
        raise RuntimeError(f"no chunks in {cfg['cache_dir']}/index.jsonl (run precompute_teacher.py first)")
    train_rows, val_rows = split_rows(rows, cfg)
    damage = DamageConfig.from_dict(cfg["damage"])
    tok = None
    if cfg["loss_weights"].get("ctc_sup", 0) > 0:
        from ..model.tokenizer import default_tokenizer
        tok = default_tokenizer()
    ds = DamagedChunks(cfg["cache_dir"], cfg["teacher_dir"], train_rows, damage, cfg["seed"], tok)
    val_ds = DamagedChunks(cfg["cache_dir"], cfg["teacher_dir"], val_rows, damage, cfg["seed"] + 999, tok)

    model = build_student(cfg["weights"], cfg["mode"], device, model_kwargs=cfg.get("model_kwargs"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    use_amp = cfg["fp16"] and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    step, epoch, pos = 0, 0, 0
    last = out_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(str(last), map_location="cpu", weights_only=False)
        if ck["mode"] != cfg["mode"]:
            raise RuntimeError(f"{last} is a {ck['mode']} run, config says {cfg['mode']}")
        with torch.no_grad():
            named = dict(model.named_parameters())
            for k, v in ck["trainable"].items():
                named[k].copy_(v.to(device))
        opt.load_state_dict(ck["optimizer"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step, epoch, pos = ck["step"], ck["epoch"], ck["pos"]
        torch.set_rng_state(ck["torch_rng"])
        random.setstate(ck["py_rng"])
        np.random.set_state(ck["np_rng"])
        log(f"resumed from {last}: step {step}, epoch {epoch}, batch {pos}")

    n_trainable = count_trainable(model)
    log(f"mode {cfg['mode']}: {n_trainable:,} trainable numbers; {len(train_rows)} train chunks, "
        f"{len(val_rows)} val chunks; device {device}; fp16 {use_amp}")
    max_steps = max_steps_override or cfg["max_steps"]
    crop_rng = random.Random(cfg["seed"] + 7)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate, num_workers=0)
    log_f = open(out_dir / "log.jsonl", "a", encoding="utf-8")
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    accum = max(1, cfg["grad_accum"])
    done = False
    try:
        while not done:
            ds.set_epoch(epoch)
            g = torch.Generator().manual_seed(cfg["seed"] * 100_003 + epoch)
            order = torch.randperm(len(ds), generator=g).tolist()
            loader = DataLoader(Subset(ds, order[pos * cfg["batch_size"]:]), batch_size=cfg["batch_size"],
                                shuffle=False, collate_fn=collate, num_workers=cfg["num_workers"],
                                pin_memory=cfg["pin_memory"] and device.startswith("cuda"),
                                persistent_workers=False)
            t0 = time.perf_counter()
            running: dict = {}
            micro = 0
            for batch in loader:
                b = to_device(batch, device, cfg["max_chunk_frames"], crop_rng)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    out = student_forward(model, b, ckpt=cfg["checkpointing"],
                                          use_missing_mask=cfg["use_missing_mask"])
                loss, parts = total_loss(out, b, cfg["loss_weights"])   # outside autocast (BCE is fp32-only)
                (scaler.scale(loss / accum) if scaler else loss / accum).backward()
                for k, v in parts.items():
                    running[k] = running.get(k, 0.0) + v / accum
                micro += 1
                pos += 1
                if micro % accum:
                    continue
                for grp in opt.param_groups:
                    grp["lr"] = lr_at(step, cfg)
                if scaler:
                    scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
                if scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % cfg["log_every"] == 0 or step == 1:
                    rec = {"step": step, "epoch": epoch, "lr": lr_at(step - 1, cfg), "grad_norm": float(gn),
                           "sec_per_step": round((time.perf_counter() - t0) / max(1, micro // accum), 3),
                           "peak_mb": peak_mb(device), **{k: round(v, 6) for k, v in running.items()}}
                    if getattr(model, "use_visibility", False):
                        rec["vis_gates_abs_mean"] = float(model.ext_vis.gates.detach().abs().mean())
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    log(json.dumps(rec))
                running = {}
                if cfg["eval_every"] and step % cfg["eval_every"] == 0 and len(val_ds):
                    model.eval()
                    ev = evaluate_loss(model, val_loader, cfg, device)
                    model.train()
                    set_base_eval(model)
                    rec = {"step": step, "val": ev}
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    log(json.dumps(rec))
                if step % cfg["save_every"] == 0:
                    save_checkpoint(last, model, opt, scaler, step, epoch, pos, cfg)
                    save_checkpoint(out_dir / f"step_{step:06d}.pt", model, opt, scaler, step, epoch, pos, cfg)
                if step >= max_steps:
                    done = True
                    break
            if not done:
                epoch += 1
                pos = 0
        save_checkpoint(last, model, opt, scaler, step, epoch, pos, cfg)
    finally:
        log_f.close()
    return {"step": step, "epoch": epoch, "trainable": n_trainable, "peak_mb": peak_mb(device)}
