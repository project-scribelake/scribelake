"""Compare checkpoints with ONE number per condition: WER.

    python -m scribelake_voice.train.evaluate --checkpoint A.pt [--checkpoint B.pt] --root <librispeech subset> --n 200

WER (word error rate) = wrong words per 100 spoken words (substitutions +
deletions + insertions, divided by reference words, x100). Lower is better.
It is computed with jiwer after a simple normaliser that we wrote: lowercase,
remove punctuation except apostrophes, collapse repeated spaces. (This is NOT
OpenAI's full English normaliser, so numbers are only comparable inside this
table.)

Conditions (generated from a seed, so every checkpoint hears identical audio):
  clean, music at 10 dB and 0 dB SNR, noise at 10 dB and 0 dB SNR,
  long = several utterances glued to ~45 s, decoded in ONE pass with
  variable_length=True. The base.en baseline also gets "long (30 s window)":
  the plain OpenAI path that pads/cuts to 30 s, for contrast.
The baseline (plain base.en) is always the first column.
Speed = seconds of computing per minute of audio (all conditions together).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import jiwer
import numpy as np
import torch

from scribelake_voice.model.decode import greedy_decode
from scribelake_voice.model.mel import N_SAMPLES, log_mel_spectrogram, pad_or_trim
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import load_whisper
from scribelake_voice.train.data import (
    NOISE_KINDS, SAMPLE_RATE, LibriSpeech, NoiseSources, SoundFolder, mix_noise, synthetic_noise,
)

ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = ["clean", "music 10dB", "music 0dB", "noise 10dB", "noise 0dB", "long ~45s"]


def normalize(text: str) -> str:
    """lowercase, drop punctuation except apostrophes, collapse spaces."""
    text = re.sub(r"[^a-z0-9' ]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def build_conditions(ds: LibriSpeech, n: int, n_long: int, seed: int, music_dir=None, noise_dir=None):
    """-> {condition: [(audio, reference_text), ...]} (deterministic)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds))[:n]
    src = NoiseSources(dataset=ds, music_dir=SoundFolder(music_dir) if music_dir else None,
                       noise_dir=SoundFolder(noise_dir) if noise_dir else None)
    short = [ds.item(int(i)) for i in order]
    conds: Dict[str, List[Tuple[np.ndarray, str]]] = {"clean": short}
    for name, snr in (("music 10dB", 10), ("music 0dB", 0), ("noise 10dB", 10), ("noise 0dB", 0)):
        items = []
        for k, (audio, text) in enumerate(short):
            r = np.random.default_rng([seed, hash_name(name), k])
            if name.startswith("music"):
                bg = src.music(len(audio), r)
            elif src.noise_dir is not None:
                bg = src.noise(len(audio), r)
            else:  # cycle white/pink/brown/babble so each kind is represented
                bg = synthetic_noise(NOISE_KINDS[k % len(NOISE_KINDS)], len(audio), r, ds)
            items.append((mix_noise(audio, bg, snr), text))
        conds[name] = items
    long_items, pool = [], [int(i) for i in rng.permutation(len(ds))]
    for _ in range(n_long):
        audio, texts, total = [], [], 0
        while total < 45 * SAMPLE_RATE and pool:
            i = pool.pop()
            audio.append(ds.audio(i)); texts.append(ds.texts[i]); total += len(audio[-1])
        if not pool and total < 40 * SAMPLE_RATE:
            break
        long_items.append((np.concatenate(audio), " ".join(texts)))
    conds["long ~45s"] = long_items
    return conds


def hash_name(name: str) -> int:
    return sum(ord(c) * (i + 1) for i, c in enumerate(name))


@torch.no_grad()
def decode(model, tok, audio: np.ndarray, variable: bool, device: str) -> str:
    """One utterance -> text. variable=True keeps the real length (any length)."""
    prompt_len = len(tok.sot_sequence_including_notimestamps)
    if variable:
        mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels)
        max_new = model.dims.n_text_ctx - 8 - prompt_len  # up to 440 - prompt
    else:
        mel = log_mel_spectrogram(pad_or_trim(audio, N_SAMPLES), n_mels=model.dims.n_mels)
        max_new = model.dims.n_text_ctx // 2
    model.encoder.variable_length = variable
    tokens = greedy_decode(model, mel[None].to(device), tok, max_new_tokens=max_new)
    model.encoder.variable_length = False
    return tok.decode(tokens).strip()


def run_set(model, tok, items, variable: bool, device: str):
    refs, hyps = [], []
    t0, seconds = time.time(), 0.0
    for audio, text in items:
        hyps.append(normalize(decode(model, tok, audio, variable, device)))
        refs.append(normalize(text))
        seconds += len(audio) / SAMPLE_RATE
    elapsed = time.time() - t0
    return 100.0 * jiwer.wer(refs, hyps), elapsed, seconds


def evaluate_model(model, tok, conds, short_variable: bool, device: str, is_baseline: bool):
    res, elapsed, audio_s = {}, 0.0, 0.0
    for name in CONDITIONS:
        items = conds[name]
        if not items:
            continue
        wer, el, au = run_set(model, tok, items, variable=(name == "long ~45s") or short_variable, device=device)
        res[name] = round(wer, 2)
        elapsed += el; audio_s += au
    if is_baseline and conds["long ~45s"]:
        res["long ~45s, 30s window"] = round(run_set(model, tok, conds["long ~45s"], False, device)[0], 2)
    res["sec per min audio"] = round(elapsed / (audio_s / 60.0), 2)
    return res


def format_table(results: Dict[str, dict]) -> str:
    names = list(results)
    rows = list(next(iter(results.values())).keys())
    for r in {k for v in results.values() for k in v}:
        if r not in rows:
            rows.append(r)
    w0 = max(len(r) for r in rows) + 2
    cw = [max(len(n), 8) + 2 for n in names]
    lines = ["WER (wrong words per 100, lower is better)".ljust(w0) + "".join(n.rjust(c) for n, c in zip(names, cw))]
    for r in rows:
        lines.append(r.ljust(w0) + "".join(str(results[n].get(r, "-")).rjust(c) for n, c in zip(names, cw)))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", default=[], help="repeatable; baseline is always added first")
    p.add_argument("--base", default=str(ROOT / "data/weights/base.en.pt"))
    p.add_argument("--root", required=True, help="LibriSpeech subset folder, e.g. .../test-clean")
    p.add_argument("--n", type=int, default=200, help="utterances per short condition")
    p.add_argument("--n-long", type=int, default=None, help="number of ~45 s clips (default n/10)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--music-dir", default=None)
    p.add_argument("--noise-dir", default=None)
    p.add_argument("--short-mode", default="pad", choices=["pad", "variable"],
                   help="how short clips are fed: padded to 30 s (OpenAI way) or at real length")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out", default="eval_results.json")
    a = p.parse_args(argv)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device

    ds = LibriSpeech(a.root)
    n = min(a.n, len(ds))
    conds = build_conditions(ds, n, a.n_long if a.n_long is not None else max(1, n // 10), a.seed,
                             a.music_dir, a.noise_dir)
    tok = get_tokenizer()
    results = {}
    for label, path in [("baseline", a.base)] + [(Path(c).parent.name or Path(c).stem, c) for c in a.checkpoint]:
        while label in results:
            label += "'"
        model = load_whisper(path, device=device)
        print(f"evaluating {label} ...", flush=True)
        results[label] = evaluate_model(model, tok, conds, a.short_mode == "variable", device, label == "baseline")
    table = format_table(results)
    print(table)
    Path(a.out).write_text(json.dumps({"results": results, "n": n, "seed": a.seed, "device": device}, indent=2))
    print(f"wrote {a.out}")
    return results


if __name__ == "__main__":
    main()
