"""Compare checkpoints with ONE number per condition: WER.

    python -m scribelake_voice.train.evaluate --checkpoint A.pt [--checkpoint B.pt] --root <librispeech subset> --n 200

WER (word error rate) = wrong words per 100 spoken words (substitutions +
deletions + insertions, divided by reference words, x100). Lower is better.
It is computed with jiwer after a simple normaliser that we wrote: lowercase,
remove punctuation except apostrophes, collapse repeated spaces. (This is NOT
OpenAI's full English normaliser, so numbers are only comparable inside this
table.)

Conditions (generated from a seed, so every checkpoint hears identical audio):
  clean, music at 10 dB and 0 dB SNR, noise at 10 dB and 0 dB SNR (computer-made
  noise), and real noise at 10 dB and 0 dB when --noise-dir is given,
  long = several utterances glued to ~45 s, decoded in ONE pass with
  variable_length=True.
  length 5s ... 90s (only with --length-minutes): clean utterances glued to exactly
  that length, decoded in ONE pass. Every row has the same total amount of audio.
The base.en baseline gets extra long-audio rows, for contrast:
  "30s window": pads/cuts to 30 s, so everything after 30 s is lost;
  "OpenAI long method": openai-whisper's own transcribe(), which moves a 30 s
  window along the audio. This is the fair number to beat on long audio.
The baseline (plain base.en) is always the first column.
Speed = seconds of computing per minute of audio, one ~45 s clip at a time.
Every transcript is saved next to the scores, so they can be read by hand.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import jiwer
import numpy as np
import torch

from scribelake_voice.model.decode import greedy_decode_batch
from scribelake_voice.model.mel import N_SAMPLES, log_mel_spectrogram, pad_or_trim
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import load_whisper
from scribelake_voice.train.data import (
    NOISE_KINDS, SAMPLE_RATE, BatchBuilder, BatchConfig, LibriSpeech, NoiseSources, SoundFolder, mix_noise,
    synthetic_noise,
)
from scribelake_voice.train.speed import use_full_speed

ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = ["clean", "music 10dB", "music 0dB", "noise 10dB", "noise 0dB", "real noise 10dB", "real noise 0dB",
              "long ~45s"]
LENGTHS_S = (5, 15, 30, 60, 90)


def normalize(text: str) -> str:
    """lowercase, drop punctuation except apostrophes, collapse spaces."""
    text = re.sub(r"[^a-z0-9' ]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def build_conditions(ds: LibriSpeech, n: int, n_long: int, seed: int, music_dir=None, noise_dir=None):
    """-> {condition: [(audio, reference_text), ...]} (deterministic)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds))[:n]
    src = NoiseSources(dataset=ds, music_dir=SoundFolder(music_dir) if music_dir else None)
    real_noise = SoundFolder(noise_dir) if noise_dir else None
    short = [ds.item(int(i)) for i in order]
    conds: Dict[str, List[Tuple[np.ndarray, str]]] = {"clean": short}
    for name, snr in (("music 10dB", 10), ("music 0dB", 0), ("noise 10dB", 10), ("noise 0dB", 0),
                      ("real noise 10dB", 10), ("real noise 0dB", 0)):
        items = []
        if name.startswith("real noise") and real_noise is None:
            conds[name] = items
            continue
        for k, (audio, text) in enumerate(short):
            r = np.random.default_rng([seed, hash_name(name), k])
            if name.startswith("music"):
                bg = src.music(len(audio), r)
            elif name.startswith("real noise"):
                bg = real_noise.crop(len(audio), r)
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


def build_lengths(ds: LibriSpeech, minutes: float, seed: int) -> Dict[str, List[Tuple[np.ndarray, str]]]:
    """Clean clips of exactly 5, 15, 30, 60 and 90 s, `minutes` of audio for each length."""
    glue = BatchBuilder(ds, BatchConfig(length_mode="variable"))
    out = {}
    for seconds in LENGTHS_S:
        rng = np.random.default_rng([seed, seconds])
        n = max(1, round(minutes * 60 / seconds))
        out[f"length {seconds}s"] = [glue._concat_to_length(seconds * SAMPLE_RATE, rng)[:2] for _ in range(n)]
    return out


def hash_name(name: str) -> int:
    return sum(ord(c) * (i + 1) for i, c in enumerate(name))


@torch.no_grad()
def decode_many(model, tok, audios: List[np.ndarray], variable: bool, device: str) -> List[str]:
    """Clips -> texts, in the same order. variable=True keeps each clip's real length.

    Clips of equal length go through the model together, 8 minutes of audio at a time.
    """
    prompt_len = len(tok.sot_sequence_including_notimestamps)
    # Real length: the whole text window (448 tokens, minus a small margin and the prompt).
    max_new = model.dims.n_text_ctx - 8 - prompt_len if variable else model.dims.n_text_ctx // 2
    groups: Dict[int, List[int]] = {}
    for i, audio in enumerate(audios):
        groups.setdefault(len(audio) if variable else N_SAMPLES, []).append(i)
    texts = [""] * len(audios)
    model.encoder.variable_length = variable
    try:
        for samples, members in groups.items():
            size = min(16, max(1, 16 * N_SAMPLES // samples))
            for k in range(0, len(members), size):
                part = members[k : k + size]
                mel = torch.stack([log_mel_spectrogram(pad_or_trim(audios[i], samples), n_mels=model.dims.n_mels)
                                   for i in part])
                for i, tokens in zip(part, greedy_decode_batch(model, mel.to(device), tok, max_new_tokens=max_new)):
                    texts[i] = tok.decode(tokens).strip()
    finally:
        model.encoder.variable_length = False
    return texts


def openai_long(reference, audio: np.ndarray) -> str:
    """OpenAI's own way to read long audio: a 30 s window that moves along (greedy, no retries)."""
    fp16 = next(reference.parameters()).device.type == "cuda"
    return reference.transcribe(audio, language="en", temperature=0.0, condition_on_previous_text=False,
                                fp16=fp16)["text"]


def run_set(transcribe: Callable[[List[np.ndarray]], List[str]], items):
    """-> (WER, seconds of computing, seconds of audio, [[reference, transcript], ...])."""
    t0 = time.time()
    written = transcribe([audio for audio, _ in items])
    elapsed = time.time() - t0
    pairs = [[normalize(text), normalize(w)] for (_, text), w in zip(items, written)]
    wer = 100.0 * jiwer.wer([r for r, _ in pairs], [h for _, h in pairs])
    return wer, elapsed, sum(len(a) for a, _ in items) / SAMPLE_RATE, pairs


def evaluate_model(model, tok, conds, lengths, short_variable: bool, device: str, reference=None):
    """Score one model. `reference` (OpenAI's own model) adds the baseline's extra rows."""
    res, texts = {}, {}

    def ours(variable):
        return lambda audios: decode_many(model, tok, audios, variable, device)

    def add(name, transcribe, items):
        wer, elapsed, seconds, texts[name] = run_set(transcribe, items)
        res[name] = round(wer, 2)
        return elapsed / (seconds / 60.0)

    for name in CONDITIONS:
        if conds[name]:
            speed = add(name, ours(name == "long ~45s" or short_variable), conds[name])
    for name, items in lengths.items():
        add(name, ours(True), items)
    if conds["long ~45s"]:
        # These clips all differ in length, so they run one by one: the honest speed for one video.
        res["sec per min audio (~45s clips)"] = round(speed, 2)
    if reference is not None:
        if conds["long ~45s"]:
            add("long ~45s, 30s window", ours(False), conds["long ~45s"])
        for name, items in {"long ~45s": conds["long ~45s"], **lengths}.items():
            if items and len(items[0][0]) > N_SAMPLES:
                add(f"{name}, OpenAI long method", lambda audios: [openai_long(reference, a) for a in audios], items)
    return res, texts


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
    p.add_argument("--noise-dir", default=None, help="adds the 'real noise' rows")
    p.add_argument("--length-minutes", type=float, default=0.0,
                   help="minutes of audio per 'length' row (0 = leave these rows out)")
    p.add_argument("--short-mode", default="pad", choices=["pad", "variable"],
                   help="how short clips are fed: padded to 30 s (OpenAI way) or at real length")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out", default="eval_results.json")
    a = p.parse_args(argv)
    use_full_speed()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device

    ds = LibriSpeech(a.root)
    n = min(a.n, len(ds))
    conds = build_conditions(ds, n, a.n_long if a.n_long is not None else max(1, n // 10), a.seed,
                             a.music_dir, a.noise_dir)
    lengths = build_lengths(ds, a.length_minutes, a.seed) if a.length_minutes > 0 else {}
    tok = get_tokenizer()
    results, transcripts = {}, {}
    for label, path in [("baseline", a.base)] + [(Path(c).parent.name or Path(c).stem, c) for c in a.checkpoint]:
        while label in results:
            label += "'"
        model = load_whisper(path, device=device)
        model.encoder.use_fast_attention()  # same output, faster on long clips
        reference = None
        if label == "baseline":
            import whisper
            reference = whisper.load_model(str(path), device=device)
        print(f"evaluating {label} ...", flush=True)
        results[label], transcripts[label] = evaluate_model(model, tok, conds, lengths, a.short_mode == "variable",
                                                            device, reference)
    table = format_table(results)
    print(table)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, "args": vars(a), "n": n, "device": device}, indent=2))
    texts = out.with_suffix(".texts.json")
    texts.write_text(json.dumps(transcripts, indent=1), encoding="utf-8")
    print(f"wrote {out} and {texts}")
    return results


if __name__ == "__main__":
    main()
