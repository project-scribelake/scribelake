"""Compare checkpoints with ONE number per condition: WER.

    python -m scribelake_voice.train.evaluate --checkpoint A.pt [--checkpoint B.pt] --root <librispeech subset> --n 200

WER (word error rate) = wrong words per 100 spoken words (substitutions +
deletions + insertions, divided by reference words, x100). Lower is better.
It is computed with jiwer, twice, after two ways of making texts comparable:
  - our simple normaliser: lowercase, no accents, no punctuation except apostrophes,
    single spaces;
  - OpenAI's English normaliser, which also treats spellings as equal (missus = mrs,
    favourite = favorite). Look at this one when comparing with base.en: a model
    fine-tuned on LibriSpeech may gain in the first table only by its spelling.

Conditions (generated from a seed, so every checkpoint hears identical audio):
  clean, music at 10 dB and 0 dB SNR, noise at 10 dB and 0 dB SNR (computer-made
  noise), and real noise at 10 dB and 0 dB when --noise-dir is given,
  long = several utterances glued to at least 45 s (about 45 to 65 s), decoded in
  ONE pass with variable_length=True.
  length 5s ... 90s (only with --length-minutes): clean utterances glued to exactly
  that length, decoded in ONE pass. Every row has the same total amount of audio.
  "padded to 30s": the same short clips fed the way Whisper expects. Compare a model
  in the way it was trained: base.en was never shown clips without padding, and
  often repeats itself on them.
Long audio, for contrast:
  "30s window" (baseline only): cuts at 30 s, so everything after 30 s is lost;
  "OpenAI long method": openai-whisper's own transcribe(), which moves a 30 s
  window along the audio (greedy, no retries). This is the fair number to beat on
  long audio. Every model that writes text with OpenAI's exact layers gets it, so an
  improvement from fine-tuning alone is not mistaken for one from reading in one pass.
  It needs the model's time marks, and our fine-tuning does not train those: after it
  a model often repeats itself there;
  "in 30s pieces" (every model): cut every 30 s, also in the middle of a word, each
  piece read on its own, without time marks. base.en is worse at this than with its marks.
So the number to beat is base.en in "OpenAI long method", and our result is the ONE pass
row. The pieces row shows what the same model does without long passes: the difference
between those two rows is what reading in one pass adds.
--loop-guard: a text that got stuck repeating one phrase is cut there (cut_loop in
model/decode.py), the same way for every model. OpenAI's long method then uses its own guard:
up to five new tries with random choices, which also start when a text is very unlikely.
A cut text no longer looks stuck and loses everything after the cut, so the number of cut
texts is printed and saved for every row ("in 30s pieces" counts pieces).
The baseline (plain base.en) is always the first column.
Speed = seconds of computing per minute of audio, one long clip at a time.
Every transcript is saved as written, so it can be read by hand or scored again.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import jiwer
import numpy as np
import torch

from scribelake_voice.model.decode import cut_if_stuck, greedy_decode_batch
from scribelake_voice.model.mel import N_SAMPLES, log_mel_spectrogram, pad_or_trim
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import ADDED_LAYERS, load_whisper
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
    """lowercase, drop accents and punctuation except apostrophes, collapse spaces."""
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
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
def decode_many(model, tok, audios: List[np.ndarray], variable: bool, device: str,
                cut: Optional[List[int]] = None) -> List[str]:
    """Clips -> texts, in the same order. variable=True keeps each clip's real length.

    Clips of equal length go through the model together, up to 16 minutes of audio at a time.
    Give a list as `cut` to switch the loop guard on: it collects which clips were cut.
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
            size = min(64, max(1, 32 * N_SAMPLES // samples))
            for k in range(0, len(members), size):
                part = members[k : k + size]
                mel = torch.stack([log_mel_spectrogram(pad_or_trim(audios[i], samples), n_mels=model.dims.n_mels)
                                   for i in part])
                for i, tokens in zip(part, greedy_decode_batch(model, mel.to(device), tok, max_new_tokens=max_new)):
                    kept = tokens if cut is None else cut_if_stuck(tokens, tok)
                    if len(kept) < len(tokens):
                        cut.append(i)
                    texts[i] = tok.decode(kept).strip()
    finally:
        model.encoder.variable_length = False
    return texts


def read_in_pieces(model, tok, audios: List[np.ndarray], device: str, **guard) -> List[str]:
    """Long clips -> texts, read as separate 30 s pieces (the last one padded) and joined."""
    pieces = [[a[k : k + N_SAMPLES] for k in range(0, len(a), N_SAMPLES)] for a in audios]
    texts = iter(decode_many(model, tok, [p for clip in pieces for p in clip], False, device, **guard))
    return [" ".join(next(texts) for _ in clip) for clip in pieces]


def openai_twin(model):
    """The same weights in OpenAI's own model. None with rotary positions, which it does not have.

    Layers we added read the encoder's output but never change the text, so they are left out.
    """
    if model.arch.positions != "abs":
        return None
    from whisper.model import ModelDimensions, Whisper
    added = tuple(f"{name}." for name in ADDED_LAYERS)
    twin = Whisper(ModelDimensions(**asdict(model.dims)))
    twin.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith(added)})
    return twin.to(next(model.parameters()).device).eval()


def openai_long(reference, audio: np.ndarray, retry: bool = False) -> str:
    """OpenAI's own way to read long audio: a 30 s window that moves along (greedy, no retries).

    retry=True: with OpenAI's normal retries, which make random choices. The seed
    is set for every clip, so the same audio gives the same text.
    """
    fp16 = next(reference.parameters()).device.type == "cuda"
    if retry:
        torch.manual_seed(0)
    return reference.transcribe(audio, language="en", condition_on_previous_text=False, fp16=fp16,
                                temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0) if retry else 0.0)["text"]


def openai_normalizer() -> Callable[[str], str]:
    from whisper.normalizers import EnglishTextNormalizer
    return EnglishTextNormalizer()


def word_error_rate(pairs: List[List[str]], normalizer: Callable[[str], str]) -> float:
    """WER over all [reference, transcript] pairs together, not the mean over clips."""
    return 100.0 * jiwer.wer([normalizer(r) for r, _ in pairs], [normalizer(h) for _, h in pairs])


def evaluate_model(model, tok, conds, lengths, short_variable: bool, device: str, reference=None,
                   is_baseline: bool = False, cuts: Optional[Dict[str, int]] = None):
    """-> ({row: transcripts as [reference, transcript] pairs}, seconds per minute of audio).

    `reference` is the same weights in OpenAI's own model, for the rows that use its long method.
    Give a dict as `cuts` to switch the loop guard on: it gets the number of cut texts of our own rows.
    """
    texts, speed = {}, None

    def add(name, transcribe, items):
        t0, cut = time.time(), []
        written = transcribe([audio for audio, _ in items], **({} if cuts is None else {"cut": cut}))
        if cuts is not None:
            cuts[name] = len(cut)
        seconds = sum(len(audio) for audio, _ in items) / SAMPLE_RATE
        texts[name] = [[text, w] for (_, text), w in zip(items, written)]
        return (time.time() - t0) / (seconds / 60.0)

    def ours(variable):
        return lambda audios, **guard: decode_many(model, tok, audios, variable, device, **guard)

    long_rows = {"long ~45s": conds["long ~45s"], **lengths}
    for name in CONDITIONS:
        if conds[name]:
            took = add(name, ours(name == "long ~45s" or short_variable), conds[name])
            if name == "long ~45s":  # all of different length, so decoded one by one, like one video
                speed = round(took, 2)
    for name, items in lengths.items():
        if len(items[0][0]) < N_SAMPLES:
            add(f"{name}, padded to 30s", ours(False), items)
        add(name, ours(True), items)
    if is_baseline and conds["long ~45s"]:
        add("long ~45s, 30s window", ours(False), conds["long ~45s"])
    for name, items in long_rows.items():
        if items and len(items[0][0]) > N_SAMPLES:
            add(f"{name}, in 30s pieces",
                lambda audios, **guard: read_in_pieces(model, tok, audios, device, **guard), items)
    if reference is not None:
        def openai(audios, cut=None):  # never cuts: OpenAI's own retries instead
            return [openai_long(reference, a, **({} if cut is None else {"retry": True})) for a in audios]

        for name, items in long_rows.items():
            if items and len(items[0][0]) > N_SAMPLES:
                add(f"{name}, OpenAI long method", openai, items)
                if cuts is not None:
                    del cuts[f"{name}, OpenAI long method"]
    return texts, speed


def format_table(results: Dict[str, dict], title: str) -> str:
    names = list(results)
    rows = list(dict.fromkeys(r for res in results.values() for r in res))
    w0 = max(len(r) for r in rows + [title]) + 2
    cw = [max(len(n), 8) + 2 for n in names]
    lines = [title.ljust(w0) + "".join(n.rjust(c) for n, c in zip(names, cw))]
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
    p.add_argument("--loop-guard", action="store_true",
                   help="cut a text that got stuck repeating itself, for every model; "
                        "OpenAI's long method uses its own random retries instead")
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
    transcripts, speeds, cuts = {}, {}, {}
    for label, path in [("baseline", a.base)] + [(Path(c).parent.name or Path(c).stem, c) for c in a.checkpoint]:
        while label in transcripts:
            label += "'"
        model = load_whisper(path, device=device)
        model.encoder.use_fast_attention()  # same output, faster on long clips
        print(f"evaluating {label} ...", flush=True)
        if a.loop_guard:
            cuts[label] = {}
        transcripts[label], speeds[label] = evaluate_model(model, tok, conds, lengths, a.short_mode == "variable",
                                                           device, openai_twin(model), is_baseline=label == "baseline",
                                                           cuts=cuts.get(label))
    results = {}
    for title, normalizer in (("WER, our normaliser", normalize), ("WER, OpenAI normaliser", openai_normalizer())):
        results[title] = {label: {row: round(word_error_rate(pairs, normalizer), 2) for row, pairs in rows.items()}
                          for label, rows in transcripts.items()}
        print(format_table(results[title], title + " (lower is better)"), end="\n\n")
    if cuts:
        print(format_table(cuts, "Texts cut by the loop guard"), end="\n\n")
    print(format_table({k: {"seconds per minute of audio": v} for k, v in speeds.items()}, "Speed"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, "seconds_per_minute": speeds, "cut_texts": cuts,
                               "args": vars(a), "n": n, "device": device}, indent=2))
    texts = out.with_suffix(".texts.json")
    texts.write_text(json.dumps(transcripts, indent=1), encoding="utf-8")
    print(f"wrote {out} and {texts}")
    return results


if __name__ == "__main__":
    main()
