"""Word-level timestamps from cross-attention + Dynamic Time Warping (DTW).

Whisper itself only writes segment-level timestamps. A word's time can still be
recovered, because the decoder's cross-attention shows where in the audio each
text token "listened". OpenAI found a few "alignment heads" (specific
layer/head pairs) whose attention tracks audio position closely. The recipe:

1. Run the decoder once over the known text and keep the cross-attention of
   every block.
2. Keep only the alignment heads; softmax over the audio axis, normalise each
   audio frame across tokens, smooth along time with a median filter, and
   average the heads -> a [tokens x audio frames] "where did token i listen"
   matrix.
3. DTW finds the best monotone path (never goes back in time) through that
   matrix. Where the path steps to the next token is that token's start time.
   One encoder frame is 20 ms (hop 160 samples at 16 kHz, times 2 for the
   encoder's stride).
4. Tokens are grouped into words (a token starting with a space starts a new
   word) and each word gets start/end times.

The alignment-head table and the algorithm are OpenAI's (MIT licence,
https://github.com/openai/whisper, whisper/__init__.py and whisper/timing.py);
this is our own reimplementation.
"""

from __future__ import annotations

import base64
import gzip
import string
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .mel import HOP_LENGTH, SAMPLE_RATE

# One encoder frame (after the encoder's stride-2 conv) lasts this many seconds.
SECONDS_PER_FRAME = HOP_LENGTH / SAMPLE_RATE * 2  # 0.02 s


def alignment_heads(dump: bytes, n_layers: int, n_heads: int) -> np.ndarray:
    """Decode OpenAI's compact alignment-head dump into a bool [layers, heads] mask.

    The dump is a boolean array, gzip-compressed, then base85 text-encoded.
    """
    flat = np.frombuffer(gzip.decompress(base64.b85decode(dump)), dtype=bool).copy()
    return flat.reshape(n_layers, n_heads)


# Source: OpenAI Whisper, whisper/__init__.py `_ALIGNMENT_HEADS["base.en"]` (MIT licence).
_BASE_EN_DUMP = b"ABzY8;40c<0{>%RzzG;p*o+Vo09|#PsxSZm00"
ALIGNMENT_HEADS_BASE_EN = alignment_heads(_BASE_EN_DUMP, 6, 8)


def median_filter(x, width: int):
    """Median over a sliding window of `width` (odd) along the last axis.

    Edges are handled by reflecting the signal, so the output has the same
    length. It removes single-frame spikes in the attention without blurring
    sharp edges the way an average would.
    """
    assert width > 0 and width % 2 == 1, "width must be odd"
    x = torch.as_tensor(x)
    pad = width // 2
    if x.shape[-1] <= pad:
        return x
    shape = x.shape
    flat = x.reshape(1, -1, shape[-1])  # reflect padding wants a 3-D input
    flat = F.pad(flat, (pad, pad), mode="reflect")
    out = flat.unfold(-1, width, 1).sort()[0][..., pad]
    return out.reshape(shape)


def dtw(cost) -> tuple[np.ndarray, np.ndarray]:
    """Dynamic Time Warping: cheapest monotone path through a [N x M] cost matrix.

    The path starts at (0, 0), ends at (N-1, M-1) and each step moves down
    (next text token), right (next audio frame) or diagonally. The total cost
    is minimised. Returns (text_indices, time_indices) along the path.

    To be fast without loops over every cell, cells on the same anti-diagonal
    (i + j constant) don't depend on each other, so each diagonal is computed
    at once. Tie-breaking and float32 accumulation mirror OpenAI's version so
    paths are identical.
    """
    x = np.asarray(cost, dtype=np.float64)
    N, M = x.shape
    total = np.full((N + 1, M + 1), np.inf, dtype=np.float32)
    trace = np.full((N + 1, M + 1), -1, dtype=np.int8)
    total[0, 0] = 0
    for d in range(2, N + M + 1):
        i = np.arange(max(1, d - M), min(N, d - 1) + 1)
        j = d - i
        c0, c1, c2 = total[i - 1, j - 1], total[i - 1, j], total[i, j - 1]
        t = np.where((c0 < c1) & (c0 < c2), 0, np.where((c1 < c0) & (c1 < c2), 1, 2))
        best = np.where(t == 0, c0, np.where(t == 1, c1, c2))
        total[i, j] = (x[i - 1, j - 1] + best).astype(np.float32)
        trace[i, j] = t

    # Walk back from the end; the borders force straight moves to the origin.
    trace[0, :] = 2
    trace[:, 0] = 1
    i, j = N, M
    path = []
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        if trace[i, j] == 0:
            i, j = i - 1, j - 1
        elif trace[i, j] == 1:
            i -= 1
        else:
            j -= 1
    path = np.array(path[::-1]).T
    return path[0], path[1]


@dataclass
class WordTiming:
    """One word with its start/end (seconds), its tokens and mean token probability."""

    word: str
    tokens: list[int]
    start: float
    end: float
    probability: float


def split_into_words(tokenizer, tokens: list[int]) -> tuple[list[str], list[list[int]]]:
    """Group tokens into words (English-only model).

    First, tokens are joined until they decode to valid text (a character can
    span several byte-level tokens). Then a piece that starts with a space,
    is punctuation, is a special token, or is the very first piece starts a
    new word; everything else (e.g. "ing") is glued to the previous word.
    """
    # Step 1: pieces that are complete unicode strings.
    pieces: list[str] = []
    piece_tokens: list[list[int]] = []
    full = tokenizer.decode_with_timestamps(tokens)
    current: list[int] = []
    offset = 0
    bad = "\ufffd"
    for tok in tokens:
        current.append(tok)
        text = tokenizer.decode_with_timestamps(current)
        if bad not in text or full[offset + text.index(bad)] == bad:
            pieces.append(text)
            piece_tokens.append(current)
            current = []
            offset += len(text)

    # Step 2: pieces -> words.
    words: list[str] = []
    word_tokens: list[list[int]] = []
    for text, toks in zip(pieces, piece_tokens):
        special = toks[0] >= tokenizer.eot
        if special or text.startswith(" ") or text.strip() in string.punctuation or not words:
            words.append(text)
            word_tokens.append(list(toks))
        else:
            words[-1] += text
            word_tokens[-1].extend(toks)
    return words, word_tokens


_PREPEND = "\"'“¿([{-"
_APPEND = "\"'.。,，!！?？:：”)]}、"


def _merge_punctuation(items: list[WordTiming]) -> list[WordTiming]:
    """Glue punctuation onto neighbours: opening marks forward, closing marks back.

    Like OpenAI, the times are kept from the real word, so a trailing "." (which
    soaks up the pause after a sentence) does not stretch the word's end.
    """
    # Opening punctuation (e.g. a quote) joins the word that follows it.
    i, j = len(items) - 2, len(items) - 1
    while i >= 0:
        prev, nxt = items[i], items[j]
        if prev.word.startswith(" ") and prev.word.strip() in _PREPEND:
            nxt.word = prev.word + nxt.word
            nxt.tokens = prev.tokens + nxt.tokens
            prev.word, prev.tokens = "", []
        else:
            j = i
        i -= 1
    # Closing punctuation (e.g. "." or ",") joins the word before it.
    i, j = 0, 1
    while j < len(items):
        prev, nxt = items[i], items[j]
        if not prev.word.endswith(" ") and nxt.word in _APPEND:
            prev.word += nxt.word
            prev.tokens = prev.tokens + nxt.tokens
            nxt.word, nxt.tokens = "", []
        else:
            i = j
        j += 1
    return [w for w in items if w.word]


def word_timestamps(
    model,
    tokenizer,
    mel: torch.Tensor,
    text_tokens: list[int],
    num_frames: int,
    medfilt_width: int = 7,
    qk_scale: float = 1.0,
) -> list[WordTiming]:
    """Time every word of `text_tokens` against the audio `mel`.

    mel: [n_mels, 3000] (one padded 30 s window). text_tokens: the written
    tokens only (no start-of-transcript prefix, no end token). num_frames:
    number of real (unpadded) mel frames, so padding is ignored. The model and
    mel may be on the GPU, as long as both are on the same device.
    """
    if len(text_tokens) == 0:
        return []
    n_sot = len(tokenizer.sot_sequence)
    tokens = torch.tensor(
        [*tokenizer.sot_sequence, tokenizer.no_timestamps, *text_tokens, tokenizer.eot],
        device=mel.device,
    )

    # Hooks capture each cross-attention's pre-softmax scores [heads, tokens, 1500].
    qks: list = [None] * len(model.decoder.blocks)
    hooks = [
        block.cross_attn.register_forward_hook(
            lambda _m, _i, out, index=i: qks.__setitem__(index, out[1][0])
        )
        for i, block in enumerate(model.decoder.blocks)
    ]
    try:
        with torch.no_grad():
            logits = model(mel.unsqueeze(0), tokens.unsqueeze(0))[0]
    finally:
        for h in hooks:
            h.remove()

    # Probability the model gave each written token (a confidence per word).
    probs = logits[n_sot:, : tokenizer.eot].softmax(dim=-1).cpu()
    text_probs = probs[np.arange(len(text_tokens)), text_tokens].tolist()

    # [selected heads, tokens, frames]
    heads = ALIGNMENT_HEADS_BASE_EN
    weights = torch.stack([qks[l][h] for l, h in zip(*np.nonzero(heads))])
    weights = weights[:, :, : num_frames // 2]  # drop padded audio
    weights = (weights * qk_scale).softmax(dim=-1)
    std, mean = torch.std_mean(weights, dim=-2, keepdim=True, unbiased=False)
    weights = (weights - mean) / std
    weights = median_filter(weights, medfilt_width)
    matrix = weights.mean(dim=0)[n_sot:-1]  # rows = written tokens only

    text_idx, time_idx = dtw((-matrix).double().cpu().numpy())

    words, word_tokens = split_into_words(tokenizer, list(text_tokens) + [tokenizer.eot])
    if len(word_tokens) <= 1:
        return []
    bounds = np.pad(np.cumsum([len(t) for t in word_tokens[:-1]]), (1, 0))

    jumps = np.pad(np.diff(text_idx), (1, 0), constant_values=1).astype(bool)
    jump_times = time_idx[jumps] * SECONDS_PER_FRAME
    starts = jump_times[bounds[:-1]]
    ends = jump_times[bounds[1:]]
    timings = [
        WordTiming(w, t, float(s), float(e), float(np.mean(text_probs[a:b])))
        for w, t, s, e, a, b in zip(
            words, word_tokens, starts, ends, bounds[:-1], bounds[1:]
        )
    ]
    return _merge_punctuation(timings)
