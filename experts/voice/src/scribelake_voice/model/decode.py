"""Greedy decoding: from audio features to text, one token at a time.

The model never outputs a sentence in one go. Each decoder pass answers one
question: "given the audio and the tokens so far, how likely is each of the
51,864 pieces to come next?". Decoding is the loop around that question.

Greedy = always take the single most likely piece. It is the simplest strategy
(beam search keeps several candidates; sampling adds randomness). Greedy is
deterministic, which also makes it easy to check against OpenAI's output.
"""

from __future__ import annotations

import contextlib
from typing import List, Optional

import numpy as np
import torch
from torch import Tensor

from .heads import is_loop
from .kvcache import kv_cache_hooks
from .mel import N_SAMPLES, log_mel_spectrogram, pad_or_trim


def suppressed_tokens(tokenizer) -> List[int]:
    """Token ids the model must never write in a transcript.

    - non-speech symbols (music notes, brackets, ...) which the model otherwise
      sometimes emits for background sounds,
    - control tokens (start-of-transcript, task markers, ...) that only make sense
      at the beginning of the sequence.
    """
    ids = list(tokenizer.non_speech_tokens)
    for name in ("transcribe", "translate", "sot", "sot_prev", "sot_lm", "no_speech"):
        value = getattr(tokenizer, name, None)
        if value is not None:
            ids.append(value)
    return sorted(set(ids))


def cut_loop(tokens: List[int]) -> List[int]:
    """Stop where a phrase is written for the third time in a row, and keep it once.

    "to the west of the west of the west of ..." becomes "to the west of". A phrase can be
    one token or many. What the model wrote after it is dropped too.
    """
    for end in range(3, len(tokens) + 1):
        for size in range(1, end // 3 + 1):
            first, second = end - 3 * size, end - 2 * size
            if tokens[first:second] == tokens[second : end - size] == tokens[end - size : end]:
                return tokens[:second]
    return tokens


def cut_if_stuck(tokens: List[int], tokenizer) -> List[int]:
    """cut_loop, but only for a text that is_loop calls stuck: people do say "no, no, no"."""
    return cut_loop(tokens) if is_loop(tokenizer.decode(tokens)) else tokens


def greedy_decode(
    model,
    mel: Tensor,
    tokenizer,
    without_timestamps: bool = True,
    max_new_tokens: Optional[int] = None,
    use_cache: bool = True,
    allow_silence: bool = False,
    loop_guard: bool = False,
) -> List[int]:
    """Decode one 30 s log-mel [1, n_mels, 3000] into a list of token ids.

    Returns only the written tokens: the start sequence and the final
    end-of-text token are not included.

    With use_cache=True (default) the decoder keeps the keys/values of tokens
    already processed and is fed only the newest token each step; the output is
    identical to use_cache=False, just much faster.

    With allow_silence=True the model may end at the very first step, so audio
    without speech can give an empty text. OpenAI's rule (the default) forbids it.

    With loop_guard=True a text that got stuck repeating itself is cut (see cut_loop).
    Every other text stays exactly the same. OpenAI's program writes a stuck text again
    with random choices instead. On loud speech cutting was at least as good for all four
    models we tried, and the same audio always gives the same text.
    """
    return greedy_decode_batch(model, mel, tokenizer, without_timestamps, max_new_tokens, use_cache, allow_silence,
                               loop_guard)[0]


@torch.no_grad()
def greedy_decode_batch(
    model,
    mel: Tensor,
    tokenizer,
    without_timestamps: bool = True,
    max_new_tokens: Optional[int] = None,
    use_cache: bool = True,
    allow_silence: bool = False,
    loop_guard: bool = False,
) -> List[List[int]]:
    """greedy_decode for several clips of the same length at once: [batch, n_mels, frames].

    The clips do not influence each other. One step for 16 clips takes a GPU about
    as long as one step for 1 clip, so scoring many clips is much faster this way.
    """
    # 1. Listen once. The encoder output does not change while we write, so it
    #    is computed a single time and reused at every step.
    audio_features = model.encoder(mel)

    # 2. The decoder needs a starting prompt. For the English-only model that is
    #    <|startoftranscript|>, plus <|notimestamps|> if we do not want time tokens.
    prompt = list(
        tokenizer.sot_sequence_including_notimestamps
        if without_timestamps
        else tokenizer.sot_sequence
    )
    tokens = torch.tensor([prompt] * mel.shape[0], device=mel.device)
    sample_begin = len(prompt)

    # 3. Rules that forbid some tokens (see suppressed_tokens).
    banned = suppressed_tokens(tokenizer)
    # At the very first step the model must not end immediately or write only a space.
    end = [] if allow_silence else [tokenizer.eot]
    banned_first = torch.tensor(banned + tokenizer.encode(" ") + end, device=mel.device)
    banned = torch.tensor(banned, device=mel.device)

    # The decoder can look at 448 tokens; half of that is the budget for new text.
    limit = max_new_tokens or model.dims.n_text_ctx // 2
    finished = torch.zeros(mel.shape[0], dtype=torch.bool, device=mel.device)

    with contextlib.ExitStack() as stack:
        cache = stack.enter_context(kv_cache_hooks(model.decoder)) if use_cache else None
        for _ in range(limit):
            # 4. Ask the question: scores for every possible next piece.
            #    With the cache: first step feeds the whole prompt, later steps
            #    only the newest token (older keys/values are already stored).
            #    Without it the whole prefix is re-run each step.
            step_input = tokens[:, -1:] if (use_cache and tokens.shape[1] > sample_begin) else tokens
            logits = model.decoder(step_input, audio_features, kv_cache=cache)[:, -1]

            # 5. Apply the rules by making forbidden tokens impossible.
            first_step = tokens.shape[1] == sample_begin
            logits[:, banned_first if first_step else banned] = -np.inf

            # 6. Greedy choice: the highest score wins. A finished clip only gets
            #    more end tokens while it waits for the others.
            next_token = logits.argmax(dim=-1)
            next_token[finished] = tokenizer.eot
            tokens = torch.cat([tokens, next_token[:, None]], dim=-1)

            # 7. Stop when the model says every transcript is finished.
            finished |= next_token == tokenizer.eot
            if finished.all():
                break

    written = tokens[:, sample_begin:].tolist()
    written = [row[: row.index(tokenizer.eot)] if tokenizer.eot in row else row for row in written]
    if loop_guard:
        written = [cut_if_stuck(row, tokenizer) for row in written]
    return written


def transcribe_audio(model, tokenizer, audio: np.ndarray, variable_length: bool = False,
                     loop_guard: bool = False) -> str:
    """16 kHz mono waveform -> text.

    Default (baseline): pad or trim to exactly 30 s, so only the first 30 seconds
    are read. With variable_length=True the audio keeps its real length (shorter
    or longer than 30 s) and the encoder runs on exactly that many frames.
    loop_guard=True cuts a text that got stuck repeating itself (see greedy_decode).
    """
    if variable_length:
        mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels)
        previous = model.encoder.variable_length
        model.encoder.variable_length = True
        try:
            tokens = greedy_decode(model, mel[None], tokenizer, loop_guard=loop_guard)
        finally:
            model.encoder.variable_length = previous
    else:
        mel = log_mel_spectrogram(pad_or_trim(audio, N_SAMPLES), n_mels=model.dims.n_mels)
        tokens = greedy_decode(model, mel[None], tokenizer, loop_guard=loop_guard)
    return tokenizer.decode(tokens).strip()
