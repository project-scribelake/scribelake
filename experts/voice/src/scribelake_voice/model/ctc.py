"""CTC head: character scores for every 20 ms frame, and word times from them.

Whisper was never trained to say *when* a word is spoken. timing.py reads the
times off the decoder's attention, which is only a side effect of writing text.
CTC (connectionist temporal classification) trains the encoder for it directly:
for every frame, one linear layer (Whisper.ctc_head) scores 28 characters and
"blank" (nothing new here).

1. Training. The text says which characters come in which order, but not when.
   The CTC loss adds up the probability of every possible placement, so no
   reference times are needed.
2. Word times. Given the text, forced alignment finds the single most probable
   placement (Viterbi). Every character gets a run of frames, and a word's time
   follows from its first and last character.

How a word's start and end are defined:
  start = the first frame of its first character,
  end   = the end of the last frame of its last character.
CTC is "peaky": it often marks a character with one short spike and blanks
around it. A spike says that the letter was heard, not how long it lasted, so
ends come out too early. We keep the plain definition and do not stretch a word
to the next one, because then a pause would count as speech. What is constant in
this error can be measured on dev-clean and removed (train/evaluate_timing.py).
That does not repair every end: before a pause, words still end about 80 to 100 ms
early.

Limit: the head has no digits. A word with a digit ("20", "3rd") is timed by its
letters only, or by the gap between its neighbours if it has none, so its time is
unreliable. It gets probability 0. The words next to it can be off too, and keep their
normal probability: spell numbers out before relying on these times. Whisper writes
digits, LibriSpeech does not.

CTC heads and forced alignment are published methods (Graves et al., 2006). This
is our own small implementation, so that we do not depend on torchaudio.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .timing import SECONDS_PER_FRAME, WordTiming

CHARS = "abcdefghijklmnopqrstuvwxyz' "
BLANK = len(CHARS)  # 28, the last class
N_CLASSES = len(CHARS) + 1  # 29, the size of Whisper.ctc_head
SPACE = CHARS.index(" ")


def normalize_text(text: str) -> str:
    """Any text -> only the 28 characters: lowercase, no accents, single spaces.

    Everything else (punctuation, hyphens, digits) becomes a space.
    """
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z']", " ", text).split())


def text_to_ids(text: str) -> List[int]:
    """Text -> class numbers, e.g. "Hi, Al" -> h i space a l."""
    return [CHARS.index(c) for c in normalize_text(text)]


def frames_needed(ids: List[int]) -> int:
    """Fewest frames that can hold `ids`: one each, plus a blank inside every double letter."""
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))


def char_log_probs(ctc_head: nn.Linear, audio_features: Tensor) -> Tensor:
    """Encoder output [batch, frames, d] -> log-probabilities [batch, frames, 29].

    Always float32 and outside autocast, also for the head itself: the loss adds
    up thousands of small numbers, and half precision would round them away.
    """
    with torch.autocast(audio_features.device.type, enabled=False):
        return F.log_softmax(ctc_head(audio_features.float()), dim=-1)


def ctc_loss(log_probs: Tensor, texts: List[str]) -> Tensor:
    """CTC loss of char_log_probs output against one text per example. Always finite.

    Each example is divided by its number of characters, so long clips do not
    outweigh short ones. Two special cases:
      - Empty text means "nothing is said here": every frame should be blank. It
        is divided by its number of frames, because there are no characters.
      - A text that cannot fit into the frames has no valid placement (infinite
        loss). It is left out. If nothing is left the loss is 0, with zero gradients.
    """
    n_frames = log_probs.shape[1]
    ids = [text_to_ids(t) for t in texts]
    keep = [b for b, seq in enumerate(ids) if frames_needed(seq) <= n_frames]
    if not keep:
        return log_probs.sum() * 0.0
    device = log_probs.device
    lengths = torch.tensor([len(ids[b]) for b in keep], device=device)
    targets = torch.tensor([i for b in keep for i in ids[b]], dtype=torch.long, device=device)
    with torch.autocast(device.type, enabled=False):
        losses = F.ctc_loss(
            log_probs[keep].float().transpose(0, 1),  # [frames, batch, classes]
            targets,
            torch.full_like(lengths, n_frames),
            lengths,
            blank=BLANK,
            reduction="none",
        )
        return (losses / torch.where(lengths > 0, lengths, n_frames)).mean()


def forced_align(log_probs, ids: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Most probable placement of `ids` on the frames (Viterbi).

    log_probs: [frames, 29]. Returns (first, last): the first and last frame of
    every character. The frames in between belong to it, the others are blank.

    The states are the characters with a blank before, between and after them:
    _ h _ i _ . From one frame to the next the path stays, moves on by one state,
    or jumps over a blank. The jump is not allowed between two equal letters:
    without a blank between them, "ll" could not be told apart from one long "l".
    """
    x = log_probs.detach().cpu().numpy() if isinstance(log_probs, Tensor) else np.asarray(log_probs)
    ids = np.asarray(ids, dtype=np.int64)
    n_frames, n_states = len(x), 2 * len(ids) + 1
    if len(ids) == 0:
        return ids, ids
    if frames_needed(ids.tolist()) > n_frames:
        raise ValueError(f"the text needs {frames_needed(ids.tolist())} frames, but the audio has {n_frames}")

    states = np.full(n_states, BLANK)
    states[1::2] = ids
    emit = x[:, states].astype(np.float64)  # [frames, states]
    may_jump = np.zeros(n_states, dtype=bool)
    may_jump[3::2] = ids[1:] != ids[:-1]

    best = np.full(n_states, -np.inf)
    best[:2] = emit[0, :2]  # start in the first blank or on the first character
    back = np.zeros((n_frames, n_states), dtype=np.int8)  # how many states we moved on
    options = np.full((3, n_states), -np.inf)
    for t in range(1, n_frames):
        options[0] = best
        options[1, 1:] = best[:-1]
        options[2, 2:] = np.where(may_jump[2:], best[:-2], -np.inf)
        back[t] = options.argmax(axis=0)
        best = options.max(axis=0) + emit[t]

    # Walk back from the end: the last character or the blank after it.
    path = np.zeros(n_frames, dtype=np.int64)
    path[-1] = n_states - 1 if best[-1] >= best[-2] else n_states - 2
    for t in range(n_frames - 1, 0, -1):
        path[t - 1] = path[t] - back[t, path[t]]

    chars = 2 * np.arange(len(ids)) + 1  # path never goes back, so its states are sorted
    return np.searchsorted(path, chars, side="left"), np.searchsorted(path, chars, side="right") - 1


def align_words(log_probs, transcript: str) -> List[WordTiming]:
    """Time every word of `transcript` against frame log-probabilities [frames, 29].

    Returns one item per word, split at spaces and written as in the transcript.
    `tokens` holds the word's CTC classes (not Whisper tokens). `probability` is
    the mean over its characters of each one's best frame.

    A word with a digit gets probability 0: do not trust its time. A word with no
    letters at all ("42", "&") also gets 0, and the gap between its neighbours as time.
    """
    x = log_probs.detach().cpu().numpy() if isinstance(log_probs, Tensor) else np.asarray(log_probs)
    words = transcript.split()
    word_ids = [text_to_ids(w) for w in words]
    ids: List[int] = []
    begins = []
    for w in word_ids:
        if w and ids:
            ids.append(SPACE)
        begins.append(len(ids))
        ids.extend(w)
    first, last = forced_align(x, ids)

    timings, now = [], 0.0
    for word, w, a in zip(words, word_ids, begins):
        if not w:
            timings.append(WordTiming(word, [], now, now, 0.0))
            continue
        b = a + len(w)
        peaks = [x[first[k] : last[k] + 1, ids[k]].max() for k in range(a, b)]
        start, now = float(first[a] * SECONDS_PER_FRAME), float((last[b - 1] + 1) * SECONDS_PER_FRAME)
        probability = 0.0 if any(c.isnumeric() for c in word) else float(np.exp(peaks).mean())
        timings.append(WordTiming(word, w, start, now, probability))
    # A word with no letters ends where the next word starts.
    next_start = len(x) * SECONDS_PER_FRAME
    for t in reversed(timings):
        if not t.tokens:
            t.end = next_start
        else:
            next_start = t.start
    return timings


@torch.no_grad()
def ctc_word_timestamps(model, mel: Tensor, transcript: str, num_frames: int) -> List[WordTiming]:
    """Time every word of `transcript` against the audio `mel`, with the CTC head.

    The counterpart of timing.word_timestamps. mel: [n_mels, frames], on the same
    device as the model. num_frames: number of real (unpadded) mel frames.
    """
    if model.ctc_head is None:
        raise ValueError("this model has no CTC head (train it with --ctc-weight)")
    log_probs = char_log_probs(model.ctc_head, model.encoder(mel.unsqueeze(0)))[0]
    return align_words(log_probs[: num_frames // 2], transcript)
