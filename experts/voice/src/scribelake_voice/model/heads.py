"""Two small add-ons: what is playing, and how far each written word can be trusted.

Tag head: for every 20 ms of audio, is there speech, music or noise? The layer
itself is one linear layer inside the model (whisper.py, `tag_head`). This file
holds what surrounds it: the tag order, the labels and the loss. The three tags
are independent yes/no questions, because speech and music often play together.

Confidence head: for every word written, how likely is it to be right (0 to 1)?
It is a separate, tiny network that reads what Whisper already computed, so it
is trained afterwards with Whisper frozen, and it lives in its own small file.

Both ideas are published; this is our own implementation of them.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .mel import HOP_LENGTH
from .timing import SECONDS_PER_FRAME, WordTiming

# Order of the three outputs of tag_head. Saved models depend on it: never change it.
TAGS = ("speech", "music", "noise")

# One encoder frame (20 ms) is two spectrogram steps.
SAMPLES_PER_FRAME = 2 * HOP_LENGTH  # 320

# A stretch of audio: (first sample, sample after the last one).
Span = Tuple[int, int]


# --------------------------------------------------------------------------
# Tag head
# --------------------------------------------------------------------------
def span_labels(spans: Sequence[Span], n_frames: int) -> np.ndarray:
    """Time spans -> one True/False per 20 ms frame.

    Frame i stands for samples 320*i to 320*(i+1), the same rule word times use.
    A partly covered frame counts as on when at least half of it is covered, so a
    span keeps its length on average instead of always growing or shrinking.
    """
    covered = np.zeros(n_frames * SAMPLES_PER_FRAME, dtype=bool)
    for start, end in spans:
        covered[max(start, 0) : max(end, 0)] = True
    return covered.reshape(n_frames, SAMPLES_PER_FRAME).mean(axis=1) >= 0.5


def tag_labels(
    speech: Sequence[Sequence[Span]],
    music: Sequence[Sequence[Span]],
    noise: Sequence[Sequence[Span]],
    n_frames: int,
) -> Tensor:
    """Spans of every clip in a batch -> labels [batch, n_frames, 3], 0.0 or 1.0."""
    clips = [np.stack([span_labels(s, n_frames) for s in clip], axis=1) for clip in zip(speech, music, noise)]
    return torch.from_numpy(np.stack(clips)).float()


def tag_logits(model, audio_features: Tensor) -> Tensor:
    """Encoder output [batch, frames, d] -> raw tag scores [batch, frames, 3].

    Always in float32: with mixed precision on, the rounding of 16-bit numbers
    would blur scores that are close to certain.
    """
    if model.tag_head is None:
        raise ValueError("this model has no tag head")
    with torch.autocast(audio_features.device.type, enabled=False):
        return model.tag_head(audio_features.float())


def tag_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Binary cross-entropy, averaged over all frames and the three tags (float32)."""
    with torch.autocast(logits.device.type, enabled=False):
        return F.binary_cross_entropy_with_logits(logits.float(), labels.float())


def tag_probabilities(model, audio_features: Tensor) -> Tensor:
    """Encoder output -> probability of each tag [batch, frames, 3]."""
    return torch.sigmoid(tag_logits(model, audio_features))


def mean_tags(probabilities: Tensor, start: float, end: float) -> Tensor:
    """Average tags [3] during a word. start and end are in seconds, input is [frames, 3].

    Very short words can start and end on the same frame: then that one frame is used.
    """
    first = min(int(round(start / SECONDS_PER_FRAME)), len(probabilities) - 1)
    last = max(int(round(end / SECONDS_PER_FRAME)), first + 1)
    return probabilities[first:last].mean(dim=0)


# --------------------------------------------------------------------------
# Confidence head
# --------------------------------------------------------------------------
def log_odds(probability: Tensor) -> Tensor:
    """0..1 -> any number (the inverse of a sigmoid), so it can be scaled by a temperature.

    0 and 1 are pulled in a tiny bit, because their log-odds are infinite. In float64,
    so that words with almost the same high probability keep their order.
    """
    return torch.logit(probability.double(), eps=1e-8)


@torch.no_grad()
def word_inputs(
    model, tokenizer, audio_features: Tensor, words: List[WordTiming]
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """What the confidence head reads, one row per word of ONE clip.

    audio_features: encoder output [1, frames, d]. words: all words of the clip, as
    word_timestamps returns them (their tokens joined must be the whole transcript).

    Returns (state [words, d], probability [words], tags [words, 3] or None):
      state        the decoder's last hidden state, averaged over the word's tokens.
                   For each token we take the vector it was chosen from, which is
                   one position earlier than the token itself.
      probability  WordTiming.probability
      tags         average speech/music/noise during the word (None: no tag head)
    """
    if not words:
        raise ValueError("no words to describe")
    prompt = list(tokenizer.sot_sequence_including_notimestamps)
    tokens = torch.tensor([prompt + [t for w in words for t in w.tokens]], device=audio_features.device)
    last = len(model.decoder.blocks) - 1
    _, hidden = model.decoder(tokens, audio_features, return_layers=[last])
    states = model.decoder.ln(hidden[last])[0, len(prompt) - 1 : -1]
    state = torch.stack([s.mean(dim=0) for s in states.split([len(w.tokens) for w in words])])

    probability = torch.tensor([w.probability for w in words], device=state.device)
    tags = None
    if model.tag_head is not None:
        frames = tag_probabilities(model, audio_features)[0]
        tags = torch.stack([mean_tags(frames, w.start, w.end) for w in words])
    return state, probability, tags


def is_loop(text: str) -> bool:
    """Did the decoder get stuck repeating itself? OpenAI's own rule for this.

    Repeated text can be packed into far fewer bytes. 30 s of normal speech shrinks at
    most about 1.9 times, so anything that shrinks more than 2.4 times is a loop. The
    true text is not needed, so the same check works on real videos. Give it the text of
    about 30 s, never of a whole video: half an hour of normal speech also passes 2.4.
    """
    data = text.encode()
    return len(data) > 2.4 * len(zlib.compress(data))


class ConfidenceHead(nn.Module):
    """Two linear layers: is this written word right?

    Each group of inputs (see word_inputs) can be switched off, to measure what it
    adds. The raw score is divided by one number, the temperature, before the
    sigmoid. It is fitted last, on other data, so that "0.8" means right about 80%
    of the time. It cannot change which word is trusted more than another.

    start_from_probability=True: the raw score is scale x log-odds of the probability
    + shift + the two layers, and the layers start at zero. So the head starts as good
    as the probability alone and only has to learn what that misses. Without the
    probability as an input this does nothing.
    """

    def __init__(
        self,
        n_state: int = 512,
        hidden: int = 64,
        use_state: bool = True,
        use_probability: bool = True,
        use_tags: bool = True,
        start_from_probability: bool = False,
    ):
        super().__init__()
        self.settings = {"n_state": n_state, "hidden": hidden, "use_state": use_state,
                         "use_probability": use_probability, "use_tags": use_tags,
                         "start_from_probability": start_from_probability and use_probability}
        n_in = n_state * use_state + 1 * use_probability + len(TAGS) * use_tags
        if n_in == 0:
            raise ValueError("switch on at least one group of inputs")
        self.layers = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        # The inputs have very different sizes. Shifting and scaling each one to mean 0
        # and spread 1 (measured on the training words) lets all of them be heard.
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))
        self.register_buffer("temperature", torch.tensor(1.0))
        if self.settings["start_from_probability"]:
            nn.init.zeros_(self.layers[-1].weight)
            nn.init.zeros_(self.layers[-1].bias)
            self.register_buffer("scale", torch.tensor(1.0))
            self.register_buffer("shift", torch.tensor(0.0))

    def join(self, state: Tensor, probability: Tensor, tags: Optional[Tensor] = None) -> Tensor:
        """Put the switched-on inputs side by side: [words, n_in]."""
        parts = []
        if self.settings["use_state"]:
            parts.append(state.float())
        if self.settings["use_probability"]:
            parts.append(log_odds(probability).float()[:, None])
        if self.settings["use_tags"]:
            if tags is None:
                raise ValueError("this confidence head reads tags, but the model has no tag head")
            parts.append(tags.float())
        return torch.cat(parts, dim=1)

    def forward(self, joined: Tensor) -> Tensor:
        """Output of join -> raw scores [words], before temperature and sigmoid."""
        score = self.layers((joined - self.mean) / self.std)[:, 0]
        if self.settings["start_from_probability"]:
            column = self.settings["n_state"] * self.settings["use_state"]  # join puts the log-odds here
            score = score + self.scale * joined[:, column] + self.shift
        return score

    @torch.no_grad()
    def confidence(self, state: Tensor, probability: Tensor, tags: Optional[Tensor] = None) -> Tensor:
        """Output of word_inputs -> how likely each word is right, 0 to 1."""
        return torch.sigmoid(self(self.join(state, probability, tags)) / self.temperature)


def save_head(head: ConfidenceHead, path: str | Path, meta: Optional[dict] = None) -> None:
    """Write the head to its own small file (it is not part of the Whisper checkpoint)."""
    state = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"settings": head.settings, "state_dict": state, "meta": meta or {}}, path)


def load_head(path: str | Path, device: str = "cpu") -> Tuple[ConfidenceHead, dict]:
    """-> (head, the meta it was saved with)."""
    saved = torch.load(path, map_location=device, weights_only=True)
    head = ConfidenceHead(**saved["settings"])
    head.load_state_dict(saved["state_dict"], strict=True)
    return head.to(device).eval(), saved["meta"]
