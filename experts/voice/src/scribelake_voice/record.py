"""Local copy of the shared output record from issue #1.

Replace this with the import from the common package once #1 is merged.
Fields: video_id, start, end (seconds), modality, type, text_or_match,
confidence (0-1), model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

MODALITIES = ("voice", "lips", "music")


@dataclass(frozen=True)
class Record:
    video_id: str
    start: float
    end: float
    modality: str
    type: str
    text_or_match: str
    confidence: float
    model: str

    def validate(self) -> None:
        """Raise ValueError if the record breaks the shared format."""
        if not self.video_id:
            raise ValueError("video_id must not be empty")
        for name in ("start", "end", "confidence"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if self.start < 0:
            raise ValueError(f"start must be >= 0, got {self.start}")
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")
        if self.modality not in MODALITIES:
            raise ValueError(
                f"modality must be one of {MODALITIES}, got {self.modality!r}"
            )
        if not self.type:
            raise ValueError("type must not be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if not self.model:
            raise ValueError("model must not be empty")

    def to_dict(self) -> dict:
        return {
            "video_id": self.video_id,
            "start": self.start,
            "end": self.end,
            "modality": self.modality,
            "type": self.type,
            "text_or_match": self.text_or_match,
            "confidence": self.confidence,
            "model": self.model,
        }


def word_records(video_id: str, words, confidence, model: str) -> List[Record]:
    """One checked record per written word.

    words: output of word_timestamps. confidence: one number per word, in the same
    order, from ConfidenceHead.confidence (or WordTiming.probability without a head).

    Where the decoder got stuck repeating itself, the confidence becomes 0. The head
    never learned from such text, and a repeated word often looks very certain. We check
    30 s at a time, because the normal text of a whole video would also look repetitive.
    """
    from .model.heads import is_loop  # here, because the rest of this file needs no torch

    texts: Dict[int, str] = {}
    for w in words:
        texts[int(w.start // 30)] = texts.get(int(w.start // 30), "") + w.word
    stuck = {piece for piece, text in texts.items() if is_loop(text)}
    records = [Record(video_id, w.start, w.end, "voice", "word", w.word.strip(),
                      0.0 if int(w.start // 30) in stuck else float(c), model)
               for w, c in zip(words, confidence, strict=True)]
    for r in records:
        r.validate()
    return records
