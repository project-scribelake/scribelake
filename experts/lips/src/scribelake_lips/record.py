"""Local copy of the shared output record from issue #1.

Copied from the voice expert (branch a1-voice-whisper-architecture-docs,
experts/voice/src/scribelake_voice/record.py); its voice-only `word_records`
is replaced by `lips_records` below.
Replace this with the import from the common package once #1 is merged.
Fields: video_id, start, end (seconds), modality, type, text_or_match,
confidence (0-1), model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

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




def lips_records(video_id: str, words, no_face, model: str) -> List[Record]:
    """Checked records for the lips expert, sorted by start time.

    words:   items with .text, .start, .end, .confidence (expert.Word), one per read word
             -> type "word", text_or_match = the word.
    no_face: [(start, end), ...] seconds where no face was seen
             -> type "no_face", text_or_match = "", confidence = 1.0 (see expert.py).
    """
    records = [Record(video_id, w.start, w.end, "lips", "word", w.text, float(w.confidence), model)
               for w in words]
    records += [Record(video_id, float(s), float(e), "lips", "no_face", "", 1.0, model)
                for s, e in no_face]
    records.sort(key=lambda r: (r.start, r.end))
    for r in records:
        r.validate()
    return records
