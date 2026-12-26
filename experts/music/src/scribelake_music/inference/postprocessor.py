"""The model's decisions -> a list of segments with a start, an end and a condition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from ..model.mel import SAMPLE_RATE
from .model_loader import OUTPUTS

# Music and speech are two separate yes/no answers, so there are four conditions.
CONDITIONS = {(False, False): "neither", (True, False): "music_only",
              (False, True): "speech_only", (True, True): "music_and_speech"}
# Seconds. The training labels count a pause under 0.5 s as speech (train/mix.py),
# so the model was never asked to report shorter changes than this.
MIN_DURATION = 0.5


@dataclass(frozen=True)
class Decisions:
    """What the model said about one recording, before any threshold."""

    borders: np.ndarray  # [n + 1] seconds: decision i is about borders[i] to borders[i + 1]
    probabilities: np.ndarray  # float32 [n, 2]: music, speech


def runs(values: np.ndarray) -> List[Tuple[int, int]]:
    """(first, last + 1) of every stretch of equal rows."""
    rows = np.asarray(values).reshape(len(values), -1)
    changes = np.flatnonzero((rows[1:] != rows[:-1]).any(axis=1)) + 1
    edges = [0, *changes.tolist(), len(rows)]
    return list(zip(edges[:-1], edges[1:]))


def ignore_short(on: np.ndarray, borders: np.ndarray, min_duration: float) -> np.ndarray:
    """Fill gaps, then drop sounds, that are shorter than min_duration.

    What touches the start or the end of the recording stays: it was probably
    longer, and only the recording cut it off.
    """
    on = on.copy()
    for value in (False, True):
        for a, b in runs(on):
            if on[a] == value and 0 < a and b < len(on) and borders[b] - borders[a] < min_duration:
                on[a:b] = not value
    return on


def find_segments(decisions: Decisions, thresholds: Tuple[float, float],
                  min_duration: float = MIN_DURATION) -> List[dict]:
    """Segments that cover the whole recording, one after the other, without gaps.

    A segment's probabilities are the mean of the model's over its time.
    """
    borders, probabilities = decisions.borders, decisions.probabilities
    # float64: numpy would otherwise round the threshold to float32, and a score exactly on it could change sides
    on = np.stack([ignore_short(probabilities[:, k].astype(np.float64) >= thresholds[k], borders, min_duration)
                   for k in range(len(OUTPUTS))], axis=1)
    seconds = np.diff(borders)
    segments = []
    for a, b in runs(on):
        music, speech = np.average(probabilities[a:b], axis=0, weights=seconds[a:b])
        segments.append({"start_time": _time(borders[a]), "end_time": _time(borders[b]),
                         "music_probability": round(float(music), 4), "speech_probability": round(float(speech), 4),
                         "condition": CONDITIONS[bool(on[a, 0]), bool(on[a, 1])]})
    return segments


def _time(seconds: float) -> float:
    return round(float(seconds), 3)


def to_result(decisions: Decisions, thresholds: Tuple[float, float], min_duration: float = MIN_DURATION,
              include_steps: bool = False) -> dict:
    """The answer for one file, in plain values that json.dumps accepts.

    audio_duration  seconds
    sample_rate     what the model heard (32,000), not the rate of the file
    thresholds      what counted as music and as speech
    predictions     see find_segments
    steps           only if asked for: the model's own probability for every 320 ms
    """
    result = {"audio_duration": _time(decisions.borders[-1]), "sample_rate": SAMPLE_RATE,
              "thresholds": dict(zip(OUTPUTS, thresholds)),
              "predictions": find_segments(decisions, thresholds, min_duration)}
    if include_steps:
        result["steps"] = [{"start_time": _time(a), "end_time": _time(b), "music_probability": round(float(m), 4),
                            "speech_probability": round(float(s), 4)}
                           for a, b, (m, s) in zip(decisions.borders, decisions.borders[1:], decisions.probabilities)]
    return result
