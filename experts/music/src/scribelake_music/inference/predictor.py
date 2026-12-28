"""Run the detector over a file of any length.

    predictor = MusicSpeechPredictor("runs/ft2/best.pt")   # loads the model once
    predictor.predict("clip.wav")                          # then as often as you like

or, for one call that remembers the model for the next one:

    predict_audio("clip.wav", checkpoint="runs/ft2/best.pt")

This finds out WHEN music and speech are playing. It does not know which song it
is or who owns it.
"""

from __future__ import annotations

import itertools
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional, Union

import numpy as np
import torch

from ..model.cnn14 import DOWNSAMPLE
from ..model.mel import HOP_LENGTH, SAMPLE_RATE
from .audio_preprocessor import STEPS, WINDOW, load_32k, windows
from .model_loader import OUTPUTS, find_checkpoint, load_model
from .postprocessor import MIN_DURATION, Decisions, to_result


@contextmanager
def _exact_convolutions() -> Iterator[None]:
    """Full float32 precision on the GPU, then PyTorch's setting as it was before.

    By default PyTorch rounds convolutions on newer GPUs (TF32). That moves a score by
    up to 0.08, depending on the batch size. Without it, all batch sizes and the CPU
    agree to 0.00001.
    """
    before = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = before


class MusicSpeechPredictor:
    """The loaded model and its settings.

    checkpoint        best.pt; if left out, the path in SCRIBELAKE_MUSIC_CHECKPOINT
    device            "auto" (the GPU if there is one), "cpu", "cuda", "cuda:1", ...
    batch_size        10 s windows scored together. Changes speed and memory, not the answers
    music_threshold   } replace the thresholds stored in the checkpoint, which were
    speech_threshold  } chosen on validation
    min_duration      changes shorter than this many seconds are ignored; 0 = keep all
    """

    def __init__(self, checkpoint: Union[str, Path, None] = None, device: str = "auto", batch_size: int = 8,
                 music_threshold: Optional[float] = None, speech_threshold: Optional[float] = None,
                 min_duration: float = MIN_DURATION):
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        if not min_duration >= 0:
            raise ValueError(f"min_duration must be 0 or more, got {min_duration}")
        for threshold in (music_threshold, speech_threshold):
            if threshold is not None and not 0 <= threshold <= 1:
                raise ValueError(f"a threshold must be from 0 to 1, got {threshold}")
        loaded = load_model(checkpoint, device)
        self.model, self.device = loaded.model, loaded.device
        self.thresholds = tuple(stored if given is None else float(given) for stored, given
                                in zip(loaded.thresholds, (music_threshold, speech_threshold)))
        self.batch_size, self.min_duration = batch_size, min_duration

    def predict(self, audio_path: Union[str, Path], include_steps: bool = False) -> dict:
        """The segments of one file, ready for json.dumps. See to_result for the layout."""
        return to_result(self.decisions(audio_path), self.thresholds, self.min_duration, include_steps)

    def decisions(self, audio_path: Union[str, Path]) -> Decisions:
        """What the model says about every 320 ms, before thresholds and merging."""
        borders, probabilities = [np.zeros(1, int)], []
        stream = windows(load_32k(audio_path))
        while batch := list(itertools.islice(stream, self.batch_size)):
            for window, scores in zip(batch, self._score(np.stack([w.audio for w in batch]))):
                use, edges = window.decisions()
                borders.append(edges[1:])  # the first edge is where the previous window ended
                probabilities.append(scores[use])
        return Decisions(np.concatenate(borders) / SAMPLE_RATE, np.concatenate(probabilities))

    def _score(self, audio: np.ndarray) -> np.ndarray:
        """[n, 320000] -> probabilities [n, 31, 2]."""
        try:
            with torch.inference_mode(), torch.autocast(self.device.type, enabled=False), _exact_convolutions():
                frames = self.model(torch.from_numpy(audio).to(self.device))["framewise_output"].cpu().numpy()
        except torch.OutOfMemoryError as e:
            if len(audio) == 1:
                raise RuntimeError("the GPU has too little free memory for even one 10 s window. "
                                   "Close other programs that use it, or use device 'cpu'") from e
        else:
            return self._steps(frames)
        # Other programs use the GPU too, so what fits can change while we run.
        torch.cuda.empty_cache()
        half = len(audio) // 2
        return np.concatenate([self._score(audio[:half]), self._score(audio[half:])])

    @staticmethod
    def _steps(frames: np.ndarray) -> np.ndarray:
        """[n, 1001, 2] -> [n, 31, 2]. The model repeats each decision for 32 frames of 10 ms; we want it once."""
        if not np.isfinite(frames).all():
            raise RuntimeError("the model gave scores that are not numbers")
        steps = frames[:, :STEPS * DOWNSAMPLE:DOWNSAMPLE]
        if frames.shape[1:] != (WINDOW // HOP_LENGTH + 1, len(OUTPUTS)) \
                or not np.array_equal(np.repeat(steps, DOWNSAMPLE, axis=1), frames[:, :STEPS * DOWNSAMPLE]):
            raise RuntimeError(f"expected {STEPS} decisions of 320 ms per window, "
                               f"but the model's output {frames.shape} is laid out differently")
        return steps


@lru_cache(maxsize=1)
def _remembered(checkpoint: Path, device: str, options: tuple) -> MusicSpeechPredictor:
    return MusicSpeechPredictor(checkpoint, device, **dict(options))


def predict_audio(audio_path: Union[str, Path], checkpoint: Union[str, Path, None] = None,
                  device: str = "auto", include_steps: bool = False, **options) -> dict:
    """The segments of one file. The model stays in memory for the next call with the same settings.

    options: batch_size, music_threshold, speech_threshold, min_duration (see MusicSpeechPredictor).
    """
    predictor = _remembered(find_checkpoint(checkpoint), device, tuple(sorted(options.items())))
    return predictor.predict(audio_path, include_steps)
