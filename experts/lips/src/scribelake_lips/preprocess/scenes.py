"""Find scene cuts (shot changes) in a video.  OUR addition, not in the reference.

Why: the reference fills frames without a face by drawing a line between the
face points before and after the gap, and smooths points over 13 frames.  If a
gap or the smoothing window crosses a cut, it mixes the face of shot A with the
face of shot B and the mouth crop lands on nothing.  So, when asked, we split
the video into shots and handle each shot on its own.

How a cut is found, simply:
- shrink each frame to a tiny 32 x 18 grey picture (this also removes noise
  and small movements);
- compare it with the tiny picture of the frame before: the average absolute
  difference of the pixels, on the 0..255 brightness scale;
- if that number is above CUT_THRESHOLD, a new shot starts at this frame.

This is the same idea as PySceneDetect's "content detector" (average pixel
change between frames, default threshold 27 on a 0..255 scale; we use grey
instead of colour).  Values measured on our three real NASA videos
(docs/REAL_VIDEO_CHECK.md): a talking head stays under 5, slow fades from black
stay under ~15, real hard cuts are mostly 40..120.  We picked 30 (OUR choice).

We first tried comparing brightness histograms instead, but fades from black
gave histogram jumps as big as real cuts (false cuts), so we switched.

Known limits: slow fades and cross-fades are not found as cuts (their frames
change a little at a time); a very fast camera move or a flash can give a
false cut (cheap: we only stop filling gaps there).
"""

from __future__ import annotations

import cv2
import numpy as np

THUMB_SIZE = (32, 18)  # our choice: width x height of the tiny grey picture (16:9)
CUT_THRESHOLD = 30.0  # our choice (see module docstring): average pixel change, 0..255
MIN_SHOT_FRAMES = 5  # our choice: a new cut within 5 frames (0.2 s) of the last is ignored (flashes)


def tiny_grey(frame: np.ndarray) -> np.ndarray:
    """[H, W, 3] uint8 RGB frame -> [18, 32] float32 grey thumbnail (area averaging)."""
    grey = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY)
    return cv2.resize(grey, THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)


def frame_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Average absolute difference of two thumbnails (0 = same, 255 = black vs white)."""
    return float(np.abs(a - b).mean())


class CutFinder:
    """Feed frames one by one; collects the frame indices where a new shot starts.

        finder = CutFinder()
        for frame in frames:
            finder.add(frame)
        finder.cuts   # e.g. [125, 300]: frame 125 is the first frame of shot 2
    """

    def __init__(self, threshold: float = CUT_THRESHOLD, min_shot_frames: int = MIN_SHOT_FRAMES):
        self.threshold = threshold
        self.min_shot_frames = min_shot_frames
        self.cuts: list[int] = []
        self.differences: list[float] = []  # change from the previous frame (frame 0: 0.0)
        self._previous: np.ndarray | None = None
        self._index = 0

    def add(self, frame: np.ndarray) -> None:
        thumb = tiny_grey(frame)
        diff = 0.0 if self._previous is None else frame_difference(self._previous, thumb)
        self.differences.append(diff)
        last_start = self.cuts[-1] if self.cuts else 0
        if diff > self.threshold and self._index - last_start >= self.min_shot_frames:
            self.cuts.append(self._index)
        self._previous = thumb
        self._index += 1


def find_cuts(frames, threshold: float = CUT_THRESHOLD) -> list[int]:
    """Frame indices where a new shot starts (never 0).  `frames`: any iterable of RGB frames."""
    finder = CutFinder(threshold)
    for frame in frames:
        finder.add(frame)
    return finder.cuts


def shots_from_cuts(cuts: list[int], n_frames: int) -> list[tuple[int, int]]:
    """Turn cut indices into shots [(start, stop), ...] (stop not included) covering all frames."""
    edges = [0] + [c for c in cuts if 0 < c < n_frames] + [n_frames]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]
