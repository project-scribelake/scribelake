"""Step 3 of the lips pipeline: 4 face points per frame -> a small mouth picture.

Copied from the reference, auto_avsr/preparation/detectors/mediapipe/video_process.py
(commit 182b628), as used at inference in auto_avsr/tutorials/inference.ipynb
(`VideoProcess(convert_gray=False)`) and when the LRS3 training data was made
(auto_avsr/preparation/preprocess_lrs2lrs3.py line 97, `convert_gray=False`).

The steps, simply:
1. Fill gaps (`interpolate_landmarks`).  A frame where no face was found gets
   points drawn on a straight line between the nearest found frames before and
   after it.  Missing frames at the very start / end copy the first / last found
   frame.  (video_process.py lines 14-23 and 117-141)
2. Smooth (`smooth_landmarks`).  Each frame's points are averaged with up to 6
   frames before and 6 after (window_margin=12, halved), fewer near the ends, then
   shifted back so their centre is the frame's own centre.  This stops the crop
   from shaking.  (video_process.py lines 63, 87-108)
3. Straighten (`align_frame`).  A "similarity" transform (turn + scale + shift,
   no stretching) moves the 4 points as close as possible to the same 4 points of
   an average face (`20words_mean_face.npy`, 68 points): right eye = mean of points
   36-41, left eye = mean of 42-47, nose = mean of 31-35, mouth = mean of 48-67.
   Found with OpenCV `estimateAffinePartial2D(method=LMEDS)`, applied with
   `warpAffine` (bilinear, black border) into a 256 x 256 picture, in colour.
   (video_process.py lines 144-226)
4. Cut (`cut_patch`).  A 96 x 96 square centred on the moved mouth point.
   (video_process.py lines 38-55, 59-60, 109-114)
5. Model input (`to_model_input`).  The test-time transform of the model,
   auto_avsr/datamodule/transforms.py lines 100-105 (subset "test"): divide by 255, centre crop
   88 x 88, grey = 0.2989 R + 0.587 G + 0.114 B (torchvision), then
   (x - 0.421) / 0.165.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch

# --- constants copied from the reference (file: line) ---------------------------------
MEAN_FACE_PATH = Path(__file__).with_name("20words_mean_face.npy")  # copy of auto_avsr/preparation/detectors/mediapipe/20words_mean_face.npy (Apache-2.0)
CROP_SIZE = 96  # video_process.py lines 59-60: crop_width=96, crop_height=96
MOUTH_START_IDX, MOUTH_STOP_IDX = 3, 4  # video_process.py lines 61-62: points[3:4] = mouth centre
WINDOW_MARGIN = 12  # video_process.py line 63 (used as 12 // 2 = 6 frames each side)
CUT_THRESHOLD = 5  # video_process.py line 38: cut_patch(threshold=5)
TARGET_SIZE = (256, 256)  # video_process.py lines 150-151: target_size, reference_size
STABLE_POINTS = (0, 1, 2, 3)  # video_process.py line 152
MODEL_CROP = 88  # datamodule/transforms.py line 102: CenterCrop(88)
MEAN, STD = 0.421, 0.165  # datamodule/transforms.py line 104: Normalize(0.421, 0.165)
GRAY_WEIGHTS = (0.2989, 0.587, 0.114)  # torchvision rgb_to_grayscale (used by transforms.Grayscale, line 103)


def load_stable_reference(path: Path = MEAN_FACE_PATH) -> np.ndarray:
    """The 4 target points (right eye, left eye, nose tip, mouth centre) of the mean face.

    video_process.py lines 177-189 (`get_stable_reference`); reference_size equals
    target_size, so the final shift is 0.
    """
    reference = np.load(path)
    stable = np.vstack([
        np.mean(reference[36:42], axis=0),
        np.mean(reference[42:48], axis=0),
        np.mean(reference[31:36], axis=0),
        np.mean(reference[48:68], axis=0),
    ])
    stable[:, 0] -= (TARGET_SIZE[0] - TARGET_SIZE[0]) / 2.0
    stable[:, 1] -= (TARGET_SIZE[1] - TARGET_SIZE[1]) / 2.0
    return stable


def interpolate_landmarks(landmarks: Sequence[np.ndarray | None]) -> list[np.ndarray] | None:
    """Fill frames without a face (video_process.py lines 117-141).  None if no face at all."""
    landmarks = list(landmarks)  # the reference edits its list in place; we work on a copy
    valid = [i for i, lm in enumerate(landmarks) if lm is not None]
    if not valid:
        return None
    for k in range(1, len(valid)):
        start, stop = valid[k - 1], valid[k]
        if stop - start > 1:  # linear_interpolate, lines 14-23
            delta = landmarks[stop] - landmarks[start]
            for idx in range(1, stop - start):
                landmarks[start + idx] = landmarks[start] + idx / float(stop - start) * delta
    first, last = valid[0], valid[-1]
    landmarks[:first] = [landmarks[first]] * first
    landmarks[last:] = [landmarks[last]] * (len(landmarks) - last)
    return landmarks


def smooth_landmarks(landmarks: Sequence[np.ndarray], frame_idx: int) -> np.ndarray:
    """Average the points over a window around one frame (video_process.py lines 87-108)."""
    margin = min(WINDOW_MARGIN // 2, frame_idx, len(landmarks) - 1 - frame_idx)
    smoothed = np.mean([landmarks[x] for x in range(frame_idx - margin, frame_idx + margin + 1)], axis=0)
    smoothed += landmarks[frame_idx].mean(axis=0) - smoothed.mean(axis=0)
    return smoothed


def align_frame(frame: np.ndarray, landmarks: np.ndarray, stable_reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn/scale/shift the frame so the face matches the mean face (lines 144-226).

    Returns (256 x 256 picture, the 4 points moved the same way).
    """
    transform = cv2.estimateAffinePartial2D(
        np.vstack([landmarks[x] for x in STABLE_POINTS]), stable_reference, method=cv2.LMEDS
    )[0]
    warped = cv2.warpAffine(
        frame, transform, dsize=(TARGET_SIZE[0], TARGET_SIZE[1]),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    moved = np.matmul(landmarks, transform[:, :2].transpose()) + transform[:, 2].transpose()
    return warped, moved


def cut_patch(img: np.ndarray, landmarks: np.ndarray, height: int, width: int,
              threshold: int = CUT_THRESHOLD) -> np.ndarray:
    """Cut a (2*height) x (2*width) box around the points' centre (lines 38-55).

    Raises OverflowError, like the reference, if the centre is far off the middle.
    """
    center_x, center_y = np.mean(landmarks, axis=0)
    if abs(center_y - img.shape[0] / 2) > height + threshold:
        raise OverflowError("too much bias in height")
    if abs(center_x - img.shape[1] / 2) > width + threshold:
        raise OverflowError("too much bias in width")
    y_min = int(round(np.clip(center_y - height, 0, img.shape[0])))
    y_max = int(round(np.clip(center_y + height, 0, img.shape[0])))
    x_min = int(round(np.clip(center_x - width, 0, img.shape[1])))
    x_max = int(round(np.clip(center_x + width, 0, img.shape[1])))
    return np.copy(img[y_min:y_max, x_min:x_max])


def crop_mouth(frame: np.ndarray, landmarks_window: Sequence[np.ndarray], frame_idx: int,
               stable_reference: np.ndarray) -> np.ndarray:
    """Steps 2-4 for one frame: smooth, straighten, cut.  Returns [96, 96, 3] uint8 RGB."""
    smoothed = smooth_landmarks(landmarks_window, frame_idx)
    warped, moved = align_frame(frame, smoothed, stable_reference)
    return cut_patch(warped, moved[MOUTH_START_IDX:MOUTH_STOP_IDX], CROP_SIZE // 2, CROP_SIZE // 2)


def to_model_input(crops: np.ndarray) -> torch.Tensor:
    """[T, 96, 96, 3] uint8 RGB -> [T, 1, 88, 88] float32, exactly like VideoTransform("test").

    Same operations in the same order as auto_avsr/datamodule/transforms.py lines 100-105
    (x / 255, torchvision CenterCrop(88), Grayscale(), Normalize(0.421, 0.165)).
    """
    x = torch.from_numpy(np.ascontiguousarray(crops)).permute(0, 3, 1, 2)  # T x C x H x W
    x = x / 255.0
    h, w = x.shape[-2:]
    top = int(round((h - MODEL_CROP) / 2.0))  # torchvision center_crop rounding
    left = int(round((w - MODEL_CROP) / 2.0))
    x = x[..., top:top + MODEL_CROP, left:left + MODEL_CROP]
    r, g, b = x.unbind(dim=-3)
    gray = (GRAY_WEIGHTS[0] * r + GRAY_WEIGHTS[1] * g + GRAY_WEIGHTS[2] * b).to(x.dtype).unsqueeze(dim=-3)
    return ((gray - MEAN) / STD).contiguous()
