"""Step 4: the whole road from a video file to model-ready mouth pictures.

    track = video_to_mouths("talk.mp4")
    track.mouths          # [T, 1, 88, 88] float32, what the lip model eats
    track.times           # [T] seconds, when each mouth picture was shown
    track.face_present    # [T] True where MediaPipe really saw a face
    segments_without_face(track, min_duration_s=1.0)   # [(start, end), ...]

How it runs, simply:
  pass 1: decode frames (video.py) and find the 4 face points in each (face.py);
          full-range model first, short-range model only if no frame had a face.
  pass 2: fill gaps, smooth, straighten and cut each mouth (mouth.py), then turn
          the 96 x 96 colour crops into 88 x 88 normalised grey (mouth.py).
Short videos keep their frames in memory between the passes; long ones are
simply decoded a second time, so memory stays small.

Like the reference, frames where no face was found still get a mouth picture
(made from filled-in points), so `mouths` has one picture per frame.  Use
`face_present` / `segments_without_face` to know which ones to distrust.

Two opt-in options for real (YouTube-like) videos, both OFF by default:
  track="main"      follow one person instead of the reference's per-frame pick
                    (tracks.py); frames where that person is not seen = no face.
  scene_cuts=True   find shot changes (scenes.py) and never fill gaps or smooth
                    across a cut; `cut_times` lists where new shots start.
  detector="small_faces"  find far (small) faces: crop-and-redetect around the
                    face and a tiled search (face.SmallFaceDetector, docs/FAR_FACES.md).

Unlike the reference (which raises an error), a video with no face at all gives
an EMPTY track (T = 0) and `segments_without_face` returns one span covering
the whole video, so the lips expert can write a `no_face` record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .face import DETECTORS, FULL_RANGE, SHORT_RANGE, FaceDetector, make_detector
from .mouth import CROP_SIZE, MODEL_CROP, crop_mouth, interpolate_landmarks, load_stable_reference, to_model_input
from .scenes import CutFinder, shots_from_cuts
from .tracks import main_person_landmarks
from .video import MODEL_FPS, VideoInfo, iter_frames, probe_video

TRACK_MODES = ("reference", "main")  # see video_to_mouths

# Keep decoded frames in memory between the two passes up to this size (bytes).
DEFAULT_CACHE_BYTES = 1_500_000_000


@dataclass
class MouthTrack:
    """Model-ready mouth pictures of one video, plus when they happen."""

    mouths: torch.Tensor  # [T, 1, 88, 88] float32 (T = 0 if no face anywhere)
    times: np.ndarray  # [T] float64 seconds, frame i at i / fps
    face_present: np.ndarray  # [T] bool, True where a face was really detected
    fps: float  # frames per second of the track (25)
    duration_s: float  # length of the decoded video in seconds (n_frames / fps)
    n_frames: int  # frames decoded from the video (also when T = 0)
    model_selection: int | None = None  # 1 = full range, 0 = short range, None = no face
    landmarks: np.ndarray | None = None  # [T, 4, 2] float64 points after gap filling
    raw_landmarks: list = field(default_factory=list)  # per frame [4, 2] int or None (before filling)
    crops: np.ndarray | None = None  # [T, 96, 96, 3] uint8 RGB, kept if keep_crops=True
    # --- our opt-in additions (defaults = reference behaviour) ---
    tracking: str = "reference"  # "reference" or "main" (which face rule was used)
    cut_times: list = field(default_factory=list)  # seconds where a new shot starts ([] if scene_cuts=False)
    track_ids: np.ndarray | None = None  # [T] int, main person's track id per frame, -1 = not seen (track="main" only)
    detector: str = "reference"  # "reference" (Auto-AVSR MediaPipe rule) or "small_faces"
    # [T] eye-to-eye distance in source-video pixels (from the filled points; NaN = no face).
    # A measure of DISTANCE: mouth width is roughly 0.8 x this.  Info only, changes nothing.
    eye_dist_px: np.ndarray | None = None


def _empty_track(n_frames: int, fps: float, raw: list, **extra) -> MouthTrack:
    return MouthTrack(
        mouths=torch.zeros((0, 1, MODEL_CROP, MODEL_CROP), dtype=torch.float32),
        times=np.zeros(0, dtype=np.float64),
        face_present=np.zeros(0, dtype=bool),
        fps=fps, duration_s=n_frames / fps, n_frames=n_frames,
        model_selection=None, landmarks=None, raw_landmarks=raw,
        crops=np.zeros((0, CROP_SIZE, CROP_SIZE, 3), np.uint8),
        **extra,
    )


def _detect_pass(path: Path, info: VideoInfo, fps: float, model_selection: int,
                 cache: list | None, cache_bytes: int, all_faces: bool = False,
                 cut_finder: CutFinder | None = None,
                 detector: str = "reference") -> tuple[list, list | None]:
    """Decode once and detect faces.  Fills `cache` with frames while it fits the budget.

    Per frame we keep the reference's one face ([4, 2] points or None), or, with
    `all_faces=True`, every face (list of tracks.Face).  `cut_finder`, if given,
    also looks at every frame to find scene cuts.
    """
    detections, used = [], 0
    # The reference detector is looked up here by name (tests replace it with a pretend one).
    with (FaceDetector(model_selection) if detector == "reference" else make_detector(detector)) as det:
        for frame in iter_frames(path, fps, info):
            detections.append(det.detect_all(frame) if all_faces else det(frame))
            if cut_finder is not None:
                cut_finder.add(frame)
            if cache is not None:
                used += frame.nbytes
                if used <= cache_bytes:
                    cache.append(frame)
                else:
                    cache = None  # too big: we will decode again in pass 2
    return detections, cache


def _nothing_found(detections: list, all_faces: bool) -> bool:
    return all((len(d) == 0) if all_faces else (d is None) for d in detections)


def video_to_mouths(path: str | Path, fps: float = MODEL_FPS, keep_crops: bool = False,
                    cache_bytes: int = DEFAULT_CACHE_BYTES, track: str = "reference",
                    scene_cuts: bool = False, detector: str = "reference") -> MouthTrack:
    """Turn a video file into model-ready mouth pictures (see module docstring).

    track="reference" (default): one face per frame chosen exactly like Auto-AVSR.
    track="main": follow one person (tracks.py); frames without them are "no face".
    scene_cuts=False (default): like the reference.  True: find shot changes
    (scenes.py) and fill gaps / smooth inside each shot only, never across a cut.
    detector="reference" (default): Auto-AVSR's MediaPipe rule.  "small_faces":
    our far-face detector (face.SmallFaceDetector); no short-range fallback.
    With all defaults the output is identical to the reference.

    Never raises just because there is no face.  Raises FileNotFoundError /
    RuntimeError if the file is missing or cannot be decoded, ValueError for a
    wrong `track` name.
    """
    if track not in TRACK_MODES:
        raise ValueError(f"track must be one of {TRACK_MODES}, got {track!r}")
    if detector not in DETECTORS:
        raise ValueError(f"detector must be one of {DETECTORS}, got {detector!r}")
    all_faces = track == "main"
    path = Path(path)
    info = probe_video(path)

    # Pass 1: find faces (reference rule: full range first, short range if none at all).
    cache: list | None = []
    cut_finder = CutFinder() if scene_cuts else None
    detections, cache = _detect_pass(path, info, fps, FULL_RANGE, cache, cache_bytes, all_faces, cut_finder,
                                     detector)
    model_selection = FULL_RANGE
    if detector == "reference" and detections and _nothing_found(detections, all_faces):
        model_selection = SHORT_RANGE
        if cache is not None:
            with FaceDetector(SHORT_RANGE) as det:
                detections = [det.detect_all(f) if all_faces else det(f) for f in cache]
        else:
            detections, _ = _detect_pass(path, info, fps, SHORT_RANGE, None, 0, all_faces)

    n_frames = len(detections)
    cut_frames = list(cut_finder.cuts) if cut_finder is not None else []
    shots = shots_from_cuts(cut_frames, n_frames)  # one shot = whole video without scene_cuts
    if all_faces:
        raw, track_ids = main_person_landmarks(detections, shots)
    else:
        raw, track_ids = detections, None
    extra = dict(tracking=track, cut_times=[c / fps for c in cut_frames], track_ids=track_ids, detector=detector)

    # Fill gaps inside each shot on its own.  With one shot this is exactly the reference.
    filled_shots = [(a, b, interpolate_landmarks(raw[a:b])) for a, b in shots]
    if all(filled is None for _, _, filled in filled_shots):  # no face in any frame (or no frames)
        return _empty_track(n_frames, float(fps), raw, **extra)
    shot_of_frame = np.zeros(n_frames, dtype=np.int64)
    for s, (a, b, _) in enumerate(filled_shots):
        shot_of_frame[a:b] = s

    # Pass 2: smooth, straighten, cut.
    stable_reference = load_stable_reference()
    frames = cache if cache is not None and len(cache) == n_frames else iter_frames(path, fps, info)
    crops = np.zeros((n_frames, CROP_SIZE, CROP_SIZE, 3), np.uint8)
    face_present = np.array([lm is not None for lm in raw], dtype=bool)
    for i, frame in enumerate(frames):
        if i >= n_frames:
            break
        start, _, filled = filled_shots[shot_of_frame[i]]
        if filled is None:  # a whole shot without the face: black picture, "no face"
            continue
        try:
            crop = crop_mouth(frame, filled, i - start, stable_reference)
        except OverflowError:
            # The reference drops the whole video here; we keep a black picture
            # and mark the frame as "no usable face" instead.
            crop, face_present[i] = None, False
        if crop is not None and crop.shape == crops.shape[1:]:
            crops[i] = crop
        else:
            face_present[i] = False

    # Points after filling; NaN for frames in a shot where the face was never seen.
    landmarks = np.full((n_frames, 4, 2), np.nan)
    for a, b, filled in filled_shots:
        if filled is not None:
            landmarks[a:b] = np.stack([np.asarray(lm, dtype=np.float64) for lm in filled])

    return MouthTrack(
        mouths=to_model_input(crops),
        times=np.arange(n_frames, dtype=np.float64) / fps,
        face_present=face_present,
        fps=float(fps), duration_s=n_frames / fps, n_frames=n_frames,
        model_selection=model_selection,
        landmarks=landmarks,
        raw_landmarks=raw,
        crops=crops if keep_crops else None,
        eye_dist_px=np.linalg.norm(landmarks[:, 0] - landmarks[:, 1], axis=1),
        **extra,
    )


def segments_without_face(track: MouthTrack, min_duration_s: float = 0.0) -> list[tuple[float, float]]:
    """Time spans (start_s, end_s) where no face was found, at least `min_duration_s` long.

    A frame i covers [i / fps, (i + 1) / fps).  For a video with no face at all
    this is one span (0, duration).  An empty video (0 frames) gives [].
    """
    if track.n_frames == 0:
        return []
    if track.mouths.shape[0] == 0:
        spans = [(0.0, track.duration_s)]
    else:
        spans = []
        missing = ~np.asarray(track.face_present, dtype=bool)
        i, n = 0, len(missing)
        while i < n:
            if missing[i]:
                j = i
                while j + 1 < n and missing[j + 1]:
                    j += 1
                spans.append((i / track.fps, (j + 1) / track.fps))
                i = j + 1
            else:
                i += 1
    return [(s, e) for s, e in spans if e - s >= min_duration_s - 1e-9]
