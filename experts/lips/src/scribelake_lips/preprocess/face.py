"""Step 2 of the lips pipeline: find the face in each frame and mark 4 points.

We copy the reference's MediaPipe option exactly
(auto_avsr/preparation/detectors/mediapipe/detector.py, commit 182b628):

- Model: MediaPipe "Face Detection" (BlazeFace), `mp.solutions.face_detection`,
  `min_detection_confidence=0.5`.  Two versions of it exist:
  full range (`model_selection=1`, faces up to ~5 m away) and short range
  (`model_selection=0`, faces within ~2 m).  (detector.py lines 14-15)
- The reference first runs the FULL-range model on every frame.  Only if it finds
  no face in ANY frame does it try the SHORT-range model.  (detector.py lines 17-22)
- From each found face it keeps 4 key points, MediaPipe `FaceKeyPoint` 0..3:
  0 = right eye, 1 = left eye, 2 = nose tip, 3 = mouth centre.  Each point is
  turned into whole pixels with Python `int()` (cuts off the decimals, does not
  round).  (detector.py lines 39-48)
- If MediaPipe finds several faces, the reference's loop ends up choosing the
  LAST face in MediaPipe's list (because `max_id, max_size = 0, 0` is reset
  inside the loop, line 33), unless that face's odd "size" number
  `(w - x) + (h - y)` is not positive, then face 0.  We copy this exactly so our
  crops match; it is a known weak spot for videos with several people.

A frame where no face is found gives `None`.

Our one change: if no frame has a face, the reference stops with an error
("Cannot detect any frames in the video").  We instead return all `None`, so
the pipeline can report a `no_face` span and carry on.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

MIN_DETECTION_CONFIDENCE = 0.5  # detector.py lines 14-15
FULL_RANGE = 1  # model_selection=1, tried first (detector.py line 18)
SHORT_RANGE = 0  # model_selection=0, fallback (detector.py line 20)
NUM_KEYPOINTS = 4  # right eye, left eye, nose tip, mouth centre (detector.py lines 39-48)


def _mediapipe_face_detection():
    try:
        import mediapipe as mp
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise RuntimeError("mediapipe is not installed in this environment") from e
    solutions = getattr(mp, "solutions", None)
    if solutions is None or not hasattr(solutions, "face_detection"):  # pragma: no cover
        raise RuntimeError(
            "this mediapipe version has no legacy `mp.solutions.face_detection`, "
            "which the reference uses; install a mediapipe 0.10.x that still has it"
        )
    return solutions.face_detection


class FaceDetector:
    """MediaPipe face detector that returns the reference's 4 points per frame.

    Use as a context manager, or call `close()` when done:

        with FaceDetector(FULL_RANGE) as det:
            points = det(frame)   # [4, 2] int array (x, y in pixels) or None
    """

    def __init__(self, model_selection: int = FULL_RANGE,
                 min_detection_confidence: float = MIN_DETECTION_CONFIDENCE):
        self._fd = _mediapipe_face_detection()
        self._detector = self._fd.FaceDetection(
            min_detection_confidence=min_detection_confidence, model_selection=model_selection
        )

    def __call__(self, frame: np.ndarray) -> np.ndarray | None:
        """frame: [H, W, 3] uint8 RGB.  Returns [4, 2] int64 (x, y) or None."""
        results = self._detector.process(np.ascontiguousarray(frame))
        if not results.detections:
            return None
        ih, iw = frame.shape[0], frame.shape[1]
        face_points = []
        max_id = 0
        for idx, detected_face in enumerate(results.detections):
            # Copied as-is from detector.py lines 29-49 (including the reset inside the loop).
            max_id, max_size = 0, 0
            box = detected_face.location_data.relative_bounding_box
            bbox = int(box.xmin * iw), int(box.ymin * ih), int(box.width * iw), int(box.height * ih)
            bbox_size = (bbox[2] - bbox[0]) + (bbox[3] - bbox[1])
            if bbox_size > max_size:
                max_id, max_size = idx, bbox_size
            kps = detected_face.location_data.relative_keypoints
            face_points.append([
                [int(kps[self._fd.FaceKeyPoint(k).value].x * iw),
                 int(kps[self._fd.FaceKeyPoint(k).value].y * ih)]
                for k in range(NUM_KEYPOINTS)
            ])
        return np.array(face_points[max_id])

    def detect_all(self, frame: np.ndarray) -> list:
        """ALL faces in the frame (our addition, for face tracking): a list of tracks.Face.

        Each face gets its pixel box (x, y, width, height), its 4 points made
        exactly like `__call__` makes them (Python int() of relative * size),
        and MediaPipe's confidence score.
        """
        from .tracks import Face  # local import: tracks.py does not need mediapipe

        results = self._detector.process(np.ascontiguousarray(frame))
        if not results.detections:
            return []
        ih, iw = frame.shape[0], frame.shape[1]
        faces = []
        for detected_face in results.detections:
            box = detected_face.location_data.relative_bounding_box
            kps = detected_face.location_data.relative_keypoints
            points = np.array([
                [int(kps[self._fd.FaceKeyPoint(k).value].x * iw),
                 int(kps[self._fd.FaceKeyPoint(k).value].y * ih)]
                for k in range(NUM_KEYPOINTS)
            ])
            faces.append(Face(
                box=np.array([box.xmin * iw, box.ymin * ih, box.width * iw, box.height * ih], dtype=np.float64),
                points=points,
                score=float(detected_face.score[0]) if detected_face.score else 1.0,
            ))
        return faces

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def detect_landmarks(frames: Iterable[np.ndarray], model_selection: int = FULL_RANGE) -> list[np.ndarray | None]:
    """Run one MediaPipe model on every frame; one entry per frame ([4, 2] or None)."""
    with FaceDetector(model_selection) as det:
        return [det(frame) for frame in frames]


def detect_video_landmarks(frames: Sequence[np.ndarray]) -> tuple[list[np.ndarray | None], int]:
    """The reference's whole-video rule: full range first, short range if nothing found.

    Returns (landmarks per frame, model_selection used).  Never raises for "no face".
    """
    landmarks = detect_landmarks(frames, FULL_RANGE)
    if all(lm is None for lm in landmarks):
        return detect_landmarks(frames, SHORT_RANGE), SHORT_RANGE
    return landmarks, FULL_RANGE
