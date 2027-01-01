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


DETECTORS = ("reference", "small_faces")


class SmallFaceDetector:
    """OUR OPT-IN detector for far (small) faces.  Same call interface as FaceDetector.

    Why: MediaPipe shrinks the WHOLE frame to its small network input (192 x 192
    for the full-range model), so a far face becomes a few pixels there and is
    lost; upscaling the whole frame does not help (it is shrunk back), lowering
    the confidence does not help either (measured, docs/FAR_FACES.md).  What
    helps is giving the network a CROP in which the face is big.

    Per frame (frames must be passed in video order; one detector per video):
      1. run the normal full-range model on the whole frame.  If it finds a face
         that is big enough on the network input (>= `min_net_px` wide), use it
         (the biggest face, not the reference's last-face pick);
      2. otherwise crop a square (`margin` x the face size) around the small face
         just found, or around the face of an earlier frame, enlarge it and
         detect again (better points, and finds faces the full frame missed);
      3. if there is still nothing, search the frame in overlapping tiles
         (at most every `search_every` frames while the face is lost).
    Points are made like the reference: Python int() of pixel positions.
    """

    NET_INPUT = 192  # full-range BlazeFace input size

    def __init__(self, min_net_px: float = 24.0, margin: float = 3.0, crop_side: int = 256,
                 search_every: int = 5, max_lost: int = 25,
                 min_detection_confidence: float = MIN_DETECTION_CONFIDENCE):
        self._fd = _mediapipe_face_detection()
        self._detector = self._fd.FaceDetection(
            min_detection_confidence=min_detection_confidence, model_selection=FULL_RANGE)
        self.min_net_px, self.margin, self.crop_side = min_net_px, margin, crop_side
        self.search_every, self.max_lost = search_every, max_lost
        self.reset()

    def reset(self) -> None:
        """Forget the last face (call between videos)."""
        self._last_box, self._lost, self._since_search = None, 0, 10 ** 9

    # -- raw detection on one picture: list of (points float [4,2], box [x,y,w,h], score)
    def _raw(self, img: np.ndarray, scale: float = 1.0, offset=(0.0, 0.0)) -> list:
        res = self._detector.process(np.ascontiguousarray(img))
        if not res.detections:
            return []
        ih, iw = img.shape[0], img.shape[1]
        ox, oy = offset
        out = []
        for det in res.detections:
            b = det.location_data.relative_bounding_box
            kps = det.location_data.relative_keypoints
            pts = np.array([[kps[self._fd.FaceKeyPoint(k).value].x * iw,
                             kps[self._fd.FaceKeyPoint(k).value].y * ih] for k in range(NUM_KEYPOINTS)])
            box = np.array([b.xmin * iw, b.ymin * ih, b.width * iw, b.height * ih])
            out.append((pts / scale + [ox, oy],
                        np.r_[box[:2] / scale + [ox, oy], box[2:] / scale],
                        float(det.score[0]) if det.score else 1.0))
        return out

    def _crop_detect(self, frame: np.ndarray, box: np.ndarray) -> list:
        import cv2

        h, w = frame.shape[:2]
        cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
        side = max(box[2], box[3]) * self.margin
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return []
        crop = frame[y0:y1, x0:x1]
        k = self.crop_side / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        return self._raw(crop, k, (x0, y0))

    def _tile_detect(self, frame: np.ndarray) -> list:
        import cv2

        h, w = frame.shape[:2]
        side = max(self.NET_INPUT, min(h, w) // 3)
        if side >= min(h, w):
            return []
        stride = side // 2
        xs = sorted(set(list(range(0, w - side, stride)) + [w - side]))
        ys = sorted(set(list(range(0, h - side, stride)) + [h - side]))
        found = []
        for y0 in ys:
            for x0 in xs:
                tile = frame[y0:y0 + side, x0:x0 + side]
                k = self.crop_side / side
                tile = cv2.resize(tile, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
                found += self._raw(tile, k, (x0, y0))
        return _merge(found)

    def _faces(self, frame: np.ndarray) -> list:
        """All faces for this frame (list of (pts, box, score)), updating the memory."""
        net_k = self.NET_INPUT / max(frame.shape[0], frame.shape[1])
        full = self._raw(frame)
        big = [f for f in full if f[1][2] * net_k >= self.min_net_px]
        faces = big
        if not faces:
            seed = max(full, key=lambda f: f[1][2] * f[1][3])[1] if full else self._last_box
            if seed is not None:
                faces = self._crop_detect(frame, seed)
            if not faces and self._since_search >= self.search_every:
                self._since_search = 0
                faces = self._tile_detect(frame)
            if not faces:
                faces = full
        self._since_search += 1
        if faces:
            self._last_box, self._lost = max(faces, key=lambda f: f[1][2] * f[1][3])[1], 0
        else:
            self._lost += 1
            if self._lost > self.max_lost:
                self._last_box = None
        return faces

    def __call__(self, frame: np.ndarray) -> np.ndarray | None:
        """frame: [H, W, 3] uint8 RGB.  Returns [4, 2] int64 (x, y) of the biggest face, or None."""
        faces = self._faces(frame)
        if not faces:
            return None
        pts = max(faces, key=lambda f: f[1][2] * f[1][3])[0]
        return np.array([[int(x), int(y)] for x, y in pts])

    def detect_all(self, frame: np.ndarray) -> list:
        """Like FaceDetector.detect_all (for track="main")."""
        from .tracks import Face

        return [Face(box=box.astype(np.float64), points=np.array([[int(x), int(y)] for x, y in pts]), score=s)
                for pts, box, s in self._faces(frame)]

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> "SmallFaceDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _merge(faces: list, iou_min: float = 0.3) -> list:
    """Drop duplicates from overlapping tiles: keep the higher score when boxes overlap."""
    from .tracks import iou

    kept = []
    for f in sorted(faces, key=lambda f: -f[2]):
        if all(iou(f[1], k[1]) < iou_min for k in kept):
            kept.append(f)
    return kept


def make_detector(detector: str = "reference", model_selection: int = FULL_RANGE):
    """'reference' -> FaceDetector(model_selection) (Auto-AVSR exactly); 'small_faces' -> SmallFaceDetector."""
    if detector == "reference":
        return FaceDetector(model_selection)
    if detector == "small_faces":
        return SmallFaceDetector()
    raise ValueError(f"detector must be one of {DETECTORS}, got {detector!r}")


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
