"""Tests for the opt-in far-face detector (detector="small_faces").

- default stays the reference (make_detector, pipeline default, bad names rejected),
- SmallFaceDetector logic with a pretend MediaPipe: big face used as-is, small face
  refined by a crop, lost face found by the tiled search, memory forgotten after max_lost,
- duplicate removal across tiles,
- on a real GRID clip (if present): a face shrunk to ~10 px mouth width is found by
  small_faces but not by the reference detector.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.preprocess import face  # noqa: E402
from scribelake_lips.preprocess import pipeline  # noqa: E402

GRID_CLIP = LIPS / "data" / "grid" / "s14" / "bbak5p.mpg"


def test_default_is_reference():
    import inspect

    assert inspect.signature(pipeline.video_to_mouths).parameters["detector"].default == "reference"
    assert pipeline.MouthTrack.__dataclass_fields__["detector"].default == "reference"
    assert face.DETECTORS == ("reference", "small_faces")


def test_bad_detector_name():
    with pytest.raises(ValueError):
        face.make_detector("retina")
    with pytest.raises(ValueError):
        pipeline.video_to_mouths(GRID_CLIP, detector="retina")


def _pretend(boxes_by_call):
    """A SmallFaceDetector whose _raw returns faces from a script, keyed by picture size."""
    det = face.SmallFaceDetector.__new__(face.SmallFaceDetector)
    det.min_net_px, det.margin, det.crop_side = 24.0, 3.0, 256
    det.search_every, det.max_lost = 5, 3
    det.reset()
    det.calls = []

    def raw(img, scale=1.0, offset=(0.0, 0.0)):
        kind = "full" if img.shape[:2] == (576, 720) else "zoom"
        det.calls.append(kind)
        out = []
        for x, y, w in boxes_by_call(kind, len(det.calls)):
            pts = np.array([[x + .3 * w, y + .35 * w], [x + .7 * w, y + .35 * w],
                            [x + .5 * w, y + .55 * w], [x + .5 * w, y + .8 * w]])
            out.append((pts / scale + offset, np.r_[np.array([x, y]) / scale + offset, [w / scale, w / scale]], .9))
        return out

    det._raw = raw
    return det


FRAME = np.zeros((576, 720, 3), np.uint8)


def test_big_face_used_directly():
    det = _pretend(lambda kind, n: [(100, 100, 150)] if kind == "full" else [])
    pts = det(FRAME)
    assert det.calls == ["full"]  # 150 px * 192/720 = 40 net px >= 24: no crop, no tiles
    assert pts.tolist() == [[145, 152], [205, 152], [175, 182], [175, 220]]


def test_small_face_refined_by_crop():
    # full frame: a 60 px face (16 net px, too small) -> crop around it is detected again
    det = _pretend(lambda kind, n: [(300, 200, 60)] if kind == "full" else [(90, 90, 80)])
    pts = det(FRAME)
    assert det.calls == ["full", "zoom"]
    assert pts is not None and det._last_box is not None


def test_lost_face_found_by_tiles_then_tracked():
    seen = {"tiles": 0}

    def script(kind, n):
        if kind == "full":
            return []
        seen["tiles"] += 1
        return [(100, 100, 40)] if seen["tiles"] == 1 else []

    det = _pretend(script)
    assert det(FRAME) is not None  # first frame: tiled search finds it
    assert det._last_box is not None
    n_before = len(det.calls)
    det(FRAME)  # second frame: full fails -> crop around last box (one zoom call), no tile search yet
    assert det.calls[n_before:] == ["full", "zoom"]


def test_memory_dropped_after_max_lost():
    det = _pretend(lambda kind, n: [])
    det._last_box = np.array([100.0, 100, 40, 40])
    det._since_search = 0
    for _ in range(det.max_lost + 1):
        assert det(FRAME) is None
    assert det._last_box is None


def test_merge_keeps_best_of_overlaps():
    a = (None, np.array([0, 0, 10, 10.0]), .5)
    b = (None, np.array([1, 1, 10, 10.0]), .9)
    c = (None, np.array([50, 50, 10, 10.0]), .7)
    kept = face._merge([a, b, c])
    assert [k[2] for k in kept] == [.9, .7]


@pytest.mark.skipif(not GRID_CLIP.exists(), reason="GRID clip not downloaded")
def test_far_grid_face_found_only_by_small_faces():
    cv2 = pytest.importorskip("cv2")
    cap = cv2.VideoCapture(str(GRID_CLIP))
    ok, bgr = cap.read()
    cap.release()
    assert ok
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = 10 / 76  # GRID s14 mouth ~76 px wide (0.8 x eye distance) -> ~10 px
    small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(img, 120)
    oy, ox = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
    with face.FaceDetector() as ref:
        assert ref(canvas) is None
    with face.SmallFaceDetector() as det:
        pts = det(canvas)
    assert pts is not None
    # the mouth point lands inside the small pasted picture
    assert ox <= pts[3][0] <= ox + small.shape[1] and oy <= pts[3][1] <= oy + small.shape[0]


@pytest.mark.skipif(not GRID_CLIP.exists(), reason="GRID clip not downloaded")
def test_eye_distance_reported():
    track = pipeline.video_to_mouths(GRID_CLIP)
    assert track.detector == "reference"
    assert track.eye_dist_px.shape == (track.n_frames,)
    assert 80 < float(np.nanmedian(track.eye_dist_px)) < 110  # GRID s14: ~95 px between the eyes
