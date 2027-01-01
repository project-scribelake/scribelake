"""Tests for the stress-test damage tools (stress/damage.py, stress/metrics.py).

Most tests use synthetic frames and a hand-made geometry (no MediaPipe, no model).
The last test checks, on a real GRID clip, that the in-memory route gives exactly the
pipeline's mouths; it is skipped when the GRID data is missing.
"""

from pathlib import Path

import numpy as np
import pytest

from scribelake_lips.stress import damage as D

LIPS = Path(__file__).resolve().parents[1]
GRID_CLIP = LIPS / "data" / "grid" / "s14" / "bbad9n.mpg"


def fake_geometry(t=30, h=120, w=160, eye=50.0):
    """A face whose 4 points sit still in the middle of a 160 x 120 frame."""
    lm = np.array([[60.0, 40.0], [60.0 + eye, 40.0], [85.0, 60.0], [85.0, 80.0]])
    raw = [lm.astype(int) for _ in range(t)]
    return D.geometry_from_raw(raw, D.FULL_RANGE, (h, w))


def frames(t=30, h=120, w=160, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(t)]


def test_mean_face_ratio():
    assert D.ALIGNED_MOUTH_WIDTH == pytest.approx(45.03, abs=0.01)
    assert D.ALIGNED_EYE_DISTANCE == pytest.approx(54.29, abs=0.01)
    assert D.MOUTH_PER_EYE == pytest.approx(0.8293, abs=1e-4)


def test_geometry_mouth_width_follows_eye_distance():
    g = fake_geometry(eye=50.0)
    # mouth width = 45.03 px x scale of the mean-face -> frame similarity fit (LMEDS, 4 points).
    import cv2
    assert np.allclose(g.eye, 50.0)
    m = cv2.estimateAffinePartial2D(D.load_stable_reference(), g.landmarks[0], method=cv2.LMEDS)[0]
    scale = float(np.sqrt(abs(np.linalg.det(m[:, :2]))))
    assert g.median_width == pytest.approx(D.ALIGNED_MOUTH_WIDTH * scale, rel=1e-6)
    # shrinking the frame by half halves the mouth width and the eye distance
    h = D.map_geometry(g, 0.5, 0.5, 10, 10)
    assert h.median_width == pytest.approx(g.median_width / 2) and h.median_eye == pytest.approx(25.0)
    x0, y0, x1, y1 = g.box[0]
    assert x0 < 85 < x1 and y0 < 80 < y1  # the mouth point is inside the mouth box


def test_condition_names_unique_and_complete():
    names = [c.name for c in D.CONDITIONS]
    assert len(names) == len(set(names))
    for needed in ("clean", "distance_15px", "block_left_50", "blob_75", "window1s_100", "burst_30", "gap1s",
                   "combo_15px_block75", "h264_crf35", "jpeg_q10", "blur_0.1"):
        assert needed in names


@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75, 0.9])
def test_blob_covers_requested_share(fraction):
    assert D._blob_cover(D.blob_offset(fraction)) == pytest.approx(fraction, abs=0.02)


@pytest.mark.parametrize("side", ["left", "bottom"])
def test_block_visible_share(side):
    f = np.full((100, 100, 3), 200, np.uint8)
    out, visible = D.block(f, np.array([20.0, 30.0, 60.0, 50.0]), 0.5, side)
    assert visible == pytest.approx(0.5)
    covered = (out[30:50, 20:60] == D.BLOCK_COLOUR).all(axis=-1).mean()
    assert covered == pytest.approx(0.5)
    assert (out[:30] == 200).all()  # nothing outside the box changes


def test_shrink_maps_points():
    f = np.zeros((100, 200, 3), np.uint8)
    f[40:44, 100:104] = 255  # a bright dot at (101.5, 41.5)
    out, (sx, sy, ox, oy) = D.shrink_frames([f], 0.5)
    assert out[0].shape == f.shape
    ys, xs = np.nonzero(out[0][..., 0] > 100)
    assert xs.mean() == pytest.approx(101.5 * sx + ox, abs=1.0)
    assert ys.mean() == pytest.approx(41.5 * sy + oy, abs=1.0)


def test_drop_patterns():
    fr = frames(t=100)
    _, frozen = D.drop_frames(fr, 0.3, seed=1, pattern="random")
    assert not frozen[0] and 0.15 < frozen.mean() < 0.45
    out, frozen = D.drop_frames(fr, 0.3, seed=1, pattern="burst")
    assert frozen.sum() == 30  # 6 runs of 5
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, frozen.astype(int), 0])))[::2]
    assert set(runs.tolist()) == {5}
    assert all((out[i] is out[i - 1]) for i in np.flatnonzero(frozen))
    _, frozen = D.drop_frames(fr, None, seed=1, pattern="gap")
    assert frozen.sum() == 25 and frozen[50 - 12]


@pytest.mark.parametrize("name", [c.name for c in D.CONDITIONS if c.kind != "h264"])
def test_apply_condition_shapes(name):
    g = fake_geometry()
    fr = frames()
    got = D.apply_condition(fr, g, D.BY_NAME[name], "fake")
    if got is None:  # distance targets bigger than the fake mouth (~41 px) are skipped
        assert D.BY_NAME[name].target_px >= g.median_width
        return
    out, g2, labels = got
    assert len(out) == len(fr) and out[0].shape == fr[0].shape and out[0].dtype == np.uint8
    for key in ("eye_distance_px", "mouth_width_px", "visible_fraction", "frozen", "clean_face_present"):
        assert len(labels[key]) == len(fr)
    if D.BY_NAME[name].kind == "distance":
        assert np.median(labels["mouth_width_px"]) == pytest.approx(D.BY_NAME[name].target_px, rel=0.03)
    if D.BY_NAME[name].kind in ("block_left", "block_bottom", "blob"):
        assert np.mean(labels["visible_fraction"]) == pytest.approx(1 - D.BY_NAME[name].fraction, abs=0.06)


def test_same_seed_same_damage():
    g, fr = fake_geometry(), frames()
    a = D.apply_condition(fr, g, D.BY_NAME["drop_30"], "clipA")[0]
    b = D.apply_condition(fr, g, D.BY_NAME["drop_30"], "clipA")[0]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_h264_round_trip_keeps_frame_count():
    fr = frames(t=10)
    out = D.h264(fr, 35)
    assert len(out) == 10 and out[0].shape == fr[0].shape


@pytest.mark.skipif(not GRID_CLIP.exists(), reason="GRID data not downloaded")
def test_in_memory_route_equals_pipeline():
    import torch

    from scribelake_lips.preprocess.pipeline import video_to_mouths
    from scribelake_lips.preprocess.video import read_video
    from scribelake_lips.stress.metrics import frames_to_track, oracle_track

    fr = list(read_video(GRID_CLIP).frames)
    a = video_to_mouths(GRID_CLIP)
    b = frames_to_track(fr)
    assert torch.equal(a.mouths, b.mouths)
    assert np.array_equal(a.face_present, b.face_present)
    # Oracle route with the detector's own points = the same mouths.
    c = oracle_track(fr, b.raw_landmarks)
    assert torch.equal(a.mouths, c.mouths)
