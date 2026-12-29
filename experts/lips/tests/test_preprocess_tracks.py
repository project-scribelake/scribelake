"""Tests for the opt-in real-video options: face tracking (track="main") and scene cuts.

- tracks.py on hand-made faces: two people, a face that jumps, the main-person rule,
- scenes.py on synthetic frames: a hard cut between two colours, no cut in a moving pattern,
- the pipeline with a pretend detector: default mode unchanged (reference behaviour),
  "main" picks one person, scene_cuts stops gap filling across a cut.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.preprocess import pipeline, scenes, tracks  # noqa: E402
from scribelake_lips.preprocess.mouth import interpolate_landmarks  # noqa: E402
from scribelake_lips.preprocess.pipeline import segments_without_face, video_to_mouths  # noqa: E402
from scribelake_lips.preprocess.tracks import Face  # noqa: E402


def _face(x, y, size=60):
    """A pretend face: box at (x, y) and 4 points placed inside it like a real face."""
    pts = np.array([[x + 0.3 * size, y + 0.35 * size], [x + 0.7 * size, y + 0.35 * size],
                    [x + 0.5 * size, y + 0.55 * size], [x + 0.5 * size, y + 0.8 * size]]).astype(int)
    return Face(box=np.array([x, y, size, size], dtype=float), points=pts)


# ---------------------------------------------------------------- tracks.py

def test_iou():
    a = np.array([0, 0, 10, 10.0])
    assert tracks.iou(a, a) == 1.0
    assert tracks.iou(a, np.array([20, 20, 10, 10.0])) == 0.0
    assert abs(tracks.iou(a, np.array([5, 0, 10, 10.0])) - 50 / 150) < 1e-9


def test_two_people_main_is_biggest_and_stable():
    # Person A (big, left) and B (small, right); MediaPipe's list order flips every frame.
    frames = []
    for t in range(40):
        a, b = _face(40 + t * 0.5, 60, size=100), _face(220, 70, size=50)
        frames.append([a, b] if t % 2 == 0 else [b, a])
    ids = tracks.link_tracks(frames)
    assert len({int(i) for f in ids for i in f}) == 2  # exactly two people
    landmarks, chosen = tracks.main_person_landmarks(frames)
    assert len(set(chosen.tolist())) == 1  # one person all the way
    assert all(lm[3][0] < 200 for lm in landmarks)  # always the big left face's mouth


def test_longer_on_screen_beats_slightly_bigger_but_short():
    # A: size 60, all 50 frames.  B: size 80, only 10 frames.  60*60*50 > 80*80*10.
    frames = [[_face(20, 20, 60)] + ([_face(200, 20, 80)] if 20 <= t < 30 else []) for t in range(50)]
    landmarks, chosen = tracks.main_person_landmarks(frames)
    assert all(lm is not None and lm[3][0] < 100 for lm in landmarks)


def test_face_that_jumps_is_not_followed():
    # The main face stays left; in frames 10-12 the detector instead "sees" a face far right.
    frames = []
    for t in range(30):
        frames.append([_face(300, 50, 60)] if 10 <= t < 13 else [_face(30, 50, 60)])
    landmarks, chosen = tracks.main_person_landmarks(frames)
    assert [t for t, lm in enumerate(landmarks) if lm is None] == [10, 11, 12]
    assert set(chosen[[0, 9, 13, 29]].tolist()) == {chosen[0]}  # same track before and after
    assert set(chosen[10:13].tolist()) == {-1}


def test_tracks_restart_at_a_cut_and_main_is_chosen_per_shot():
    # Shot 1 (frames 0-19): person at left.  Shot 2 (20-39): another person at the SAME spot.
    frames = [[_face(30, 50, 60)] for _ in range(40)]
    shots = [(0, 20), (20, 40)]
    ids = tracks.link_tracks(frames, shots)
    assert ids[19][0] != ids[20][0]  # no track crosses the cut
    landmarks, chosen = tracks.main_person_landmarks(frames, shots)
    assert all(lm is not None for lm in landmarks)


def test_person_looking_away_keeps_track_within_gap():
    frames = [[] if 10 <= t < 30 else [_face(30, 50, 60)] for t in range(50)]  # 20 frames away
    ids = tracks.link_tracks(frames)
    assert ids[9][0] == ids[30][0]


# ---------------------------------------------------------------- scenes.py

def test_hard_cut_between_two_colours():
    red = np.zeros((48, 64, 3), np.uint8)
    red[..., 0] = 200
    blue = np.zeros((48, 64, 3), np.uint8)
    blue[..., 2] = 200
    frames = [red] * 30 + [blue] * 30
    assert scenes.find_cuts(frames) == [30]
    assert scenes.shots_from_cuts([30], 60) == [(0, 30), (30, 60)]
    assert scenes.shots_from_cuts([], 60) == [(0, 60)]


def test_no_cut_in_slowly_moving_picture():
    import cv2
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 256, (90, 160, 3), dtype=np.uint8), (15, 15), 0)
    frames = [np.roll(base, t, axis=1) for t in range(40)]  # same content, shifting sideways
    assert scenes.find_cuts(frames) == []


def test_fade_from_black_is_not_a_cut():
    # The real-video check found this: a 0.5 s fade-in gave false cuts with brightness histograms.
    picture = np.full((90, 160, 3), 150, np.uint8)
    picture[30:60, 60:100] = 220
    frames = [(picture * (k / 12)).astype(np.uint8) for k in range(13)] + [picture] * 20
    assert scenes.find_cuts(frames) == []


def test_flash_shorter_than_min_shot_gives_one_cut_only():
    dark = np.full((48, 64, 3), 20, np.uint8)
    light = np.full((48, 64, 3), 230, np.uint8)
    frames = [dark] * 20 + [light] * 2 + [dark] * 20
    assert scenes.find_cuts(frames) == [20]  # the switch back after 2 frames is ignored


# ---------------------------------------------------------------- pipeline

def _make_video(path: Path, filter_graph: str):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", filter_graph,
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("cutclips")
    return {
        # 1 s grey-ish test pattern, then 1 s plain blue: one hard cut at frame 25.
        "cut": _make_video(d / "cut.mp4", "testsrc=size=320x240:rate=25:duration=1[a];"
                           "color=c=blue:size=320x240:rate=25:duration=1[b];[a][b]concat=n=2:v=1[out]"),
        "plain": _make_video(d / "plain.mp4", "testsrc=size=320x240:rate=25:duration=2"),
    }


class _ScriptedDetector:
    """Pretend detector.  `script[t]` = list of tracks.Face for frame t.

    `__call__` copies the reference rule on these faces (LAST face in the list,
    see face.py), `detect_all` returns all of them.
    """

    script: list = []
    count = 0

    def __init__(self, model_selection=1):
        pass

    def _next(self):
        t = _ScriptedDetector.count
        _ScriptedDetector.count += 1
        return _ScriptedDetector.script[t] if t < len(_ScriptedDetector.script) else []

    def __call__(self, frame):
        faces = self._next()
        return np.array(faces[-1].points) if faces else None

    def detect_all(self, frame):
        return list(self._next())

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def _run(monkeypatch, video, script, **kwargs):
    monkeypatch.setattr(pipeline, "FaceDetector", _ScriptedDetector)
    _ScriptedDetector.count, _ScriptedDetector.script = 0, script
    return video_to_mouths(video, keep_crops=True, **kwargs)


def test_default_mode_is_reference_behaviour(clips, monkeypatch):
    # Two faces whose list order flips: the reference rule jumps between them.
    big, small = _face(60, 60, 100), _face(220, 80, 50)
    script = [[big, small] if t % 2 else [small, big] for t in range(50)]
    track = _run(monkeypatch, clips["plain"], script)
    assert track.tracking == "reference" and track.cut_times == [] and track.track_ids is None
    expected_raw = [np.array(f[-1].points) for f in script]  # the reference's pick
    assert all(np.array_equal(a, b) for a, b in zip(track.raw_landmarks, expected_raw))
    np.testing.assert_allclose(track.landmarks, np.stack(interpolate_landmarks(expected_raw)).astype(float))
    # ...and asking for the defaults explicitly gives exactly the same pictures
    again = _run(monkeypatch, clips["plain"], script, track="reference", scene_cuts=False)
    assert np.array_equal(track.crops, again.crops)


def test_main_mode_follows_one_person(clips, monkeypatch):
    big, small = _face(60, 60, 100), _face(220, 80, 50)
    script = [[big, small] if t % 2 else [small, big] for t in range(50)]
    track = _run(monkeypatch, clips["plain"], script, track="main", scene_cuts=True)
    assert track.tracking == "main" and track.cut_times == []  # moving test pattern: no false cut
    assert len(set(track.track_ids.tolist())) == 1
    assert all(np.array_equal(lm, big.points) for lm in track.raw_landmarks)
    assert track.face_present.all()


def test_main_mode_marks_absent_person_as_no_face(clips, monkeypatch):
    main, other = _face(60, 60, 100), _face(220, 80, 50)
    # frames 20-29: only the other person is visible
    script = [[other] if 20 <= t < 30 else [main, other] for t in range(50)]
    track = _run(monkeypatch, clips["plain"], script, track="main")
    assert np.flatnonzero(~track.face_present).tolist() == list(range(20, 30))
    assert set(track.track_ids[20:30].tolist()) == {-1}
    np.testing.assert_allclose(segments_without_face(track), [(0.8, 1.2)])


def test_scene_cuts_stop_gap_filling_across_the_cut(clips, monkeypatch):
    a, b = _face(40, 40, 80), _face(180, 100, 80)
    # shot 1 (0-24): face A, not seen in 20-24.  shot 2 (25-49): face B, not seen in 25-29.
    script = [[a] if t < 20 else [] if t < 30 else [b] for t in range(50)]

    ref = _run(monkeypatch, clips["cut"], script)  # reference: draws a line from A to B
    assert ref.cut_times == []
    mid = ref.landmarks[25]
    assert not np.allclose(mid, a.points) and not np.allclose(mid, b.points)  # a blend

    cut = _run(monkeypatch, clips["cut"], script, scene_cuts=True)
    np.testing.assert_allclose(cut.cut_times, [1.0])
    np.testing.assert_allclose(cut.landmarks[20:25], np.broadcast_to(a.points, (5, 4, 2)))
    np.testing.assert_allclose(cut.landmarks[25:30], np.broadcast_to(b.points, (5, 4, 2)))
    assert np.flatnonzero(~cut.face_present).tolist() == list(range(20, 30))  # the gap stays "no face"


def test_scene_cuts_with_a_faceless_shot(clips, monkeypatch):
    a = _face(40, 40, 80)
    script = [[a] if t < 25 else [] for t in range(50)]  # face only in shot 1
    track = _run(monkeypatch, clips["cut"], script, track="main", scene_cuts=True)
    assert track.face_present[:25].all() and not track.face_present[25:].any()
    assert np.isnan(track.landmarks[25:]).all()  # never copied from shot 1
    assert not track.crops[25:].any()  # black pictures
    np.testing.assert_allclose(segments_without_face(track), [(1.0, 2.0)])


def test_wrong_track_name(clips):
    with pytest.raises(ValueError):
        video_to_mouths(clips["plain"], track="first")
