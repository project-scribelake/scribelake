"""Tests for video.py and pipeline.py on small videos made with ffmpeg.

- frame rate handling (25 fps kept as is, 30 fps resampled to 25),
- the whole pipeline with a pretend face detector (gaps, face_present, spans),
- a plain-colour video with the real MediaPipe: no face -> empty track + 1 no_face span.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.preprocess import pipeline, video  # noqa: E402
from scribelake_lips.preprocess.pipeline import MouthTrack, segments_without_face, video_to_mouths  # noqa: E402


def _make_video(path: Path, source: str, fps: int, seconds: float, size="320x240"):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi",
         "-i", f"{source}{':' if '=' in source else '='}size={size}:rate={fps}:duration={seconds}",
         "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path)],
        check=True,
    )
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    return {
        "test25": _make_video(d / "test25.mp4", "testsrc", 25, 2),
        "test30": _make_video(d / "test30.mp4", "testsrc", 30, 2),
        "blue": _make_video(d / "blue.mp4", "color=c=blue", 25, 3),
    }


def test_read_video_25fps_keeps_every_frame(clips):
    v = video.read_video(clips["test25"])
    assert v.frames.shape == (50, 240, 320, 3) and v.frames.dtype == np.uint8
    assert v.info.source_fps == 25
    np.testing.assert_allclose(v.times[:3], [0.0, 0.04, 0.08])


def test_read_video_30fps_resampled_to_25(clips):
    v = video.read_video(clips["test30"])
    assert v.info.source_fps == 30
    assert v.frames.shape[0] == 50  # 2 s at 25 fps


def test_decoding_matches_torchvision_reader(clips):
    """The reference decodes with torchvision.io.read_video (PyAV); pixels should match."""
    tv_io = pytest.importorskip("torchvision.io")
    pytest.importorskip("av")
    try:
        ref = tv_io.read_video(str(clips["test25"]), pts_unit="sec")[0].numpy()
    except Exception as e:  # newer torchvision versions removed/changed the video reader
        pytest.skip(f"torchvision.io.read_video not usable: {e}")
    ours = video.read_video(clips["test25"]).frames
    assert ours.shape == ref.shape
    assert int(np.abs(ours.astype(int) - ref.astype(int)).max()) <= 1


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        video.probe_video("does_not_exist.mp4")


class _FakeDetector:
    """Pretends to find a face in every frame except those listed in `missing`."""

    missing: set = set()
    count = 0

    def __init__(self, model_selection=1):
        pass

    def __call__(self, frame):
        i = _FakeDetector.count
        _FakeDetector.count += 1
        if i in _FakeDetector.missing:
            return None
        return np.array([[130, 100], [190, 100], [160, 130], [160, 160]])

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def test_pipeline_with_fake_detector_gaps_and_spans(clips, monkeypatch):
    monkeypatch.setattr(pipeline, "FaceDetector", _FakeDetector)
    _FakeDetector.count, _FakeDetector.missing = 0, set(range(10, 20)) | {30}
    track = video_to_mouths(clips["test25"], keep_crops=True)
    assert track.mouths.shape == (50, 1, 88, 88) and track.mouths.dtype == torch.float32
    assert track.times.shape == (50,) and track.face_present.sum() == 50 - 11
    assert track.crops.shape == (50, 96, 96, 3)
    # gap frames got points on the line between neighbours (here equal points)
    np.testing.assert_allclose(track.landmarks[15], track.landmarks[9])
    np.testing.assert_allclose(segments_without_face(track), [(0.4, 0.8), (1.2, 1.24)])
    np.testing.assert_allclose(segments_without_face(track, min_duration_s=0.2), [(0.4, 0.8)])
    # deterministic: same input, same output
    _FakeDetector.count = 0
    again = video_to_mouths(clips["test25"])
    assert torch.equal(track.mouths, again.mouths)
    # long-video path (decode twice, no frame cache) gives the same result
    _FakeDetector.count = 0
    streamed = video_to_mouths(clips["test25"], cache_bytes=0)
    assert torch.equal(track.mouths, streamed.mouths)


def test_segments_for_empty_track():
    empty = MouthTrack(torch.zeros(0, 1, 88, 88), np.zeros(0), np.zeros(0, bool), 25.0, 3.0, 75)
    assert segments_without_face(empty) == [(0.0, 3.0)]
    nothing = MouthTrack(torch.zeros(0, 1, 88, 88), np.zeros(0), np.zeros(0, bool), 25.0, 0.0, 0)
    assert segments_without_face(nothing) == []


def test_no_face_video_with_real_mediapipe(clips):
    pytest.importorskip("mediapipe")
    track = video_to_mouths(clips["blue"])
    assert track.mouths.shape == (0, 1, 88, 88)
    assert track.n_frames == 75 and track.model_selection is None
    assert segments_without_face(track, min_duration_s=1.0) == [(0.0, 3.0)]
