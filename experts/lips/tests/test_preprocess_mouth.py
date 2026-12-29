"""Unit tests for mouth.py: gap filling, smoothing, cropping and model input.

These use made-up frames and points, so they need no face detector.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.preprocess import mouth  # noqa: E402

REF_ROOT = LIPS / "data" / "reference" / "auto_avsr"


def _points(x, y):
    """4 face points (right eye, left eye, nose, mouth) around (x, y), like MediaPipe ints."""
    return np.array([[x - 30, y - 20], [x + 30, y - 20], [x, y + 10], [x, y + 40]])


def _frame(seed=0, h=240, w=320):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_interpolate_fills_gap_linearly_and_holds_ends():
    a, b = _points(100, 100), _points(110, 120)
    lms = [None, a, None, None, None, b, None]
    out = mouth.interpolate_landmarks(lms)
    assert len(out) == 7 and all(lm is not None for lm in out)
    np.testing.assert_allclose(out[3], a + 0.5 * (b - a))
    np.testing.assert_allclose(out[0], a)
    np.testing.assert_allclose(out[6], b)
    assert lms[3] is None  # input list is not changed


def test_interpolate_no_face_returns_none():
    assert mouth.interpolate_landmarks([None, None]) is None
    assert mouth.interpolate_landmarks([]) is None


def test_smoothing_window_and_centre():
    lms = [_points(100 + i, 100).astype(float) for i in range(20)]
    s = mouth.smooth_landmarks(lms, 0)  # first frame: window of 1
    np.testing.assert_allclose(s, lms[0])
    s = mouth.smooth_landmarks(lms, 10)  # middle: centre kept on the frame's own centre
    np.testing.assert_allclose(s.mean(axis=0), lms[10].mean(axis=0))


def test_crop_and_model_input_shapes_and_determinism():
    frame = _frame()
    lms = [_points(160, 100)] * 5
    ref = mouth.load_stable_reference()
    crop = mouth.crop_mouth(frame, lms, 2, ref)
    assert crop.shape == (96, 96, 3) and crop.dtype == np.uint8
    again = mouth.crop_mouth(frame, lms, 2, ref)
    assert np.array_equal(crop, again)
    x = mouth.to_model_input(np.stack([crop, again]))
    assert x.shape == (2, 1, 88, 88) and x.dtype == torch.float32
    # A mid-grey crop: torchvision's grey weights add up to 0.9999, not 1,
    # so the expected value uses their sum (copied exactly from the original).
    grey = mouth.to_model_input(np.full((1, 96, 96, 3), 128, np.uint8))
    expected = (128 / 255 * sum(mouth.GRAY_WEIGHTS) - 0.421) / 0.165
    assert torch.allclose(grey, torch.full_like(grey, expected), atol=1e-5)


def test_model_input_matches_torchvision_transform():
    tv = pytest.importorskip("torchvision")
    crops = np.random.default_rng(1).integers(0, 256, (3, 96, 96, 3), dtype=np.uint8)
    pipe = torch.nn.Sequential(  # auto_avsr/datamodule/transforms.py lines 100-105
        tv.transforms.CenterCrop(88), tv.transforms.Grayscale(), tv.transforms.Normalize(0.421, 0.165)
    )
    expected = pipe(torch.from_numpy(crops).permute(0, 3, 1, 2) / 255.0)
    assert torch.equal(mouth.to_model_input(crops), expected)


def _reference_video_process():
    """Import the reference VideoProcess from the clone (skimage is only imported there, not used)."""
    path = REF_ROOT / "preparation" / "detectors" / "mediapipe"
    if not (path / "video_process.py").is_file():
        pytest.skip("reference clone not available")
    try:
        import skimage  # noqa: F401
    except ImportError:
        import types
        fake = types.ModuleType("skimage")
        fake.transform = types.ModuleType("skimage.transform")
        sys.modules.setdefault("skimage", fake)
        sys.modules.setdefault("skimage.transform", fake.transform)
    import importlib.util
    spec = importlib.util.spec_from_file_location("ref_video_process", path / "video_process.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.VideoProcess(convert_gray=False)


def test_same_crops_as_reference_code_on_synthetic_points():
    """Feed identical frames + points (with gaps) to the reference code and to ours."""
    vp = _reference_video_process()
    rng = np.random.default_rng(2)
    frames = [_frame(i) for i in range(30)]
    raw = [_points(160 + int(rng.integers(-5, 6)), 110 + int(rng.integers(-5, 6))) for _ in range(30)]
    for i in (0, 1, 7, 8, 9, 20, 29):
        raw[i] = None
    expected = vp(np.stack(frames), list(raw))
    filled = mouth.interpolate_landmarks(raw)
    ref = mouth.load_stable_reference()
    ours = np.stack([mouth.crop_mouth(f, filled, i, ref) for i, f in enumerate(frames)])
    assert ours.shape == expected.shape == (30, 96, 96, 3)
    assert np.array_equal(ours, expected)
