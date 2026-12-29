"""Tests for expert.py: cutting, CTC forced alignment, no-face videos, records, features.

Fast tests use hand-made numbers and a pretend model. The GRID test at the end loads the
real 250M model and runs one beam search (~40 s on CPU); it is skipped without the weights.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from scribelake_lips.expert import (
    LipsExpert, cut_pieces, ctc_force_align, group_words, mouth_motion, token_confidence,
)
from scribelake_lips.model.tokenizer import default_tokenizer
from scribelake_lips.preprocess.pipeline import MouthTrack

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth"
GRID = ROOT / "data" / "grid" / "s14"
REF_OUT = ROOT / "data" / "reference_outputs"
TOK = default_tokenizer()


def toy_log_probs(best_per_frame, vocab=6, p=0.9):
    """[T, vocab] log-probs where frame t gives probability p to best_per_frame[t]."""
    lp = np.full((len(best_per_frame), vocab), (1 - p) / (vocab - 1))
    for t, k in enumerate(best_per_frame):
        lp[t, k] = p
    return np.log(lp)


# ---------------------------------------------------------------- forced alignment
def test_align_follows_clear_peaks():
    lp = toy_log_probs([0, 1, 1, 0, 0, 2, 3, 0])
    assert ctc_force_align(lp, [1, 2, 3]) == [(1, 2), (5, 5), (6, 6)]


def test_align_repeated_token_needs_blank_between():
    lp = toy_log_probs([0, 4, 4, 4, 0])
    spans = ctc_force_align(lp, [4, 4])
    (a0, b0), (a1, b1) = spans
    assert b0 < a1 - 1  # at least one blank frame between the two 4s
    with pytest.raises(ValueError):
        ctc_force_align(toy_log_probs([4, 4]), [4, 4])  # needs 3 frames


def test_align_too_many_tokens_raises_and_empty_is_empty():
    with pytest.raises(ValueError):
        ctc_force_align(toy_log_probs([1, 2]), [1, 2, 3])
    assert ctc_force_align(toy_log_probs([0, 0]), []) == []


def test_align_spans_are_ordered_and_inside():
    rng = np.random.default_rng(0)
    lp = np.log(rng.dirichlet(np.ones(6), size=30))
    spans = ctc_force_align(lp, [1, 2, 2, 5, 3])
    assert all(0 <= a <= b < 30 for a, b in spans)
    assert all(spans[k][1] < spans[k + 1][0] for k in range(len(spans) - 1))


def test_group_words_and_confidence():
    the, ing = TOK.piece_to_id["\u2581THE"], TOK.piece_to_id["ING"]
    tokens = [the, the, ing]  # "THE" + "THEING"
    lp = np.log(np.full((10, len(TOK)), 1e-6))
    lp[2, the] = lp[5, the] = lp[6, ing] = np.log(0.5)
    spans = [(2, 2), (5, 5), (6, 7)]
    probs = token_confidence(lp, tokens, spans)
    assert probs[0] == pytest.approx(0.5) and probs[2] == pytest.approx(0.25, abs=1e-5)
    words = group_words(tokens, spans, probs, TOK)
    assert [(w[0], w[1], w[2]) for w in words] == [("the", 2, 3), ("theing", 5, 8)]
    assert words[1][3] == pytest.approx((0.5 + 0.25) / 2, abs=1e-5)


# ---------------------------------------------------------------- cutting
def test_cut_short_track_is_one_piece():
    assert cut_pieces(np.ones(75, bool), np.ones(75)) == [(0, 75)]


def test_cut_at_long_no_face_gap_only():
    face = np.ones(100, bool)
    face[40:50] = False  # 0.4 s: splits
    face[70:73] = False  # 0.12 s: stays inside the piece
    assert cut_pieces(face, np.ones(100)) == [(0, 40), (50, 100)]


def test_cut_long_track_at_stillest_moment():
    T = 25 * 40  # 40 s
    motion = np.ones(T)
    motion[330:340] = 0.0  # still around 13.4 s, inside the search window (10-16 s)
    pieces = cut_pieces(np.ones(T, bool), motion)
    assert all(b - a <= 400 for a, b in pieces)
    assert pieces[0][0] == 0 and pieces[-1][1] == T
    assert all(pieces[k][1] == pieces[k + 1][0] for k in range(len(pieces) - 1))  # nothing lost
    assert 330 <= pieces[0][1] <= 340


def test_cut_drops_tiny_pieces():
    face = np.zeros(60, bool)
    face[20:23] = True  # 3 frames of face between two long gaps
    assert cut_pieces(face, np.zeros(60)) == []


def test_mouth_motion_shape():
    m = torch.zeros(4, 1, 88, 88)
    m[2] = 1.0
    assert mouth_motion(m).tolist() == [0.0, 0.0, 1.0, 1.0]


# ---------------------------------------------------------------- read() with a pretend model
class FakeModel(torch.nn.Module):
    """Encoder output = frame number; CTC says "▁THE" on the 10th frame of each piece."""

    blank, eos, sos, vocab = 0, len(TOK) - 1, len(TOK) - 1, len(TOK)

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def encode(self, video):
        T = video.shape[1]
        return torch.arange(T, dtype=torch.float32).view(1, T, 1).expand(1, T, 768).clone()

    def ctc(self, enc):
        T = enc.shape[1]
        lp = torch.full((1, T, self.vocab), -20.0)
        lp[0, :, 0] = 0.0
        lp[0, 10, 0], lp[0, 10, TOK.piece_to_id["\u2581THE"]] = -20.0, 0.0
        return lp


def fake_track(face_present):
    T = len(face_present)
    return MouthTrack(torch.zeros(T, 1, 88, 88), np.arange(T) / 25, np.asarray(face_present, bool),
                      25.0, T / 25, T)


def test_read_with_fake_model_times_on_video_timeline(tmp_path):
    face = np.ones(100, bool)
    face[40:50] = False
    reading = LipsExpert(FakeModel(), TOK, "fake@0").read(fake_track(face), method="ctc")
    assert reading.pieces == [(0.0, 1.6), (2.0, 4.0)]
    assert [(w.text, w.start, w.end) for w in reading.words] == [("the", 0.4, 0.44), ("the", 2.4, 2.44)]
    assert reading.no_face == [(1.6, 2.0)]
    recs = reading.records("v")
    assert [r.type for r in recs] == ["word", "no_face", "word"]
    path = tmp_path / "f.npz"
    reading.save_features(path)
    f = np.load(path)
    assert f["encoder"].shape == (90, 768) and f["encoder"].dtype == np.float16
    assert f["times"].shape == (90,) and f["times"][40] == pytest.approx(2.0)  # first frame after the gap
    assert f["encoder"][40, 0] == 0.0  # each piece is encoded on its own
    assert f["video_face_present"].shape == (100,) and f["face_present"].all()
    assert f["pieces"].tolist() == [[0.0, 1.6], [2.0, 4.0]]


def test_empty_track_gives_one_no_face_record():
    track = MouthTrack(torch.zeros(0, 1, 88, 88), np.zeros(0), np.zeros(0, bool), 25.0, 0.2, 5)
    reading = LipsExpert(FakeModel(), TOK, "fake@0").read(track)
    recs = reading.records("v")
    assert [(r.type, r.start, r.end) for r in recs] == [("no_face", 0.0, 0.2)]


def test_bad_method_and_missing_file():
    e = LipsExpert(FakeModel(), TOK, "fake@0")
    with pytest.raises(ValueError):
        e.read(fake_track(np.ones(10, bool)), method="nope")
    with pytest.raises(FileNotFoundError):
        e.read(ROOT / "no_such_video.mp4")


def test_blue_video_real_mediapipe_gives_one_no_face_record(tmp_path):
    pytest.importorskip("mediapipe")
    video = tmp_path / "blue.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi",
                    "-i", "color=c=blue:size=320x240:rate=25:duration=3",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", str(video)], check=True)
    reading = LipsExpert(FakeModel(), TOK, "fake@0").read(video)  # model is never called
    recs = reading.records("blue")
    assert len(recs) == 1
    r = recs[0]
    assert (r.type, r.start, r.end, r.text_or_match, r.confidence) == ("no_face", 0.0, 3.0, "", 1.0)
    assert reading.encoder.shape == (0, 768)


# ---------------------------------------------------------------- real model, one GRID clip
needs_model = pytest.mark.skipif(not CKPT.exists() or not (GRID / "bbae2a.mpg").exists(),
                                 reason="needs data/weights and data/grid (scripts/download_*.py)")


@pytest.fixture(scope="module")
def expert():
    return LipsExpert.load(CKPT)


@needs_model
def test_grid_clip_end_to_end_beam(expert, tmp_path):
    vid = "bbae2a"
    reading = expert.read(GRID / f"{vid}.mpg")  # beam 40, CTC weight 0.1 like the reference
    ref = json.loads((REF_OUT / f"{vid}.json").read_text())
    assert reading.text == ref["text"].lower()
    assert expert.name.startswith("auto-avsr-vsr-base@49f77")  # MD5 in the auto_avsr model zoo
    recs = reading.records(vid)
    assert recs and all(r.type == "word" for r in recs)  # face everywhere in GRID
    for r in recs:
        r.validate()
        assert 0.0 <= r.start <= r.end <= reading.seconds == 3.0
    assert [r.start for r in recs] == sorted(r.start for r in recs)
    reading.save_features(tmp_path / "f.npz")
    f = np.load(tmp_path / "f.npz")
    assert f["encoder"].shape == (75, 768) and f["times"].shape == (75,)
    assert f["times"][-1] == pytest.approx(74 / 25)
    # Encoder rows match the reference encoder output (float16 rounding only).
    ref_enc = np.load(REF_OUT / f"{vid}.npz")["encoder_out"]
    assert np.abs(f["encoder"].astype(np.float32) - ref_enc).max() < 0.05


@needs_model
def test_cli_greedy_writes_json_and_npz(tmp_path):
    from scribelake_lips.expert import main

    out, feats = tmp_path / "o.json", tmp_path / "o.npz"
    main(["read", str(GRID / "bbae2a.mpg"), "--method", "greedy", "--out", str(out), "--features", str(feats)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["method"] == "greedy" and data["records"]
    assert all(r["modality"] == "lips" and r["video_id"] == "bbae2a" for r in data["records"])
    assert np.load(feats)["encoder"].shape == (75, 768)
