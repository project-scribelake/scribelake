"""Ours = original, on real video.

Compares our rebuild against what the ORIGINAL Auto-AVSR code produced on the
same GRID videos (saved by scripts/reference_run.py into data/reference_outputs).
Every in-between result is checked: face points, mouth pictures, model input,
each network stage, decoder scores, the words the beam search picks, the text.

Skipped when the weights / reference outputs are not on this machine.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
REF_OUT = ROOT / "data" / "reference_outputs"
CKPT = ROOT / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth"
GRID = ROOT / "data" / "grid" / "s14"

pytestmark = pytest.mark.skipif(
    not (REF_OUT / "READY").exists() or not CKPT.exists(),
    reason="needs data/weights and data/reference_outputs (run scripts/reference_run.py)",
)
IDS = sorted(p.stem for p in REF_OUT.glob("*.npz")) if REF_OUT.exists() else []


@pytest.fixture(scope="module")
def model():
    from scribelake_lips.model.load import load_vsr

    torch.manual_seed(0)
    return load_vsr(CKPT)


def _ref(vid):
    return np.load(REF_OUT / f"{vid}.npz"), json.loads((REF_OUT / f"{vid}.json").read_text())


@pytest.mark.parametrize("vid", IDS)
def test_preprocess_matches_reference(vid):
    from scribelake_lips.preprocess.pipeline import video_to_mouths

    ref, _ = _ref(vid)
    track = video_to_mouths(GRID / f"{vid}.mpg", keep_crops=True)
    # same frames decoded
    assert track.n_frames == int(ref["frames_rgb_shape"][0])
    # face points: same detector, same version -> identical integers
    raw = np.stack([lm if lm is not None else np.full((4, 2), -1) for lm in track.raw_landmarks]).astype(np.int64)
    assert np.array_equal(raw, ref["landmarks_raw"])
    assert np.array_equal(track.face_present, ref["landmarks_detected"])
    np.testing.assert_allclose(track.landmarks, ref["landmarks_filled"], atol=0)
    # 96x96 colour mouth crops: identical pixels
    assert np.array_equal(track.crops, ref["mouth_crops_uint8"])
    # 88x88 normalised grey model input
    diff = (track.mouths - torch.from_numpy(ref["model_input"])).abs().max().item()
    assert diff < 1e-5, diff


@pytest.mark.parametrize("vid", IDS)
def test_network_matches_reference(model, vid):
    ref, _ = _ref(vid)
    x = torch.from_numpy(ref["model_input"]).unsqueeze(0)
    with torch.no_grad():
        front = model.frontend(x)
        proj = model.proj_encoder(front)
        enc = model.encoder(proj, None)
        ctc = model.ctc(enc)
        ys = torch.from_numpy(ref["token_ids"][:-1]).unsqueeze(0)
        dec = model.decoder(ys, enc)
    for name, ours, theirs in [
        ("frontend", front, ref["frontend_out"]),
        ("proj", proj, ref["proj_out"]),
        ("encoder", enc, ref["encoder_out"]),
        ("ctc", ctc, ref["ctc_log_probs"]),
        ("decoder", dec, ref["decoder_logits"]),
    ]:
        d = (ours[0] - torch.from_numpy(theirs)).abs().max().item()
        assert d < 1e-4, f"{name} max diff {d}"


@pytest.mark.parametrize("vid", IDS)
def test_beam_search_and_text_match_reference(model, vid):
    from scribelake_lips.model.beam_search import beam_search
    from scribelake_lips.model.tokenizer import default_tokenizer

    ref, info = _ref(vid)
    enc = torch.from_numpy(ref["encoder_out"])
    with torch.no_grad():
        hyps = beam_search(model, enc, beam_size=40, ctc_weight=0.1, penalty=0.0)
    assert hyps[0].yseq == ref["token_ids"].tolist()
    assert abs(hyps[0].score - info["beam_score"]) < 1e-3
    text = default_tokenizer().decode(hyps[0].yseq[1:])
    assert text.strip() == info["text"].strip()
