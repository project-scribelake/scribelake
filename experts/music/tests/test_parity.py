"""End-to-end parity: our CNN14 vs the original PANNs code, with the real weights.

Both models get the same checkpoint and the same audio (random noise and a
chord of sine waves), in eval mode. Their outputs must agree to < 1e-4 and the
top-5 AudioSet labels must be identical. Skipped if the weights are absent.
Run with `-s` to see the measured differences printed.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from scribelake_music.model.cnn14 import count_parameters
from scribelake_music.model.load import load_cnn14

WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "weights"
TAGGER = WEIGHTS / "Cnn14_mAP=0.431.pth"
FRAMEWISE = WEIGHTS / "Cnn14_DecisionLevelMax_mAP=0.385.pth"
REF_KWARGS = dict(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64,
                  fmin=50, fmax=14000, classes_num=527)
SR = 32000
TOL = 1e-4

pytestmark = pytest.mark.skipif(not (TAGGER.exists() and FRAMEWISE.exists()),
                                reason="PANNs weights not downloaded")


def _audio() -> dict:
    g = torch.Generator().manual_seed(0)
    t = np.arange(10 * SR) / SR
    chord = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 277.2 * t)
             + 0.2 * np.sin(2 * np.pi * 329.6 * t)).astype(np.float32)
    return {
        "noise_1s": torch.randn(2, SR, generator=g) * 0.1,
        "noise_10s": torch.randn(1, 10 * SR, generator=g) * 0.1,
        "sine_chord_10s": torch.from_numpy(chord)[None],
    }


def _reference(cls_name: str, path: Path):
    models = pytest.importorskip("panns_inference.models")
    model = getattr(models, cls_name)(**REF_KWARGS)
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.eval()


def _compare(ours, ref, keys):
    worst = {}
    for name, audio in _audio().items():
        with torch.no_grad():
            a, b = ours(audio), ref(audio)
        for k in keys:
            diff = (a[k] - b[k]).abs().max().item()
            worst[k] = max(worst.get(k, 0.0), diff)
            assert diff < TOL, f"{name} {k}: max abs diff {diff:.3e}"
        top_a = a["clipwise_output"].topk(5, dim=-1).indices
        top_b = b["clipwise_output"].topk(5, dim=-1).indices
        assert torch.equal(top_a, top_b), f"{name}: top-5 differ {top_a} vs {top_b}"
        print(f"  {name}: top-5 AudioSet indices {top_a.tolist()}")
    print(f"  worst max abs diff: {worst}")
    return worst


def test_tagger_matches_reference():
    ours = load_cnn14(TAGGER)
    ref = _reference("Cnn14", TAGGER)
    print(f"\nCnn14 params: ours {count_parameters(ours):,}  reference {count_parameters(ref):,}")
    assert count_parameters(ours) == count_parameters(ref)
    _compare(ours, ref, ["clipwise_output", "embedding"])


def test_framewise_matches_reference():
    ours = load_cnn14(FRAMEWISE, framewise=True)
    ref = _reference("Cnn14_DecisionLevelMax", FRAMEWISE)
    print(f"\nCnn14DecisionLevelMax params: ours {count_parameters(ours):,}  "
          f"reference {count_parameters(ref):,}")
    assert count_parameters(ours) == count_parameters(ref)
    ref_keys = set(ref(torch.zeros(1, SR)).keys())
    keys = [k for k in ("framewise_output", "clipwise_output", "embedding") if k in ref_keys]
    _compare(ours, ref, keys)
