"""GRID scoring with a fake decoder (fast), plus the provenance helpers."""

import json
import sys
from pathlib import Path

import pytest

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.evaluate import common, grid  # noqa: E402


class FakeDecoder:
    load_s = 0.0

    def __init__(self, answers):
        self.answers = answers

    def settings(self):
        return {"method": "fake"}

    def __call__(self, path):
        return {"hyp": self.answers[Path(path).stem], "n_frames": 75, "frames_with_face": 75,
                "no_face": False, "timings_s": {"total_s": 1.0}}


def test_evaluate_grid_with_fake_decoder(tmp_path):
    g = tmp_path / "s14"
    g.mkdir()
    (g / "sentences.txt").write_text("aa bin blue at e two again\nbb set red by f one now\n")
    refs = tmp_path / "ref"
    refs.mkdir()
    (refs / "aa.json").write_text(json.dumps({"video_id": "aa", "text": "BE BLUE 82 AGAIN"}))
    (refs / "summary.json").write_text("{}")
    dec = FakeDecoder({"aa": "BE BLUE 82 AGAIN", "bb": "SET RED BY F ONE NOW"})
    r = grid.evaluate_grid(dec, g, refs, log=lambda *_: None)
    assert r["clips"] == 2 and r["errors"] == 4 and r["ref_words"] == 12
    assert r["wer"] == pytest.approx(4 / 12)
    assert r["with_digits_to_words"]["errors"] == 3
    assert r["reference_check"] == {**r["reference_check"], "clips_checked": 1, "clips_matching": 1}
    assert "matches_reference" not in r["per_clip"][1]
    assert r["provenance"]["checkpoint"].endswith(".pth")


def test_read_sentences_real_grid():
    if not (grid.GRID_DIR / "sentences.txt").exists():
        pytest.skip("no local GRID clips")
    s = grid.read_sentences()
    assert len(s) == 10 and s["bbae2a"] == "bin blue at e two again"


def test_checkpoint_md5_read_from_keys(tmp_path):
    (tmp_path / "KEYS.txt").write_text("file: x.pth\nMD5: abc123\nsize: 1\n")
    assert common.checkpoint_md5(tmp_path / "x.pth") == "abc123"
    assert common.checkpoint_md5(tmp_path / "missing" / "x.pth") is None


def test_saved_grid_result_matches_reference_if_present():
    """If scripts/eval_grid.py was run, its file must show 5/5 matches with the original code."""
    p = LIPS / "data" / "results" / "grid_s14.json"
    if not p.exists():
        pytest.skip("run scripts/eval_grid.py first")
    r = json.loads(p.read_text())
    rc = r["reference_check"]
    assert rc["clips_checked"] >= 5 and rc["clips_matching"] == rc["clips_checked"]
    assert r["provenance"]["checkpoint_md5"] == "49f770f2c0d8b8d769347ee47ed1648f"
