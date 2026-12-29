"""LRS-VoxMM loader + evaluator on a tiny FAKE dataset made with ffmpeg.

The model call is faked (it just reports the clip's frame count and a fixed
guess), so these tests take seconds and need no weights.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.evaluate import voxmm  # noqa: E402


def _video(path: Path, seconds: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi",
                    "-i", f"testsrc=size=224x224:rate=25:duration={seconds}",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path)], check=True)
    return path


def _frames(path: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True)
    return int(out.stdout.strip())


@pytest.fixture(scope="module")
def lrs_folder(tmp_path_factory):
    """<root>/<video>/<segment>.mp4 + .txt, LRS3 style (with Conf + word lines)."""
    root = tmp_path_factory.mktemp("lrs_voxmm") / "test"
    labels = {"vidA/00003": "HELLO THERE", "vidA/00007": "I'M TWENTY TWO", "vidB/00001": "OK GO HOME"}
    for uid, text in labels.items():
        _video(root / f"{uid}.mp4", 1)
        (root / f"{uid}.txt").write_text(f"Text:  {text}\nConf:  5.1\n\nWORD START END ASDSCORE\n")
    (root / "vidB" / "orphan.txt").write_text("Text:  NO VIDEO\n")  # no .mp4 -> ignored
    return root


class FakeDecoder:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, path):
        path = Path(path)
        self.calls.append(path)
        key = path.parent.name + "/" + path.stem if path.parent.name.startswith("vid") else path.stem
        return {"hyp": self.answers.get(key, ""), "n_frames": _frames(path), "no_face": False,
                "timings_s": {"total_s": 0.01}}


def test_load_lrs_folder(lrs_folder):
    utts = voxmm.load_split(lrs_folder)
    assert [u.utterance_id for u in utts] == ["vidA/00003", "vidA/00007", "vidB/00001"]
    assert utts[1].transcript == "I'M TWENTY TWO" and utts[1].video == "vidA"
    assert utts[0].start is None


def test_evaluate_scores_and_resumes(lrs_folder, tmp_path):
    answers = {"vidA/00003": "HELLO THERE", "vidA/00007": "I'M 22", "vidB/00001": "OK"}
    jsonl = tmp_path / "res.jsonl"
    utts = voxmm.load_split(lrs_folder)

    dec = FakeDecoder(answers)
    r1 = voxmm.evaluate(utts, dec, jsonl, limit=2, method="beam", log=lambda *_: None)
    assert r1["utterances"] == 2 and len(dec.calls) == 2
    # "22" -> "twenty two" on both sides: 0 errors in the main score, 2 with digits kept
    assert r1["errors"] == 0 and r1["with_digits_kept"]["errors"] == 2

    dec2 = FakeDecoder(answers)
    r2 = voxmm.evaluate(utts, dec2, jsonl, method="beam", log=lambda *_: None)
    assert len(dec2.calls) == 1               # only the one not done yet
    assert r2["utterances"] == 3 and r2["errors"] == 2 and r2["ref_words"] == 3 + 2 + 3
    assert r2["sub"] == 0 and r2["del"] == 2 and r2["groups"] == 2
    assert len(jsonl.read_text().splitlines()) == 3

    with pytest.raises(ValueError):          # mixing methods in one file is refused
        voxmm.evaluate(utts, FakeDecoder(answers), jsonl, method="greedy", log=lambda *_: None)


def test_half_written_line_is_ignored(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"utterance_id": "a"}) + "\n" + '{"utterance_id": "b", "hy')
    assert list(voxmm.read_done(p)) == ["a"]


def test_manifest_with_timestamps_cuts_clips(tmp_path):
    long = _video(tmp_path / "src" / "long.mp4", 4)
    manifest = tmp_path / "test.jsonl"
    rows = [{"utterance_id": "long_0001", "video_path": "src/long.mp4", "transcript": "ONE TWO",
             "start": 0.4, "end": 1.4, "video": "long"},
            {"utterance_id": "long_0002", "video_path": str(long), "transcript": "THREE",
             "start": 2.0, "end": 3.0}]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    utts = voxmm.load_split(manifest)
    assert utts[0].video_path == long.parent / "long.mp4" and utts[1].video == "long"

    dec = FakeDecoder({"long_0001": "ONE TWO", "long_0002": "FREE"})
    r = voxmm.evaluate(utts, dec, tmp_path / "out.jsonl", work_dir=tmp_path / "clips",
                       log=lambda *_: None)
    assert [c.name for c in dec.calls] == ["long_0001.mp4", "long_0002.mp4"]
    assert all(abs(_frames(c) - 25) <= 1 for c in dec.calls)  # 1 s at 25 fps
    assert r["errors"] == 1 and r["ref_words"] == 3


def test_manifest_errors(tmp_path):
    m = tmp_path / "bad.jsonl"
    m.write_text(json.dumps({"utterance_id": "x", "transcript": "HI"}) + "\n")
    with pytest.raises(ValueError, match="video_path"):
        voxmm.load_split(m)
    with pytest.raises(FileNotFoundError):
        voxmm.load_split(tmp_path / "nothing_here")
    with pytest.raises(ValueError):
        voxmm.cut_clip(tmp_path / "a.mp4", 2.0, 1.0, tmp_path / "b.mp4")
