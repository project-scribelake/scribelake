"""scripts/evaluate_openbmat.py on a small stand-in dataset with answers worked out by hand.

The stand-in network reads its answer from the audio (0.25 = music, 0.5 = speech, 0.75 = both),
but reading, windows, times and joining are the real inference pipeline.
"""

import csv
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from scribelake_music.inference import predictor
from scribelake_music.inference.model_loader import LoadedModel

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_openbmat.py"
spec = importlib.util.spec_from_file_location("evaluate_openbmat", SCRIPT)
S = importlib.util.module_from_spec(spec)
sys.modules["evaluate_openbmat"] = S  # dataclasses and pickling look the module up by name
spec.loader.exec_module(S)

STEP = 0.32
MUSIC, SPEECH, BOTH = 0.25, 0.5, 0.75
# recording: (seconds, [(start, end, level)] on the 0.32 s grid, one list of labels per person)
A, B = "Spain_News_1_10", "United_Kingdom_Series_Films_2_20"
RECORDINGS = {
    # Labels: music 3.2 to 16 s. The expert says 6.4 to 16 s: 3.2 s late, and 75% of it.
    # From 32 to 38.4 s it hears music that one person heard too, and from 48 to 51.2 s music nobody heard.
    A: (60, [(0, 6.4, SPEECH), (6.4, 16, BOTH), (32, 38.4, MUSIC), (48, 51.2, MUSIC)],
        [[(0, 3.2, "no-music"), (3.2, 16, "bg-music"), (16, 60, "no-music")]] * 2
        + [[(0, 3.2, "no-music"), (3.2, 16, "similar"), (16, 32, "no-music"), (32, 38.4, "bg-music"), (38.4, 60, "no-music")]]),
    # Labels: music 0 to 12.8 s and 19.2 to 40 s. The expert misses the first, and finds the second in two pieces.
    B: (40, [(19.2, 25.6, MUSIC), (28.8, 40, MUSIC)],
        [[(0, 12.8, "music"), (12.8, 19.2, "no-music"), (19.2, 40, "music")]] * 3),
}


class StandIn(torch.nn.Module):
    def __init__(self, deaf_to_speech=False):
        super().__init__()
        self.deaf = deaf_to_speech

    def forward(self, audio):
        level = (audio[:, 5120::10240] * 4).round()
        speech = torch.zeros_like(level, dtype=torch.bool) if self.deaf else level >= 2
        on = torch.stack([(level == 1) | (level == 3), speech], dim=2)
        steps = torch.where(on, 0.9, 0.1).repeat_interleave(32, dim=1)
        return {"framewise_output": torch.cat([steps, steps[:, -9:]], dim=1)}


def label_file(people, mapping=lambda c: c):
    return json.dumps({"annotations": {f"annotator_{who}": {
        name: {str(i): {"start": a, "end": b, "class": mapping(c)} for i, (a, b, c) in enumerate(labels[k])}
        for name, (_, _, labels) in RECORDINGS.items()} for k, who in enumerate(people)}})


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "OpenBMAT"
    (root / "annotations/json").mkdir(parents=True)
    (root / "audio").mkdir()
    (root / "annotations/json/original.json").write_text(label_file("acd"))
    (root / "annotations/json/MD_mapping.json").write_text(
        label_file("acd", lambda c: "no-music" if c == "no-music" else "music"))
    for name, (seconds, parts, _) in RECORDINGS.items():
        # 32 kHz, so that nothing is blurred by resampling; the real files are resampled by the same pipeline.
        x = np.zeros(seconds * 32000, np.float32)
        for a, b, level in parts:
            x[round(a * 32000):round(b * 32000)] = level
        sf.write(root / "audio" / f"{name}.wav", x, 32000, subtype="FLOAT")
    return root


@pytest.fixture
def run(folder, tmp_path, monkeypatch):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"stand-in")
    monkeypatch.setattr(predictor, "load_model", lambda path, device: LoadedModel(StandIn(), torch.device("cpu"), (0.5, 0.5)))

    def start(data=None, out="out", **extra):
        summary = S.evaluate(data or folder, checkpoint, None, tmp_path / out, "cpu", check_paper=False, **extra)
        return summary, json.loads((tmp_path / out / "per_file_results.json").read_text())

    return start


def test_numbers_by_hand(run):
    summary, files = run()
    row = summary["results"]["ours"]["overall"]
    # A: 9.6 s right, 3.2 s missed, 9.6 s false. B: 17.6 s right, 12.8 + 3.2 s missed.
    assert [row[k] for k in ("tp", "fp", "fn", "tn")] == [2720, 960, 1920, 4400]
    assert row["precision"] == pytest.approx(100 * 2720 / 3680) and row["recall"] == pytest.approx(100 * 2720 / 4640)
    assert row["f1"] == pytest.approx(200 * 2720 / (2 * 2720 + 960 + 1920))
    assert row["false_positive_rate"] == pytest.approx(100 * 960 / 5360) and row["iou"] == pytest.approx(100 * 2720 / 5600)
    # Without the 6.4 s that one person called music.
    agree = summary["results"]["ours"]["all_three_agree"]
    assert [agree[k] for k in ("tp", "fp", "fn", "tn")] == [2720, 320, 1920, 4400]
    kinds = summary["results"]["ours"]["by_kind"]
    assert kinds["bg-music"]["recall"] == pytest.approx(75) and kinds["bg-music"]["seconds"] == 12.8
    assert kinds["music"]["recall"] == pytest.approx(100 * 17.6 / 33.6) and kinds["similar"]["recall"] is None

    a, b = files
    assert (a["country"], a["genre"], b["country"], b["genre"]) == ("Spain", "News", "United Kingdom", "Series Films")
    assert [(s["start"], s["end"]) for s in a["ours"]["segments"]] == [(6.4, 16.0), (32.0, 38.4), (48.0, 51.2)]
    assert [(p["outcome"], p["pieces"]) for p in a["ours"]["label_segments"]] == [("shortened", 1)]
    assert [(p["outcome"], p["pieces"]) for p in b["ours"]["label_segments"]] == [("missed", 0), ("fragmented", 2)]
    assert a["ours"]["label_segments"][0]["share_found"] == 0.75


def test_segments_and_borders(run):
    segments = run()[0]["results"]["ours"]["segments"]
    # A: 6.4-16 against 3.2-16, IoU 0.75. B: the piece 28.8-40 against 19.2-40, IoU 0.538; the other one is 0.31.
    assert (segments["labelled"], segments["predicted"], segments["matched"]) == (3, 5, 2)
    assert segments["precision"] == pytest.approx(40) and segments["recall"] == pytest.approx(200 / 3)
    assert segments["mean_iou_of_matches"] == pytest.approx((0.75 + 11.2 / 20.8) / 2, abs=1e-4)
    # Plus = too late. The end of B is the end of the recording, so it is not counted.
    assert segments["start_error"]["count"] == 2 and segments["start_error"]["median_s"] == pytest.approx((3.2 + 9.6) / 2)
    assert segments["end_error"] == {"count": 1, "median_s": 0.0, "mean_absolute_s": 0.0, "median_absolute_s": 0.0,
                                     "within_0.5_s_pct": 100.0, "within_1_s_pct": 100.0}


def test_false_positives_and_speech(run):
    summary, files = run()
    f = summary["results"]["ours"]["false_positives"]
    assert f["seconds"] == 9.6 and f["false_segments"] == 2 and f["false_segments_seconds"] == pytest.approx(9.6)
    assert f["where_one_person_did_hear_music_pct"] == pytest.approx(100 * 6.4 / 9.6)
    assert f["recordings_where_nobody_heard_music"] == 0
    assert [s["one_person_share"] for s in files[0]["ours"]["segments"]] == [0, 1, 0]
    sound = summary["results"]["ours"]["by_sound_estimated"]
    # Speech is heard from 0 to 16 s of A: 3.2 s without music, and all 12.8 s of its music.
    assert sound["speech only"] == {"false_positive_rate": 0.0, "seconds": 3.2}
    assert sound["speech + music"] == {"recall": pytest.approx(75), "seconds": 12.8}
    assert sound["other audio"]["seconds"] == 50.4 and sound["music only"]["seconds"] == 33.6
    assert "estimated" in summary["speech_groups"]


def test_times_are_not_shifted(run, folder):
    """Labels moved by one second must cost exactly that second at every border."""
    before = run()[0]["results"]["ours"]["overall"]
    path = folder / "annotations/json/MD_mapping.json"
    content = json.loads(path.read_text())
    for person in content["annotations"].values():
        person[A]["0"]["end"] = person[A]["1"]["start"] = 5.4  # 1 s before the expert starts
    path.write_text(json.dumps(content))
    after = run(out="moved")[0]["results"]["ours"]["overall"]
    assert before["fn"] - after["fn"] == 220 and before["tp"] == after["tp"] and before["fp"] == after["fp"]


def test_no_song_accuracy_is_invented(run, tmp_path):
    summary, files = run()
    songs = summary["song_identification"]
    assert songs["status"] == "not evaluated" and songs["accuracy"] is None and len(songs["why"]) == 2
    assert all(s["song"] is None for f in files for s in f["ours"]["segments"])
    text = (tmp_path / "out/evaluation_report.md").read_text(encoding="utf-8")
    assert "**Not measured. No accuracy is given" in text and "nan" not in text.lower().split()
    with open(tmp_path / "out/metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert not any("song" in " ".join(r.values()) for r in rows)
    f1 = [r for r in rows if r["model"] == "ours" and r["table"] == "overall" and r["metric"] == "f1"]
    assert len(f1) == 1 and float(f1[0]["value"]) == summary["results"]["ours"]["overall"]["f1"]


def test_only_the_file_that_stays_private_names_recordings(run, tmp_path):
    run()
    texts = {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "out").iterdir() if p.suffix != ".npz"}
    assert sorted(n for n, text in texts.items() if A in text or B in text) == ["per_file_results.json"]
    # The failures are there as totals. A: 9.6 s false in two segments, 3.2 s missed. B: 16 s missed, 12.8 s of it as a whole piece.
    assert "| News | 1 | 0.2 min | 2 | 6.4 s | 0.1 min | 0 | - |" in texts["evaluation_report.md"]
    assert "| Series Films | 1 | 0.0 min | 0 | - | 0.3 min | 1 | 12.8 s |" in texts["evaluation_report.md"]


def test_zip_gives_the_same_and_is_not_changed(run, folder, tmp_path):
    archive = tmp_path / "OpenBMAT.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for p in folder.rglob("*"):
            z.write(p, p.relative_to(tmp_path))
        z.writestr("OpenBMAT/.git/annotations/json/MD_mapping.json", "not the labels")
    before = archive.read_bytes()
    a, b = run()[0], run(archive, "zip")[0]
    assert a["results"] == b["results"] and a["dataset"]["audio_sha256"] == b["dataset"]["audio_sha256"]
    assert archive.read_bytes() == before
    assert sorted(p.name for p in (tmp_path / "zip").iterdir()) == [
        "evaluation_report.md", "metrics.csv", "per_file_results.json", "scores.npz", "summary.json"]


@pytest.mark.parametrize("damage, message", [
    (lambda p: p.write_bytes(b"not audio"), "AudioError"),
    (lambda p: p.unlink(), "no audio file"),
    (lambda p: sf.write(p, np.zeros(10 * 32000), 32000), "the audio lasts 10.00 s but the labels 60.00 s"),
])
def test_a_bad_recording_is_reported_and_the_rest_goes_on(run, folder, tmp_path, damage, message):
    damage(folder / "audio" / f"{A}.wav")
    summary, files = run()
    assert [f["file"] for f in files] == [B] and summary["dataset"]["recordings_evaluated"] == 1
    assert list(summary["dataset"]["failed"]) == [A] and message in summary["dataset"]["failed"][A]
    assert message in (tmp_path / "out/evaluation_report.md").read_text(encoding="utf-8")


def test_saved_scores_give_the_same_result_without_a_model(run, monkeypatch):
    first = run()
    monkeypatch.setattr(predictor, "load_model", None)
    assert run(reuse_scores=True) == first
    with pytest.raises(ValueError, match="other models or data"):
        run(reuse_scores=True, limit=1)


def test_wrong_labels_stop_the_run(folder, tmp_path):
    (tmp_path / "best.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="do not match the dataset paper"):
        S.evaluate(folder, tmp_path / "best.pt", None, tmp_path / "out")
    assert S.main(["--data", str(tmp_path / "nothing.zip")]) == 1


def test_notes_only_for_their_own_checkpoint(run, tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("## 9. Recommendations\nabout another one")
    run(notes=notes)
    report = tmp_path / "out/evaluation_report.md"
    assert "Not written yet" in report.read_text(encoding="utf-8")
    sha = json.loads((tmp_path / "out/summary.json").read_text())["models"]["ours"]["sha256"]
    notes.write_text(f"## In short\nabout {sha[:12]}\n\n## 9. Recommendations\nlisten again")
    run(notes=notes)
    text = report.read_text(encoding="utf-8")
    assert "Not written yet" not in text and text.rstrip().endswith("listen again")
    assert text.index("## In short") < text.index("## 1. Dataset") < text.index("## 9. Recommendations")


def test_matching_is_one_to_one_and_the_best():
    # One long prediction over two label segments can only match one of them.
    assert S.match([(0, 6), (6, 10)], [(0, 10)]) == [(0, 0, 0.6)]
    # A pair under IoU 0.5 is no match, and touching is not overlapping.
    assert S.match([(0, 10)], [(0, 4.9)]) == [] and S.match([(0, 10)], [(10, 20)]) == [] and S.match([], [(0, 1)]) == []
    assert S.match([(0, 10), (10, 20)], [(11, 20), (0, 10)]) == [(0, 1, 1.0), (1, 0, 0.9)]


def test_joined_music_and_kinds_of_outcome():
    answer = {"predictions": [{"start_time": 0.0, "end_time": 1.0, "condition": "music_only"},
                              {"start_time": 1.0, "end_time": 3.0, "condition": "music_and_speech"},
                              {"start_time": 3.0, "end_time": 4.0, "condition": "speech_only"},
                              {"start_time": 4.0, "end_time": 5.0, "condition": "music_only"}]}
    assert S.on_in(answer, "music") == [(0.0, 3.0), (4.0, 5.0)] and S.on_in(answer, "speech") == [(1.0, 4.0)]
    assert S.outcome((0, 10), [(1, 9)]) == ("found", 0.8, 1) and S.outcome((0, 10), [(2.5, 10)]) == ("shortened", 0.75, 1)
    assert S.outcome((0, 10), [(0, 4), (5, 12)]) == ("fragmented", 0.9, 2) and S.outcome((0, 10), [(10, 12)]) == ("missed", 0.0, 0)
