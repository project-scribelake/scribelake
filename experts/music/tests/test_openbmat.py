"""Scoring on OpenBMAT, with a small stand-in dataset in the same layout.

The stand-in audio is a constant level per segment, and the stand-in detector
returns the level it reads 5 ms after each frame. So the score of a frame is
known, and it also shows whether windows are cut and joined in the right place.
A checkpoint file holding "deaf" cannot hear levels below 0.35.
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from scribelake_music.train import evaluate as E
from scribelake_music.train import metrics as M
from scribelake_music.train import openbmat as O

CALLS = []  # number of windows in each scored batch


class StandInDetector:
    def __init__(self, deaf):
        self.deaf = deaf

    def scores(self, audio):
        assert audio.dtype == torch.float32 and audio.shape[1] == 320_000
        CALLS.append(len(audio))
        music = audio[:, (torch.arange(1001) * 320 + 160).clamp(max=319_999)]
        if self.deaf:
            music = torch.where(music < 0.35, 0.0, music)
        return torch.stack([music, torch.zeros_like(music)], dim=-1)


def segments(*parts):
    """(start, end, class) ... -> the JSON of one annotator, deliberately not in order of time."""
    return {str(i): {"start": a, "end": b, "class": c} for i, (a, b, c) in reversed(list(enumerate(parts)))}


# file: (seconds, [(start, end, level)], one label list per annotator)
FILES = {
    # Loud music for 20 s. Annotator c hears it stop 5 s early.
    "Spain_News_1": (60, [(0, 20, 0.8)],
                     [[(0, 20, "music"), (20, 60, "no-music")]] * 2 + [[(0, 15, "music"), (15, 60, "no-music")]]),
    # Quiet music (0.3) for 10 s, then 4 s of something that is not music at 0.8.
    # Annotator c alone also hears music in the first 4 s.
    # 65.5 s long, so the last window overlaps the one before.
    "France_Talk_2": (65.5, [(30, 40, 0.3), (61, 65, 0.8)],
                      [[(0, 30, "no-music"), (30, 40, "music"), (40, 65.5, "no-music")]] * 2
                      + [[(0, 4, "music"), (4, 30, "no-music"), (30, 40, "music"), (40, 65.5, "no-music")]]),
}


@pytest.fixture
def world(tmp_path, monkeypatch):
    CALLS.clear()
    data = tmp_path / "openbmat"
    (data / "annotations/json").mkdir(parents=True)
    (data / "audio/sub").mkdir(parents=True)
    people = {f"annotator_{x}": {} for x in "abc"}
    for i, (name, (seconds, levels, labels)) in enumerate(FILES.items()):
        x = np.zeros(int(seconds * 22_050), np.float32)
        for a, b, level in levels:
            x[a * 22_050:b * 22_050] = level
        sf.write(data / ("audio/sub" if i else "audio") / f"{name}.wav", x, 22_050, subtype="PCM_16")
        for who, parts in zip(people, labels):
            people[who][name] = segments(*parts)
    labels = data / "annotations/json/MD_mapping.json"
    labels.write_text(json.dumps({"agreement": {}, "annotations": people}))

    for name in ("deaf", "good"):
        (tmp_path / f"{name}.pth").write_text(name)

    def result(name, kind, music, matched, **extra):
        path = tmp_path / f"{name}.pth"
        content = {"format": E.FORMAT, "sets": {}, "table": f"| x |\n{E.OPENBMAT_BLANK}\n| y |",
                   "checkpoint": {"path": str(path), "sha256": E.sha256(path), "kind": kind},
                   "thresholds": {"music": music, "speech": 0.5, "music_matched": matched}, **extra}
        (tmp_path / f"{name}.json").write_text(json.dumps(content))

    result("deaf", "panns", 0.1, None)
    result("good", "ours", 0.2, 0.5, baseline={"sha256": E.sha256(tmp_path / "deaf.json")})

    detector = types.ModuleType("detector")
    detector.load_detector = lambda path, device: StandInDetector(Path(path).read_text() == "deaf")
    monkeypatch.setitem(sys.modules, "scribelake_music.train.detector", detector)

    def run(out="out.json", **extra):
        return O.evaluate(data, tmp_path / "deaf.json", tmp_path / "good.json", tmp_path / out,
                          **{"device": "cpu", "check_paper": False, **extra})

    def edit(path, change):
        content = json.loads(path.read_text())
        change(content)
        path.write_text(json.dumps(content))

    return types.SimpleNamespace(dir=tmp_path, data=data, labels=labels, run=run, edit=edit)


# ------------------------------------------------------------------ the numbers

def test_numbers_by_hand(world, capsys):
    result = world.run()
    b, a = result["before"]["results"], result["after"]["results"]
    # Majority: 20 s in file 1 (a and b against c) and 10 s in file 2 = 3000 frames of 12,550.
    # Both models mark the 4 s of loud non-music. Only "good" hears the 10 s at 0.3.
    assert [b["music"][k] for k in ("tp", "fp", "fn", "tn")] == [2000, 400, 1000, 9150]
    assert [a["music"][k] for k in ("tp", "fp", "fn", "tn")] == [3000, 400, 0, 9150]
    assert b["music"]["value"] == pytest.approx(100 * 4000 / 5400)
    assert a["music"]["value"] == pytest.approx(100 * 6000 / 6400)
    assert a["false_alarm"]["value"] == b["false_alarm"]["value"] == pytest.approx(100 * 400 / 9550)
    # Where all three agree, the disputed 5 s of file 1 and 4 s of file 2 do not count.
    assert [a["full_agreement"][k] for k in ("tp", "fp", "fn", "tn")] == [2500, 400, 0, 8750]
    # For annotator c those 5 s are not music, and those 4 s are.
    assert [a["annotator/annotator_c"][k] for k in ("tp", "fp", "fn", "tn")] == [2500, 900, 400, 8750]
    assert a["annotator/annotator_a"]["value"] == a["music"]["value"]
    # The matched threshold 0.5 loses the quiet music again.
    assert a["matched/music"]["value"] == b["music"]["value"]
    assert result["changes"]["music"]["value"] == pytest.approx(a["music"]["value"] - b["music"]["value"])
    assert result["changes"]["matched/music"]["value"] == 0.0
    # File 1 does not change at all, so an interval over files must include 0.
    low, high = result["changes"]["music"]["ci95"]
    assert low == 0.0 and high > result["changes"]["music"]["value"]

    # 6 windows for 60 s, 7 for 65.5 s, each scored by both models.
    assert CALLS == [7, 7, 6, 6]
    found = result["openbmat"]["agreement"]
    assert found["files"] == 2 and result["openbmat"]["left_out_pct"] == 0.0
    assert found["full_agreement_pct"] == pytest.approx((5500 / 60 + 6150 / 65.5) / 2)
    assert found["no_music_pct"] == pytest.approx([100 * 9550 / 12_550] * 2 + [100 * 9650 / 12_550])

    table = result["table"]
    assert table in capsys.readouterr().out and "not available" not in table
    assert table.startswith("| x |\n| OpenBMAT | music F1 | 74.1 (") and "\n| y |\n" in table
    c = 100 * 5000 / 6300
    mean_after = (2 * a["music"]["value"] + c) / 3
    assert f"| {mean_after:.1f} |" in next(x for x in table.splitlines() if x.startswith("| Mean over"))


def test_thresholds_and_checkpoints_come_from_the_saved_results(world):
    result = world.run()
    for k, name in (("before", "deaf"), ("after", "good")):
        saved = json.loads((world.dir / f"{name}.json").read_text())
        assert result[k]["thresholds"] == saved["thresholds"] and result[k]["checkpoint"] == saved["checkpoint"]
    # Labels that would favour another threshold change the numbers, never the thresholds.
    def all_music(content):
        for person in content["annotations"].values():
            for name, parts in person.items():
                person[name] = segments((0, FILES[name][0], "music"))
    world.edit(world.labels, all_music)
    other = world.run("other.json")
    assert other["after"]["results"]["music"]["value"] != result["after"]["results"]["music"]["value"]
    assert other["after"]["thresholds"] == result["after"]["thresholds"]


def test_saved_scores_reproduce_the_result(world):
    world.run()
    saved = json.loads((world.dir / "out.json").read_text())
    with np.load(world.dir / "out.scores.npz") as z:
        scores, labels, frames, windows, starts = (z[k] for k in ("after", "labels", "frames", "windows", "window_starts"))
        assert list(z["files"]) == sorted(FILES)
    assert frames.tolist() == [6550, 6000] and windows.tolist() == [7, 6]
    joined, w = [], 0
    for n, count in zip(frames, windows):
        joined.append(O.stitch(E.to_frames(scores[w:w + count]), starts[w:w + count], n))
        w += count
    row = saved["after"]["results"]["music"]
    assert M.counts(np.concatenate(joined), (labels == 1).sum(0) >= 2, saved["after"]["thresholds"]["music"]) \
        == tuple(row[k] for k in ("tp", "fp", "fn", "tn"))


# ----------------------------------------------------------------------- labels

def test_frames_from_segments():
    y = O.frames_from_segments(segments((0, 0.03, "Music"), (0.03, 0.05, "No Music"), (0.07, 0.1, "no_music"),
                                        (0.09, 0.1, "music")))
    # Frame k is at k * 10 ms: on from its start, off at its end. 5 and 6 have no label, 9 has two.
    assert y.tolist() == [1, 1, 1, 0, 0, -1, -1, 0, 0, -1]
    # 0.29 * 100 is 28.999999999999996 in floating point; the frame is still 29.
    assert O.frames_from_segments(segments((0, 0.29, "music"), (0.29, 0.295, "no-music"))).tolist() == [1] * 29 + [0]


@pytest.mark.parametrize("parts, message", [
    ([(0, 1, "Background Music")], "unknown class"),
    ([(1, 0.5, "music")], "impossible"),
    ([(0, float("nan"), "music")], "impossible"),
    ([], "no segments"),
])
def test_strange_segments_are_refused(parts, message):
    with pytest.raises(ValueError, match=message):
        O.frames_from_segments(segments(*parts))


def test_frames_without_three_labels_are_left_out_and_limited(world):
    def gap(seconds):
        def change(content):
            content["annotations"]["annotator_a"]["Spain_News_1"] = segments(
                (0, 20, "music"), (20 + seconds, 60, "no-music"))
        return change
    world.edit(world.labels, gap(1))  # 100 of 12,550 frames = 0.8%
    result = world.run()
    assert result["openbmat"]["left_out_pct"] == pytest.approx(100 * 100 / 12_550)
    for row in ("music", "full_agreement", "annotator/annotator_b"):
        r = result["after"]["results"][row]
        assert sum(r[k] for k in ("tp", "fp", "fn", "tn")) == 12_450 - (900 if row == "full_agreement" else 0)
    world.edit(world.labels, gap(2))  # 1.6%
    with pytest.raises(ValueError, match="no clear label"):
        world.run("b.json")


def test_wrong_label_file_is_refused(world):
    good = world.labels.read_text()
    for change, message in [
        (lambda c: c["annotations"].pop("annotator_c"), "expected 3 annotators"),
        (lambda c: c["annotations"]["annotator_c"].pop("Spain_News_1"), "did not label the same files"),
        (lambda c: c["annotations"]["annotator_b"]["Spain_News_1"]["0"].pop("class"), "cannot read the labels of Spain"),
    ]:
        world.labels.write_text(good)
        world.edit(world.labels, change)
        with pytest.raises(ValueError, match=message):
            world.run()
    assert CALLS == []


def paper(**changes):
    return {"files": 1647, "full_agreement_pct": 94.8, "no_music_pct": [50.3, 48.9, 50.0], **changes}


def test_labels_must_reproduce_the_paper(world):
    O.check_against_paper(paper())  # any order of annotators
    for wrong in ({"files": 1646}, {"full_agreement_pct": 90.0}, {"full_agreement_pct": float("nan")},
                  {"no_music_pct": [100 - x for x in (50.3, 47.0, 50.0)]}):
        with pytest.raises(ValueError, match="do not match the dataset paper"):
            O.check_against_paper(paper(**wrong))
    # The command itself always checks, and does so before any model runs.
    with pytest.raises(ValueError, match="do not match the dataset paper"):
        O.main(["--data", str(world.data), "--before", str(world.dir / "deaf.json"), "--after",
                str(world.dir / "good.json"), "--out", str(world.dir / "out.json"), "--device", "cpu"])
    assert CALLS == [] and not (world.dir / "out.json").exists()


# ------------------------------------------------------------------------ audio

def test_windows_cover_every_frame_once():
    assert O.window_starts(6000) == [0, 1000, 2000, 3000, 4000, 5000]
    assert O.window_starts(6002) == [0, 1000, 2000, 3000, 4000, 5000, 5002]
    assert O.window_starts(1000) == [0]
    with pytest.raises(ValueError, match="shorter"):
        O.window_starts(999)
    for n in (1000, 1001, 5999, 6000, 6550):
        starts = O.window_starts(n)
        # each window holds the number of the frame, plus a little that tells windows apart
        windows = np.array([np.arange(s, s + 1001) + 0.1 * i for i, s in enumerate(starts)], np.float32)
        joined = O.stitch(windows, starts, n)
        assert np.array_equal(np.floor(joined + 1e-3), np.arange(n))
        assert np.array_equal(np.round((joined - np.arange(n)) * 10), np.arange(n) // 1000)  # earlier window wins


def test_audio_and_labels_must_belong_together(world):
    path = world.data / "audio/Spain_News_1.wav"
    x, _ = sf.read(path, dtype="float32")
    (world.data / "audio/._Spain_News_1.wav").write_bytes(b"not audio")  # macOS leftovers are ignored
    world.run()
    for write, message in [
        (lambda: sf.write(path, x, 44_100), "expected mono at 22050"),
        (lambda: sf.write(path, np.stack([x, x], 1), 22_050), "expected mono at 22050"),
        (lambda: sf.write(path, x[:59 * 22_050], 22_050), "labels end at"),
        (lambda: sf.write(world.data / "audio/sub/Spain_News_1.wav", x, 22_050), "two audio files"),
        (lambda: (world.data / "audio/sub/Spain_News_1.wav").unlink() or path.unlink(), "1 files without audio"),
        (lambda: [sf.write(world.data / f"audio/{n}.wav", x, 22_050) for n in ("Spain_News_1", "extra")],
         "1 without labels"),
    ]:
        write()
        with pytest.raises(ValueError, match=message):
            world.run("b.json")
    assert not (world.dir / "b.json").exists()


def test_labels_in_milliseconds_are_noticed(world):
    def milliseconds(content):
        for person in content["annotations"].values():
            for parts in person.values():
                for s in parts.values():
                    s["start"], s["end"] = s["start"] * 1000, s["end"] * 1000
    world.edit(world.labels, milliseconds)
    with pytest.raises(ValueError, match="labels end at"):
        world.run()


# --------------------------------------------------------------- the two results

def test_only_a_matching_pair_of_results_is_accepted(world):
    good, deaf = world.dir / "good.json", world.dir / "deaf.json"
    with pytest.raises(ValueError, match="must be a fine-tuned model"):
        O.evaluate(world.data, good, deaf, world.dir / "a.json", check_paper=False)  # swapped
    world.edit(deaf, lambda c: c["thresholds"].update(music=0.9))  # changed after the comparison
    with pytest.raises(ValueError, match="must be a fine-tuned model"):
        world.run()
    world.edit(deaf, lambda c: c["thresholds"].update(music=0.1))
    (world.dir / "good.pth").write_text("deaf")
    with pytest.raises(ValueError, match="has changed"):
        world.run()
    (world.dir / "good.pth").unlink()
    with pytest.raises(FileNotFoundError, match="good.pth"):
        world.run()
    assert CALLS == []


def test_results_are_not_overwritten(world):
    world.run()
    with pytest.raises(FileExistsError):
        world.run()
    world.run(overwrite=True)
    before = (world.dir / "good.json").read_bytes()
    with pytest.raises(ValueError, match="one of the input files"):
        world.run("good.json", overwrite=True)
    assert (world.dir / "good.json").read_bytes() == before
    with pytest.raises(FileNotFoundError, match="must be the folder that holds"):
        O.evaluate(world.data / "audio", world.dir / "deaf.json", world.dir / "good.json", world.dir / "c.json")
