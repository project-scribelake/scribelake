"""Scoring on the TV-like set, with a small made-up set and detectors whose answers are known.

The audio of a clip is a constant level per second. The stand-in detector returns the
level it reads in the middle of each step as its music score. A checkpoint file holding
"eager" hears everything 0.3 louder.
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from scribelake_music.train import evaluate as E
from scribelake_music.train import evaluate_tvlike as V
from scribelake_music.train import mix as X
from scribelake_music.train import tvlike as T

STEP = 10_240  # samples of one 320 ms step


class StandInDetector:
    def __init__(self, eager):
        self.eager = eager

    def scores(self, audio):
        middle = audio[:, torch.arange(31) * STEP + STEP // 2] + 0.3 * self.eager
        steps = middle[:, torch.clamp(torch.arange(1001) // 32, max=30)]
        return torch.stack([steps, torch.full_like(steps, 0.9)], dim=-1)


def clip(condition, index, source, mic, group, levels, music=(), song=None):
    """levels: (first step, last step + 1, level). music: the same for the label."""
    audio, frames = np.zeros(320_000, np.float32), np.zeros((1001, 2), bool)
    for a, b, level in levels:
        audio[a * STEP : b * STEP] = level
    for a, b in music:
        frames[a * 32 : b * 32, 0] = True
    frames[:, 1] = True
    meta = {"condition": condition, "music_group": song, "source": source, "mic": mic, "group": group, "has_vocals": False}
    return f"{condition}_{index:04d}.wav", X.Clip(audio, frames, X.steps_from_frames(frames), None, meta)


WHERE = [("notsofar", "far", "room1"), ("notsofar", "far", "room2"), ("ami", "close", "room3"), ("ami", "far", "room3"),
         ("voxpopuli", "close", "speaker4"), ("dipco", "close", "party5"), ("dipco", "far", "party6")]


@pytest.fixture
def world(tmp_path, monkeypatch):
    clips = []
    for i, where in enumerate(WHERE):
        # Room 1 has 10 steps at 0.3: above 0.5 only for the eager detector.
        clips.append(clip("speech_only", i, *where, [(0, 10, 0.3)] if i == 0 else []))
        for condition in T.MIXES:
            # A song of 10 steps. It is too quiet for the careful detector in the last mix.
            level = 0.3 if condition == "music_much_quieter" else 0.8
            clips.append(clip(condition, i, *where, [(5, 15, level)], [(5, 15)], f"song{i % 3}"))
    for i, mic in enumerate(["close", "far"]):
        clips.append(clip("real_music", i, "dipco", mic, f"party{i}", [(0, 31, 0.8 if i else 0.1)], [(0, 31)]))
    X.write_set(tmp_path / "set", clips, {"split": "val", "conditions": list(T.CONDITION_ORDER), "splits_hash": "S"})

    for name in ("careful", "eager"):
        (tmp_path / f"{name}.pth").write_text(name)

    def result(name, kind, **thresholds):
        path = tmp_path / f"{name}.pth"
        content = {"format": E.FORMAT, "sets": {}, "splits_hash": "S", "thresholds": {"speech": 0.5, **thresholds},
                   "checkpoint": {"path": str(path), "sha256": E.sha256(path), "kind": kind}}
        if kind != "panns":
            content["baseline"] = {"sha256": E.sha256(tmp_path / "careful.json")}
        (tmp_path / f"{name}.json").write_text(json.dumps(content))
        return tmp_path / f"{name}.json"

    before = result("careful", "panns", music=0.5, music_matched=None)
    after = result("eager", "ours", music=0.5, music_matched=0.65)
    fake = types.ModuleType("scribelake_music.train.detector")
    fake.load_detector = lambda path, device: StandInDetector(Path(path).read_text() == "eager")
    monkeypatch.setitem(sys.modules, "scribelake_music.train.detector", fake)
    return types.SimpleNamespace(set=tmp_path / "set", before=before, after=after, out=tmp_path / "out" / "tv.json",
                                 tmp=tmp_path)


def run(w, **more):
    return V.evaluate(w.set, w.before, w.after, w.out, device="cpu", batch_size=4, **more)


def test_rows_are_what_they_say(world):
    saved = run(world)
    assert json.loads(world.out.read_text(encoding="utf-8")) == E._json_safe(saved)
    before, after = saved["before"]["results"], saved["after"]["results"]
    # 10 of the 31 steps of one clip; the last step covers 41 frames, all others 32.
    assert before["talk"]["value"] == 0 and before["talk"]["metric"] == "false_alarm"
    assert after["talk"]["value"] == pytest.approx(100 * 320 / (7 * 1001))
    assert after["talk/notsofar"]["value"] == pytest.approx(100 * 320 / (2 * 1001))
    assert after["talk/ami/close"]["value"] == after["talk/voxpopuli"]["value"] == after["talk/dipco/far"]["value"] == 0
    assert after["matched/talk"]["value"] == 0  # 0.3 + 0.3 is below the raised threshold
    # The careful detector misses the quiet song, the eager one finds everything.
    assert [round(before[c]["value"], 6) for c in T.MIXES] == [100, 100, 0]
    assert [round(after[c]["value"], 6) for c in T.MIXES] == [100, 100, 100]
    assert saved["before"]["mean_music_f1"] == {"": pytest.approx(200 / 3)}
    assert saved["after"]["mean_music_f1"] == {"": 100, "matched/": pytest.approx(200 / 3)}
    # Real music: one party at 0.8, one at 0.1. All of it counts, there is no F1.
    assert before["real_music"]["value"] == after["real_music"]["value"] == 50
    assert (after["real_music/close"]["value"], after["real_music/far"]["value"]) == (0, 100)
    assert before["speech"]["value"] == 100 and before["speech"]["metric"] == "f1"


def test_changes_and_intervals(world):
    saved = run(world)
    changes, after = saved["changes"], saved["after"]
    assert changes["talk"]["value"] == pytest.approx(after["results"]["talk"]["value"])
    assert changes["matched/music_much_quieter"]["value"] == 0
    low, high = after["results"]["talk"]["ci95"]
    assert low == 0 and high > after["results"]["talk"]["value"]  # one room of seven decides everything
    # Drawn by people and room, not by clip: the two clips of room3 always go together.
    assert after["per_clip"]["talk"]["groups"] == [w[2] for w in WHERE]
    assert after["per_clip"]["music_equal"]["songs"] == [f"song{i % 3}" for i in range(7)]
    assert after["per_clip"]["talk"]["songs"] is None


def test_wider_interval_is_reported():
    narrow, wide = ["a"] * 6, list("abcdef")
    counts = np.array([[100, 0, 0, 900], [0, 0, 100, 900]] * 3)
    ci = V._widest(E.M.bootstrap_ci, counts, groupings=[narrow, wide], seed=0, statistic="f1")
    assert ci == list(E.M.bootstrap_ci(counts, wide, 0, "f1")) and ci[1] - ci[0] > 10


def test_thresholds_this_set_would_choose(world):
    chosen = run(world)["chosen_here"]
    original, chosen = chosen["before"], chosen["after"]
    # Careful scores: quiet song 0.3, and 0.3 in the talk too.
    assert list(original) == ["best_f1"] and original["best_f1"]["threshold"] == pytest.approx(0.3)
    assert original["best_f1"]["mean_music_f1"] == 100
    # Eager scores: talk 0.3 and 0.6, quiet song 0.6, loud ones 1.1.
    assert chosen["best_f1"]["threshold"] == pytest.approx(0.6)
    assert chosen["best_f1"]["mean_music_f1"] == 100 and chosen["best_f1"]["talk_marked_as_music_pct"] > 4
    # The original has no false alarm in talk, and neither has the threshold in use: keep it.
    assert chosen["as_original"] == {"threshold": 0.65, "talk_marked_as_music_pct": 0, "mean_music_f1": pytest.approx(200 / 3)}


def test_table_shows_the_threshold_in_use(world):
    table = run(world)["table"]
    assert "| **All talk without music** | % marked as music | 0.0 (0.0 to 0.0) | 0.0 (0.0 to 0.0) | +0.0" in table
    assert "| Mean of these three | music F1 | 66.7 | 66.7 | |" in table
    assert "0.6000 instead of 0.6500" in table and "0.3000 instead of 0.5000" in table and table.count("(DiPCo)") == 2


def test_scores_are_kept(world):
    run(world)
    with np.load(E.scores_path(world.out)) as z:
        assert z["after"].shape == (30, 31, 2) and z["labels"].shape == (30, 1001, 2)
        assert list(z["clips"][:2]) == ["speech_only_0000.wav", "music_louder_0000.wav"]
        np.testing.assert_allclose(z["after"][0, :, 0], [0.6] * 10 + [0.3] * 21, atol=1e-6)


def test_wrong_input_is_refused(world):
    run(world)
    with pytest.raises(FileExistsError):
        run(world)
    run(world, overwrite=True)
    other = json.loads(world.after.read_text())
    world.after.write_text(json.dumps({**other, "splits_hash": "another"}))
    with pytest.raises(ValueError, match="another splits file"):
        run(world, overwrite=True)
    world.after.write_text(json.dumps(other))
    (world.tmp / "eager.pth").write_text("changed")
    with pytest.raises(ValueError, match="has changed"):
        run(world, overwrite=True)
    (world.tmp / "eager.pth").write_text("eager")
    with open(world.set / "speech_only_0000.wav", "r+b") as f:
        f.seek(5000)
        f.write(b"\x01")
    with pytest.raises(ValueError, match="changed after freezing"):
        run(world, overwrite=True)
