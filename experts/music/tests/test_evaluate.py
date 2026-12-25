"""The whole evaluate command, with stand-in clips and a stand-in detector.

The stand-in audio carries the "scores" itself: in each 320 ms step, sample 0
holds the music score and sample 5120 the speech score. The stand-in detector
just reads them back, so every expected number can be worked out by hand.
A checkpoint file holding "deaf" cannot hear music scores below 0.35.
"""

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from scribelake_music.train import evaluate as E
from scribelake_music.train import metrics as M

STEP_SAMPLES = 320 * 32
CALLS = []  # which split was opened or scored, in order


@dataclass
class StandInClip:
    path: Path
    condition: str
    frames: np.ndarray
    music_group: str
    steps: np.ndarray  # [31, 2]

    def audio(self):
        x = np.zeros(320_000, np.float32)
        starts = np.arange(31) * STEP_SAMPLES
        x[starts], x[starts + STEP_SAMPLES // 2] = self.steps[:, 0], self.steps[:, 1]
        return x


class StandInDetector:
    def __init__(self, deaf):
        self.deaf = deaf

    def scores(self, audio):
        assert audio.dtype == torch.float32 and not torch.is_autocast_enabled("cpu")
        CALLS.append("scored")
        starts = torch.arange(31) * STEP_SAMPLES
        steps = torch.stack([audio[:, starts], audio[:, starts + STEP_SAMPLES // 2]], dim=-1)
        if self.deaf:
            steps[..., 0] = torch.where(steps[..., 0] < 0.35, 0.0, steps[..., 0])
        return steps[:, torch.arange(1001).div(32, rounding_mode="floor").clamp(max=30)]


def make_set(split):
    """Two clips per condition. Music plays in steps 0-15 (frames 0-511)."""
    clips = []
    for c in M.ALL_CONDITIONS:
        for k in range(2):
            frames = np.zeros((1001, 2), bool)
            steps = np.full((31, 2), 0.1, np.float32)
            if c in M.MUSIC_CONDITIONS:
                frames[:512, 0] = True
                # the very quiet music only gets 0.3; the rest 0.8
                steps[:16, 0] = 0.3 if c == "music_quiet_alone" else 0.8
            if c == "speech_only":
                steps[:4, 0] = 0.32  # false alarms of a model that listens below 0.35
            if c not in ("noise_only", "music_quiet_alone"):
                frames[:, 1] = True
                steps[:, 1] = 0.9
            group = f"{split}-song{k}" if c in M.MUSIC_CONDITIONS else None
            clips.append(StandInClip(Path(split) / f"{c}_{k}.wav", c, frames, group, steps))
    return clips


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Folders, checkpoints, and stand-ins in place of mix.py and detector.py."""
    CALLS.clear()
    sets = {s: make_set(s) for s in ("val", "test")}
    for s in sets:
        (tmp_path / s).mkdir()
        (tmp_path / s / "set.json").write_text(json.dumps({"split": s}))
    (tmp_path / "deaf.pth").write_text("deaf")
    (tmp_path / "good.pth").write_text("good")

    def load_frozen(path):
        CALLS.append(f"opened {Path(path).name}")
        return sets[Path(path).name]

    mix, detector = types.ModuleType("mix"), types.ModuleType("detector")
    mix.load_frozen = load_frozen
    detector.load_detector = lambda path, device: StandInDetector(Path(path).read_text() == "deaf")
    monkeypatch.setitem(sys.modules, "scribelake_music.train.mix", mix)
    monkeypatch.setitem(sys.modules, "scribelake_music.train.detector", detector)

    def run(checkpoint, out, *extra):
        return E.main(["--checkpoint", str(tmp_path / f"{checkpoint}.pth"), "--val", str(tmp_path / "val"),
                       "--test", str(tmp_path / "test"), "--out", str(tmp_path / out),
                       "--batch-size", "5", "--device", "cpu", *map(str, extra)])

    return types.SimpleNamespace(dir=tmp_path, sets=sets, run=run)


def test_baseline_run(world, capsys):
    result = world.run("deaf", "runs/baseline.json")
    saved = json.loads((world.dir / "runs/baseline.json").read_text())
    assert saved == json.loads(json.dumps(E._json_safe(result)))

    # The deaf model scores the quiet music 0 and everything else 0.8 or 0.1 -> 0.
    # t = .8: three conditions F1 100, quiet F1 0 -> mean 75.
    # t = 0: everything marked, 2*512/(1001+512) = 67.7 -> worse. So .8 is chosen.
    assert saved["thresholds"]["music"] == pytest.approx(0.8)
    assert saved["thresholds"]["music_matched"] is None
    rows = saved["test"]["results"]
    assert rows["music_louder"]["value"] == 100.0 and rows["music_quiet_alone"]["value"] == 0.0
    assert rows["speech_only"]["value"] == 0.0 and rows["speech"]["value"] == 100.0
    assert saved["test"]["summary"]["mean_music_f1"] == 75.0
    assert saved["sets"]["test"]["clips"] == {c: 2 for c in M.ALL_CONDITIONS}
    assert saved["sets"]["test"]["distinct_music_groups"]["music_equal"] == 2
    assert saved["sets"]["test"]["distinct_music_groups"]["speech_only"] == 0
    assert saved["checkpoint"]["sha256"] == E.sha256(world.dir / "deaf.pth")
    assert {"date", "git", "device", "gpu", "seed", "torch"} <= set(saved)

    table = capsys.readouterr().out
    assert "| Music louder than speech | music F1 | 100.0 (100.0 to 100.0) |  |  |" in table
    assert "| OpenBMAT | music F1 | not available | not available | |" in table
    assert "| False alarms, speech only | % of time | 0.0 (0.0 to 0.0) |  |  |" in table


def test_before_after_table(world, capsys):
    world.run("deaf", "baseline.json")
    capsys.readouterr()
    after = world.run("good", "ours.json", "--baseline-json", world.dir / "baseline.json")
    # The good model hears the quiet music at 0.3 -> threshold .3, F1 100 everywhere.
    # False alarms: 0.32 >= 0.3 in 4 of 31 steps = 128 of 1001 frames = 12.79%.
    assert after["thresholds"]["music"] == pytest.approx(0.3)
    assert after["test"]["results"]["speech_only"]["value"] == pytest.approx(12800 / 1001)
    # The baseline has 0% false alarms, so the matched threshold is just above .32.
    # Then the quiet music (0.3) is lost again: the gain was only a looser threshold.
    # (float32 stores .32 as .31999999, so compare with the stored score.)
    assert float(np.float32(0.32)) < after["thresholds"]["music_matched"] < 0.3201
    rows = after["test"]["results"]
    assert rows["matched/speech_only"]["value"] == 0.0
    assert rows["matched/music_quiet_alone"]["value"] == 0.0
    assert rows["matched/music_louder"]["value"] == 100.0
    assert after["changes"]["music_quiet_alone"] == {"value": 100.0, "ci95": [100.0, 100.0]}

    out = capsys.readouterr().out
    assert after["table"] in out
    assert json.loads((world.dir / "ours.json").read_text())["table"] == after["table"]
    assert ("| Very quiet music alone | music F1 | 0.0 (0.0 to 0.0) | 100.0 (100.0 to 100.0) "
            "| +100.0 (+100.0 to +100.0) |") in out
    assert "| False alarms, speech only | % of time | 0.0 (0.0 to 0.0) | 12.8 (12.8 to 12.8) |" in out
    assert ("| *Extra, matched false alarms:* very quiet music alone | music F1 | 0.0 (0.0 to 0.0) "
            "| 0.0 (0.0 to 0.0) | +0.0 (+0.0 to +0.0) |") in out


def test_test_set_cannot_change_the_thresholds(world):
    first = world.run("good", "a.json")
    # Test is opened only after all validation clips are scored (12 clips / 5 = 3 batches).
    assert CALLS == ["opened val"] + ["scored"] * 3 + ["opened test"] + ["scored"] * 3
    rng = np.random.default_rng(0)
    for clip in world.sets["test"]:  # wreck the test scores and labels
        clip.steps = rng.random((31, 2)).astype(np.float32)
        if clip.condition in M.MUSIC_CONDITIONS:
            clip.frames = rng.random((1001, 2)) < 0.5
    second = world.run("good", "b.json")
    assert second["thresholds"] == first["thresholds"]
    assert second["val"] == first["val"]
    assert second["test"]["summary"] != first["test"]["summary"]


def test_other_frozen_sets_are_refused(world):
    world.run("deaf", "baseline.json")
    (world.dir / "test/set.json").write_text('{"split": "another test set"}')
    with pytest.raises(ValueError, match="different frozen test set"):
        world.run("good", "ours.json", "--baseline-json", world.dir / "baseline.json")
    assert not (world.dir / "ours.json").exists()


def test_overwrite_is_refused(world):
    world.run("deaf", "baseline.json")
    before = (world.dir / "baseline.json").read_bytes()
    with pytest.raises(FileExistsError):
        world.run("good", "baseline.json")
    # Even --overwrite may not replace the baseline that is being compared with.
    with pytest.raises(ValueError, match="baseline"):
        world.run("good", "baseline.json", "--overwrite", "--baseline-json", world.dir / "baseline.json")
    assert (world.dir / "baseline.json").read_bytes() == before
    world.run("good", "baseline.json", "--overwrite")
    assert (world.dir / "baseline.json").read_bytes() != before


def test_saved_scores_and_counts_reproduce_the_result(world):
    result = world.run("good", "a.json")
    saved = json.loads((world.dir / "a.json").read_text())
    with np.load(world.dir / "a.scores.npz") as z:
        steps, labels = z["test/speech_only/scores"], z["test/speech_only/labels"]
    assert steps.shape == (2, 31, 2) and steps.dtype == np.float32
    fresh = M.counts(E.to_frames(steps)[..., 0], labels[..., 0], saved["thresholds"]["music"])
    row, clips = saved["test"]["results"]["speech_only"], saved["test"]["per_clip"]["speech_only"]
    assert fresh == (row["tp"], row["fp"], row["fn"], row["tn"])
    assert list(M.bootstrap_ci(clips["counts"], clips["groups"], result["seed"], "false_alarm")) == row["ci95"]


def test_scores_that_are_not_steps_are_kept_whole():
    s = np.random.default_rng(0).random((2, 1001, 2)).astype(np.float32)
    assert E.to_steps(s) is s and E.to_frames(s) is s


def test_shared_music_and_missing_conditions_are_refused(world):
    world.sets["test"][0].music_group = "val-song0"
    with pytest.raises(ValueError, match="share music"):
        world.run("good", "a.json")
    world.sets["val"][:] = [c for c in world.sets["val"] if c.condition != "noise_only"]
    with pytest.raises(ValueError, match="expected conditions"):
        world.run("good", "a.json")


def test_openbmat_is_not_implemented(world):
    with pytest.raises(NotImplementedError, match="until access is approved"):
        world.run("good", "a.json", "--openbmat", "some/folder")
