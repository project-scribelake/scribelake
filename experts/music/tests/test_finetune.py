"""The training loop, through its command line, on generated audio.

Most tests use a stand-in with the same layers but few channels, because the real
network takes seconds per step on a CPU. Only the constructor differs: forward,
frontend, BatchNorm handling and saving are the real code.
"""

import json
import math

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

from scribelake_music.model.blocks import ConvBlock, SpecAugmentation
from scribelake_music.model.mel import N_MELS, LogMelFilterBank, Spectrogram
from scribelake_music.train import finetune as T
from scribelake_music.train import mix, splits
from scribelake_music.train.detector import FORMAT, MusicSpeechDetector

RATE = 16000
NO_SCALER = torch.amp.GradScaler("cuda", enabled=False)


class SmallDetector(MusicSpeechDetector):
    def __init__(self):
        nn.Module.__init__(self)
        self.spectrogram_extractor, self.logmel_extractor = Spectrogram(), LogMelFilterBank()
        self.spec_augmenter = SpecAugmentation(16, 2, 8, 2)
        self.bn0 = nn.BatchNorm2d(N_MELS)
        # Roughly the statistics of real log-mel input, in dB.
        self.bn0.running_mean.fill_(-40.0)
        self.bn0.running_var.fill_(400.0)
        for i, (a, b) in enumerate(zip((1, 4, 4, 8, 8, 8), (4, 4, 8, 8, 8, 16)), 1):
            setattr(self, f"conv_block{i}", ConvBlock(a, b))
        self.fc1, self.fc_audioset = nn.Linear(16, 16), nn.Linear(16, 2)
        self.interpolate_ratio = 32
        self.train()

    @classmethod
    def from_panns(cls, path):
        torch.manual_seed(123)
        return cls()


def random_batch(n, seed=0, samples=64000, steps=6):
    g = torch.Generator().manual_seed(seed)
    return {"audio": 0.1 * torch.randn(n, samples, generator=g),
            "steps": torch.randint(0, 2, (n, steps, 2), generator=g).float(),
            "loss_mask": torch.randint(0, 4, (n, steps, 2), generator=g).clamp(max=1).float()}


# ------------------------------------------------------------- loss, schedule
def test_masked_bce_by_hand():
    logits = torch.tensor([[[0.0, 2.0], [math.log(3), -1.0]]])
    targets = torch.tensor([[[1.0, 1.0], [0.0, 1.0]]])
    mask = torch.tensor([[[1.0, 1.0], [1.0, 0.0]]])
    # Music: sigmoid 0.5 -> -ln 0.5; sigmoid 0.75, target 0 -> -ln 0.25. Mean of the two.
    music = (math.log(2) + math.log(4)) / 2
    speech = math.log(1 + math.exp(-2))  # only step 0 counts
    assert T.masked_bce(logits, targets, mask).item() == pytest.approx((music + speech) / 2, abs=1e-6)


def test_masked_bce_without_any_speech_step():
    logits = torch.zeros(1, 2, 2, requires_grad=True)
    mask = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    loss = T.masked_bce(logits, torch.ones(1, 2, 2), mask)
    loss.backward()
    assert loss.item() == pytest.approx(math.log(2) / 2)
    assert (logits.grad[..., 1] == 0).all() and torch.isfinite(logits.grad).all()


def test_schedule():
    f = [T.lr_factor(s, 1000, 0.05) for s in range(1000)]
    assert f[0] == pytest.approx(1 / 50) and f[49] == f[50] == 1.0
    assert f[525] == pytest.approx(0.5) and 0 < f[999] < 1e-4
    assert all(a > b for a, b in zip(f[50:], f[51:]))
    assert T.lr_factor(0, 20, 0.0) == 1.0


def test_optimizer_groups():
    model = SmallDetector()
    names = {id(p): n for n, p in model.named_parameters()}
    groups = T.make_optimizer(model, 2e-5, 1e-4, 0.01).param_groups
    found = [({names[id(p)] for p in g["params"]}, g["base_lr"], g["weight_decay"]) for g in groups]
    assert found[2] == ({"fc_audioset.weight"}, 1e-4, 0.01) and found[3] == ({"fc_audioset.bias"}, 1e-4, 0.0)
    assert "fc1.weight" in found[0][0] and found[0][1:] == (2e-5, 0.01)
    assert {"fc1.bias", "bn0.weight", "conv_block1.bn1.weight", "conv_block1.bn1.bias"} <= found[1][0]
    assert found[1][1:] == (2e-5, 0.0) and not any(".bn" in n for n in found[0][0])
    trained = set().union(*(f[0] for f in found))
    assert trained == {n for n, p in model.named_parameters() if p.requires_grad}


# ------------------------------------------------------------------- one step
def test_grad_accumulation_equals_the_full_batch():
    full = random_batch(8)
    # Very uneven masks: averaging the two halves' own means would be wrong.
    full["loss_mask"][:4, 1:, 1] = 0
    halves = [{k: v[a:a + 4] for k, v in full.items()} for a in (0, 4)]
    results = []
    for batches in ([full], halves):
        model = SmallDetector.from_panns(None).eval()  # eval: no dropout, no SpecAugment
        grads = {}
        optimizer = T.make_optimizer(model, 1e-3, 1e-3, 0.0)
        optimizer.register_step_pre_hook(lambda *_: grads.update(
            {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}))
        results.append((T.train_step(model, batches, optimizer, NO_SCALER), grads))
    (a, grads_a), (b, grads_b) = results
    assert a["loss"] == pytest.approx(b["loss"], rel=1e-5)
    assert a["grad_norm"] == pytest.approx(b["grad_norm"], rel=1e-4)
    for name in grads_a:
        assert (grads_a[name] - grads_b[name]).norm() <= 1e-4 * grads_a[name].norm() + 1e-8, name


def test_non_finite_loss_changes_nothing():
    model = SmallDetector()
    before = T.cpu_weights(model)
    before = {k: v.clone() for k, v in before.items()}
    batch = random_batch(2)
    batch["audio"][0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="loss is nan"):
        T.train_step(model, [batch], T.make_optimizer(model, 1e-3, 1e-3, 0.01), NO_SCALER)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_overflowing_gradients_with_the_scaler():
    """The fp16 path: the scaler skips such a step and we count it. Without it, the run stops."""
    batch = random_batch(2)
    for scaler in (torch.amp.GradScaler("cpu"), NO_SCALER):
        model = SmallDetector()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        optimizer = T.make_optimizer(model, 1e-3, 1e-3, 0.01)
        hook = model.fc1.weight.register_hook(lambda grad: grad * float("inf"))
        if scaler.is_enabled():
            done = T.train_step(model, [batch], optimizer, scaler)
            assert done["skipped"] and done["grad_norm"] is None and math.isfinite(done["loss"])
        else:
            with pytest.raises(FloatingPointError, match="gradient norm"):
                T.train_step(model, [batch], optimizer, scaler)
        assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
        hook.remove()
        optimizer.zero_grad()
        done = T.train_step(model, [batch], optimizer, scaler)
        assert not done["skipped"] and not torch.equal(model.fc1.weight, before["fc1.weight"])


# ----------------------------------------------------------------- best so far
def test_best_checkpoint_rule():
    def val(f1, alarms, speech=90.0):
        return {"mean_music_f1": f1, "speech_only_false_alarm_pct": alarms, "speech_f1": speech}
    base = val(60, 5.0)
    assert not T.is_new_best(val(90, 5.1), base, None)  # better F1, but more false alarms
    assert T.is_new_best(val(50, 5.0), base, None)  # equal false alarms are allowed; F1 may even be lower
    assert T.is_new_best(val(71, 4.0), base, val(70, 1.0))
    assert not T.is_new_best(val(70, 0.0), base, val(70, 1.0))  # a tie keeps the earlier one
    assert not T.is_new_best(val(99, 0.0, speech=89.9), base, None)  # worse on speech, e.g. hears it in music
    assert T.is_new_best(val(71, 0.0, speech=90.0), base, None)


# ------------------------------------------------------- the whole command line
@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A tiny MUSAN and LibriSpeech, the splits file, and frozen val and test sets."""
    base = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    t = np.arange(12 * RATE) / RATE
    musan, libri = base / "musan", base / "LibriSpeech"

    def add(path, audio):
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), audio, RATE)

    def talk():  # noise that swells and fades four times a second, never silent
        return 0.1 * rng.standard_normal(len(t)).clip(-3, 3) * (0.55 + 0.45 * np.sin(2 * np.pi * 4 * t))

    lines = []
    for i in range(6):
        chord = sum(np.sin(2 * np.pi * f * t) for f in rng.uniform(100, 2000, 4))
        add(musan / f"music/fma/music-fma-{i:04d}.wav", 0.05 * chord)
        add(musan / f"noise/free-sound/noise-free-sound-{i:04d}.wav", 0.1 * rng.standard_normal(len(t)))
        lines.append(f"music-fma-{i:04d} pop {'YN'[i % 2]} {'abcdef'[i] * 4}")
    (musan / "music/fma/ANNOTATIONS").write_text("\n".join(lines))
    add(musan / "speech/us-gov/speech-us-gov-0000.wav", talk())
    people = [(10, "train-clean-100"), (20, "dev-clean"), (30, "test-clean")]
    for speaker, subset in people:
        add(libri / f"{subset}/{speaker}/1/{speaker}-1-0000.flac", talk())
    (libri / "SPEAKERS.TXT").write_text("\n".join(f"{s} | F | {sub} | 25 | Reader {'x' * s}" for s, sub in people))
    for seed in (0, 1):
        splits.save_splits(splits.build_splits(musan, libri, seed), base / f"splits{seed}.json")
    made = splits.load_splits(base / "splits0.json")
    for split in ("val", "test"):
        mix.freeze_set(made, split, 1, 0, base / split)
    (base / "base.pth").write_bytes(b"stand-in")
    return base


@pytest.fixture
def cli(data, monkeypatch):
    monkeypatch.setattr(T, "MusicSpeechDetector", SmallDetector)

    def call(out, *extra, val="val"):
        # Later options win, so `extra` can replace any of these.
        return T.main(["--out", str(out), "--base", str(data / "base.pth"), "--splits", str(data / "splits0.json"),
                       "--val-set", str(data / val), "--device", "cpu", "--workers", "0", "--batch-size", "2",
                       "--max-steps", "4", "--eval-every", "2", "--log-every", "1", *map(str, extra)])
    return call


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def same(a, b):
    """Equal to the last bit, through nested dicts and lists."""
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


def test_interrupted_and_resumed_equals_uninterrupted(cli, tmp_path):
    whole = cli(tmp_path / "whole", "--lr", "1e-3", "--head-lr", "1e-3")
    # Stops between two validations, and once more right after one. The last part
    # uses worker processes, which must not change anything either.
    args = ("--lr", "1e-3", "--head-lr", "1e-3")
    first = cli(tmp_path / "parts", *args, "--stop-after-steps", 1)
    assert first["step"] == 1 and not first["finished"]
    torch.manual_seed(999)  # a new process would have other random states
    np.random.seed(999)
    cli(tmp_path / "parts", *args, "--resume", "--stop-after-steps", 2)
    parts = cli(tmp_path / "parts", *args, "--resume", "--workers", 2)

    a, b = read(tmp_path / "whole/last.pt"), read(tmp_path / "parts/last.pt")
    for key in ("model", "optimizer", "scaler", "rng", "step", "fixed"):
        assert same(a[key], b[key]), key
    assert a["step"] == 4 and a["optimizer"]["state"]
    for key in ("loss", "grad_norm", "lr"):
        assert a["history"]["steps"][key] == b["history"]["steps"][key]
    assert whole["val_history"] == parts["val_history"] and whole["best"] == parts["best"]
    assert [v["step"] for v in parts["val_history"]] == [0, 2, 4]
    assert parts["sessions_started_at_step"] == [0, 1, 2] and parts["finished"]
    assert parts["train_seconds"] > first["train_seconds"]

    saved = json.loads((tmp_path / "parts/metrics.json").read_text())
    assert saved["loss_history"] == parts["loss_history"] and len(saved["loss_history"]) == 4
    assert {"args", "seed", "git", "split_hash", "val_set_sha256", "gpu", "torch", "timing"} <= set(saved)
    assert not list((tmp_path / "parts").glob("*.tmp"))


@pytest.mark.parametrize("change", [("--lr", "1e-3"), ("--max-steps", "5"), ("--seed", "1"), ("--batch-size", "1"),
                                    ("--amp", "bf16"), ("--no-val",)])
def test_resume_refuses_other_settings(cli, stopped_run, capsys, change):
    before = (stopped_run / "last.pt").read_bytes()
    with pytest.raises(SystemExit) as e:
        cli(stopped_run, "--resume", *change)
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert "not continue the same run" in err and change[0][2:].replace("-", "_") in err
    assert (stopped_run / "last.pt").read_bytes() == before


@pytest.fixture(scope="module")
def stopped_run(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("run") / "r"
    with pytest.MonkeyPatch.context() as m:
        m.setattr(T, "MusicSpeechDetector", SmallDetector)
        T.main(["--out", str(out), "--base", str(data / "base.pth"), "--splits", str(data / "splits0.json"),
                "--val-set", str(data / "val"), "--device", "cpu", "--workers", "0", "--batch-size", "2",
                "--max-steps", "4", "--eval-every", "2", "--stop-after-steps", "1"])
    return out


def test_resume_refuses_other_data(cli, stopped_run, data, tmp_path, capsys):
    made = splits.load_splits(data / "splits0.json")
    mix.freeze_set(made, "val", 1, 7, tmp_path / "val_other_seed")
    with pytest.raises(SystemExit):
        cli(stopped_run, "--resume", "--val-set", tmp_path / "val_other_seed")
    assert "val_set_sha256" in capsys.readouterr().err
    other = splits.load_splits(data / "splits1.json")
    assert splits.splits_hash(other) != splits.splits_hash(made)
    mix.freeze_set(other, "val", 1, 0, tmp_path / "val_other_splits")
    with pytest.raises(SystemExit):
        cli(stopped_run, "--resume", "--splits", data / "splits1.json", "--val-set", tmp_path / "val_other_splits")
    assert "split_hash" in capsys.readouterr().err


def test_out_folder_rules(cli, stopped_run, tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli(stopped_run)
    assert "is not empty" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli(tmp_path / "new", "--resume")
    assert "there is no" in capsys.readouterr().err


def test_refuses_the_test_set_and_foreign_val_set(cli, data, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(T.E, "load_set", lambda folder: pytest.fail("the clips were opened"))
    with pytest.raises(SystemExit):
        cli(tmp_path / "a", val="test")
    assert "'test' set" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli(tmp_path / "b", "--splits", data / "splits1.json")
    assert "another splits file" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli(tmp_path / "c", val="missing")
    assert "--no-val" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def scripted_validation(monkeypatch, rows):
    """Replace the validation numbers by (mean music F1, false alarms) for steps 0, 1, 2 ..."""
    rows = iter(rows)
    real = T.M.summarise

    def fake(scores, labels, sung_by_condition):
        assert set(sung_by_condition) == set(labels)
        f1, alarms = next(rows)
        return {**real(scores, labels, sung_by_condition=sung_by_condition), "mean_music_f1": f1,
                "speech_only_false_alarm_pct": alarms, "speech_f1": 90.0}
    monkeypatch.setattr(T.M, "summarise", fake)


def test_best_checkpoint_is_the_right_step(cli, tmp_path, monkeypatch):
    # Step 1 is the best that qualifies. Step 2 has too many false alarms. So has step 3:
    # fewer than step 2, but still more than the original (step 0). Step 4 is worse.
    scripted_validation(monkeypatch, [(99, 5), (70, 5), (90, 6), (95, 5.5), (60, 1)])
    result = cli(tmp_path / "r", "--max-steps", 4, "--eval-every", 1, "--lr", "1e-3")
    assert result["best"]["step"] == 1 and result["best"]["mean_music_f1"] == 70
    best, last = read(tmp_path / "r/best.pt"), read(tmp_path / "r/last.pt")
    assert best["format"] == FORMAT and best["meta"]["step"] == 1 and best["meta"]["val"]["mean_music_f1"] == 70
    assert not same(best["model"], last["model"])
    monkeypatch.undo()
    again = SmallDetector()
    again.load_state_dict(best["model"], strict=True)


def test_no_checkpoint_qualifies(cli, tmp_path, monkeypatch, capsys):
    scripted_validation(monkeypatch, [(50, 1.0), (90, 1.1), (95, 2.0)])
    result = cli(tmp_path / "r")
    assert result["best"] is None and not (tmp_path / "r/best.pt").exists() and (tmp_path / "r/last.pt").exists()
    assert "NO CHECKPOINT QUALIFIES" in capsys.readouterr().out
    assert "NO CHECKPOINT QUALIFIES" in json.loads((tmp_path / "r/metrics.json").read_text())["best_note"]


def test_crash_between_last_and_best_is_repaired(cli, tmp_path, monkeypatch):
    scripted_validation(monkeypatch, [(50, 1.0), (60, 1.0), (55, 1.0)])
    cli(tmp_path / "r", "--stop-after-steps", 2)
    (tmp_path / "r/best.pt").unlink()
    cli(tmp_path / "r", "--resume")
    assert read(tmp_path / "r/best.pt")["meta"]["step"] == 2


def test_memory_test_without_validation(cli, tmp_path, capsys):
    result = cli(tmp_path / "r", "--no-val", "--max-steps", 7, "--batch-size", 1, "--grad-accum", 2, val="missing")
    assert result["finished"] and result["val_history"] == [] and result["best"] is None
    assert result["timing"]["steps_measured"] == 2  # 7 minus 5 warm-up steps
    assert result["timing"]["compute_s_mean"] > 0 and result["timing"]["data_wait_s_mean"] > 0
    out = capsys.readouterr().out
    assert "time per step" in out and "waiting for data" in out and "peak GPU memory: not measured" in out


def test_same_clips_per_step_with_accumulation(data):
    dataset = mix.TrainMix(splits.load_splits(data / "splits0.json"), seed=0, length=8)
    big = [b["audio"] for b in T.make_loader(dataset, 1, 2, 4, 1, 0, False)]
    small = [b["audio"] for b in T.make_loader(dataset, 1, 2, 2, 2, 0, False)]
    assert len(big) == 1 and len(small) == 2 and torch.equal(big[0], torch.cat(small))
    assert torch.equal(big[0][0], dataset[4]["audio"])


@pytest.mark.parametrize("error, code, text", [(torch.OutOfMemoryError("CUDA out of memory"), 2, "--grad-accum 2"),
                                               (FloatingPointError("the loss is nan"), 1, "step 2: the loss is nan")])
def test_errors_in_a_step(cli, tmp_path, monkeypatch, capsys, error, code, text):
    real, calls = T.train_step, []

    def fails_at_step_2(*args):
        calls.append(1)
        if len(calls) == 2:
            raise error
        return real(*args)
    monkeypatch.setattr(T, "train_step", fails_at_step_2)
    with pytest.raises(SystemExit) as e:
        cli(tmp_path / "r")
    assert e.value.code == code and text in capsys.readouterr().err
    assert read(tmp_path / "r/last.pt")["step"] == 0 and not list((tmp_path / "r").glob("*.tmp"))
