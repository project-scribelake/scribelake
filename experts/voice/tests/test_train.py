"""Fast tests for the fine-tuning pipeline. No downloads: fake LibriSpeech is generated."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from scribelake_voice.model.mel import log_mel_spectrogram
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import ArchOptions, ModelDimensions, Whisper, load_whisper
from scribelake_voice.train.data import (
    SAMPLE_RATE, BatchBuilder, BatchConfig, LibriSpeech, mix_noise, synthetic_music, synthetic_noise,
)
from scribelake_voice.train import finetune
from scribelake_voice.train.finetune import IGNORE, build_labels, compute_loss, prepare_ahead, save_checkpoint
from scribelake_voice.train.speed import use_full_speed

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "weights" / "base.en.pt"
needs_weights = pytest.mark.skipif(not WEIGHTS.exists(), reason="base.en weights not downloaded")


@pytest.fixture(scope="module")
def fake_librispeech(tmp_path_factory):
    root = tmp_path_factory.mktemp("ls")
    rng = np.random.default_rng(0)
    chapter = root / "1" / "2"
    chapter.mkdir(parents=True)
    lines = []
    for k in range(12):
        n = int(rng.uniform(1.0, 5.0) * SAMPLE_RATE)
        sf.write(str(chapter / f"1-2-{k:04d}.flac"), (0.1 * rng.standard_normal(n)).astype(np.float32), SAMPLE_RATE)
        lines.append(f"1-2-{k:04d} HELLO WORLD NUMBER {k}")
    (chapter / "1-2.trans.txt").write_text("\n".join(lines))
    return LibriSpeech(root)


def test_librispeech_reader_lowercases(fake_librispeech):
    assert len(fake_librispeech) == 12
    assert fake_librispeech.texts[3] == "hello world number 3"


@pytest.mark.parametrize("snr", [-5, 0, 10, 20])
def test_mix_noise_hits_requested_snr(snr):
    rng = np.random.default_rng(1)
    speech = (0.05 * rng.standard_normal(32000)).astype(np.float32)
    noise = synthetic_noise("pink", 32000, rng)
    mixed = mix_noise(speech, noise, snr)
    assert mixed.dtype == np.float32 and np.abs(mixed).max() <= 1.0
    residual = mixed - speech
    got = 10 * np.log10(np.mean(speech.astype(np.float64) ** 2) / np.mean(residual.astype(np.float64) ** 2))
    assert abs(got - snr) < 0.5


@pytest.mark.parametrize("kind", ["white", "pink", "brown", "babble"])
def test_synthetic_noise_length_and_finite(kind, fake_librispeech):
    x = synthetic_noise(kind, 40000, np.random.default_rng(2), fake_librispeech)
    assert x.shape == (40000,) and np.isfinite(x).all() and x.std() > 0


def test_synthetic_music_length_and_finite():
    x = synthetic_music(50000, np.random.default_rng(3))
    assert x.shape == (50000,) and np.isfinite(x).all()


def test_variable_batch_exact_length_and_joined_text(fake_librispeech):
    cfg = BatchConfig(batch_size=3, length_mode="variable", length_range=(6.0, 9.0))
    b = BatchBuilder(fake_librispeech, cfg, seed=5)
    batch = b.build(0)
    assert batch.audio.shape[0] == 3 and batch.audio.dtype == np.float32
    assert batch.audio.shape[1] > 0 and np.abs(batch.audio).max() <= 1.0
    for text in batch.texts:
        assert text.startswith("hello world number")
        assert text.count("hello world number") >= 1
    # deterministic given the seed, different for another step
    assert np.array_equal(batch.audio, BatchBuilder(fake_librispeech, cfg, seed=5).build(0).audio)
    assert not np.array_equal(batch.audio, b.build(1).audio)
    # exact requested length: re-derive it from the same random stream
    rng = np.random.default_rng([5, 0])
    assert batch.audio.shape[1] == int(round(rng.uniform(6.0, 9.0) * SAMPLE_RATE))


def test_glued_clips_do_not_keep_reusing_the_shortest_recordings():
    """One very short recording among many must not end up in a large share of the clips."""
    rng = np.random.default_rng(0)

    class Lengths:  # stands in for LibriSpeech: only lengths matter here
        lengths = np.concatenate([[int(1.4 * SAMPLE_RATE)], rng.uniform(2, 16, 999) * SAMPLE_RATE]).astype(np.int64)
        texts = [str(i) for i in range(1000)]

        def audio(self, i):
            return np.zeros(self.lengths[i], dtype=np.float32)

    glue = BatchBuilder(Lengths(), BatchConfig(length_mode="variable"))
    clips = [glue._concat_to_length(int(rng.uniform(10, 60) * SAMPLE_RATE), rng)[1].split() for _ in range(400)]
    with_shortest = sum("0" in clip for clip in clips)
    print("clips with the shortest recording:", with_shortest)
    assert with_shortest < 0.05 * len(clips)


def test_fixed30_batch(fake_librispeech):
    b = BatchBuilder(fake_librispeech, BatchConfig(batch_size=2, length_mode="fixed30"), seed=0)
    assert b.build(0).audio.shape == (2, 30 * SAMPLE_RATE)


def test_label_masking_ignores_prompt():
    tok = get_tokenizer()
    inputs, targets = build_labels(tok, ["hello there", "hi"])
    prompt = list(tok.sot_sequence_including_notimestamps)
    assert inputs[0, : len(prompt)].tolist() == prompt
    assert (targets[:, : len(prompt) - 1] == IGNORE).all()
    # first real target is the first text token; last real target is eot
    first_text = tok.encode(" hello there")[0]
    assert targets[0, len(prompt) - 1].item() == first_text
    n0 = len(prompt) + len(tok.encode(" hello there"))
    assert targets[0, n0 - 1].item() == tok.eot
    # padding of the shorter row is ignored in the loss
    assert targets[1, -1].item() == IGNORE
    # truncation to context
    long_in, _ = build_labels(tok, ["word " * 1000], n_ctx=448)
    assert long_in.shape[1] == 448


@pytest.mark.parametrize("ahead", [0, 1, 3, 50])
def test_prepare_ahead_keeps_order_and_content(ahead, fake_librispeech):
    cfg = BatchConfig(batch_size=1, length_mode="variable", length_range=(2.0, 6.0))
    build = BatchBuilder(fake_librispeech, cfg, seed=1).build
    got = list(prepare_ahead(build, 5, 12, ahead))
    assert len(got) == 7
    for i, batch in enumerate(got):
        expected = build(5 + i)
        assert np.array_equal(batch.audio, expected.audio) and batch.texts == expected.texts


def test_prepare_ahead_reports_errors_of_the_background_thread():
    def broken(i):
        if i == 2:
            raise ValueError("bad file")
        return i

    it = prepare_ahead(broken, 0, 5, ahead=4)
    assert [next(it), next(it)] == [0, 1]
    with pytest.raises(ValueError, match="bad file"):
        next(it)


def test_saving_waits_for_a_file_that_is_briefly_in_use(tmp_path, monkeypatch):
    real, tries = finetune.os.replace, []

    def busy_twice(a, b):
        tries.append(1)
        if len(tries) <= 2:
            raise PermissionError("in use")
        real(a, b)

    monkeypatch.setattr(finetune.os, "replace", busy_twice)
    monkeypatch.setattr(finetune.time, "sleep", lambda s: None)
    finetune.save_atomic({"x": 1}, tmp_path / "m.pt")
    assert torch.load(tmp_path / "m.pt") == {"x": 1} and len(tries) == 3


def test_full_speed_is_accepted_on_windows_and_harmless_elsewhere():
    assert use_full_speed() is (sys.platform == "win32")


@needs_weights
def test_checkpoint_round_trip_identical_logits(tmp_path):
    model = load_whisper(WEIGHTS)
    path = tmp_path / "ck.pt"
    save_checkpoint(model, path, {"note": "test"})
    again = load_whisper(path)
    mel = log_mel_spectrogram(np.random.default_rng(0).standard_normal(3 * SAMPLE_RATE).astype(np.float32) * 0.05)[None]
    tokens = torch.tensor([[50257, 50362, 464]])
    for m in (model, again):
        m.encoder.variable_length = True
    with torch.no_grad():
        assert torch.equal(model(mel, tokens), again(mel, tokens))


@needs_weights
def test_tiny_overfit_loss_goes_down():
    torch.manual_seed(0)
    model = load_whisper(WEIGHTS)
    model.encoder.variable_length = True
    model.encoder.freeze_layers(6)  # keep it fast: train only the decoder + last encoder blocks
    model.train()
    tok = get_tokenizer()
    rng = np.random.default_rng(0)
    audio = (0.05 * rng.standard_normal(3 * SAMPLE_RATE)).astype(np.float32)  # 3 s
    mel = log_mel_spectrogram(audio)[None]
    inputs, targets = build_labels(tok, ["the quick brown fox jumps"])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    losses = []
    for _ in range(6):
        loss = compute_loss(model, mel, inputs, targets)
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.1, losses


@needs_weights
def test_resumed_run_equals_uninterrupted_run(fake_librispeech, tmp_path, monkeypatch):
    root = str(fake_librispeech.root)

    def args(out, *extra):
        return ["--train-root", root, "--val-root", root, "--out", str(tmp_path / out), "--device", "cpu",
                "--length-mode", "variable", "--length-range", "2", "4", "--batch-size", "1", "--grad-accum", "2",
                "--max-steps", "4", "--eval-every", "2", "--val-batches", "1", "--log-every", "3", *extra]

    whole = finetune.main(args("whole"))

    # Stop a second run in the middle of step 4 (after the save at step 2).
    real, calls = finetune.compute_loss, []

    def stops(*a):
        calls.append(1)
        if len(calls) == 9:  # 1 validation + 2 steps x 2 + 1 validation + step 3 (2 calls), then step 4
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(finetune, "compute_loss", stops)
    with pytest.raises(KeyboardInterrupt):
        finetune.main(args("stopped"))
    monkeypatch.setattr(finetune, "compute_loss", real)

    with pytest.raises(SystemExit, match="--resume"):  # never overwrite a run by accident
        finetune.main(args("stopped"))
    with pytest.raises(ValueError, match="lr was"):  # nor continue it with other settings
        finetune.main(args("stopped", "--resume", "--lr", "1e-3"))
    resumed = finetune.main(args("stopped", "--resume"))

    assert [m["loss"] for m in resumed["train"]] == [m["loss"] for m in whole["train"]]
    assert resumed["val"] == whole["val"]
    a, b = (load_whisper(tmp_path / d / "model.pt").state_dict() for d in ("whole", "stopped"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    start = load_whisper(WEIGHTS).state_dict()
    assert any(not torch.equal(a[k], start[k]) for k in a)  # and it did train


def small_run(base, root, out, *extra, arch=None):
    """A few training steps with a tiny random model, so no weights are needed."""
    if not base.exists():
        torch.manual_seed(0)
        model = Whisper(ModelDimensions(80, 1500, 32, 2, 1, 51864, 448, 32, 2, 1), arch)
        torch.nn.init.normal_(model.decoder.positional_embedding, std=0.02)
        save_checkpoint(model, base)
    return finetune.main(["--base", str(base), "--train-root", str(root), "--val-root", str(root), "--out", str(out),
                          "--device", "cpu", "--length-mode", "variable", "--length-range", "2", "4", "--batch-size",
                          "2", "--grad-accum", "2", "--max-steps", "4", "--eval-every", "2", "--val-batches", "1",
                          "--log-every", "2", *extra])


@pytest.mark.parametrize("given, missing", [
    (["--music-dir", "--noise-dir"], "no --val-music-dir and --val-noise-dir,"),
    (["--music-dir", "--noise-dir", "--val-noise-dir"], "no --val-music-dir,"),
    (["--music-dir", "--val-music-dir"], None), ([], None)])
def test_validation_on_training_sounds_gives_one_warning(fake_librispeech, tmp_path, capsys, given, missing):
    sounds = str(fake_librispeech.root)  # any audio files will do
    small_run(tmp_path / "base.pt", fake_librispeech.root, tmp_path / "out", *(x for g in given for x in (g, sounds)))
    warnings = [line for line in capsys.readouterr().out.splitlines() if "WARNING" in line]
    assert len(warnings) == (missing is not None) and all(missing in line for line in warnings)


@pytest.mark.parametrize("layers, frozen", [("0", ()), ("1", ("encoder.conv1.", "encoder.conv2.", "encoder.blocks.0."))])
def test_only_the_layers_asked_for_stay_unchanged(fake_librispeech, tmp_path, layers, frozen):
    small_run(tmp_path / "base.pt", fake_librispeech.root, tmp_path / "run", "--freeze-encoder-layers", layers,
              "--lr", "1e-3")
    start, end = (load_whisper(p).state_dict() for p in (tmp_path / "base.pt", tmp_path / "run" / "model.pt"))
    same = {k for k in start if torch.equal(start[k], end[k])}
    fixed = "encoder.positional_embedding"  # a formula, never trained
    assert same == {fixed} | {k for k in start if frozen and k.startswith(frozen)}


def test_ctc_head_trains_and_both_losses_are_logged(fake_librispeech, tmp_path):
    m = small_run(tmp_path / "base.pt", fake_librispeech.root, tmp_path / "E", "--ctc-weight", "0.3")
    for row in m["train"] + m["val"]:
        assert row["loss"] == pytest.approx(row["text_loss"] + 0.3 * row["ctc_loss"])
    assert m["val"][-1]["ctc_loss"] < m["val"][0]["ctc_loss"]
    assert load_whisper(tmp_path / "E" / "model.pt").arch == ArchOptions(ctc_head=True)

    # Off: no head and no extra numbers. The step 0 loss of the text part is the same.
    off = small_run(tmp_path / "base.pt", fake_librispeech.root, tmp_path / "B")
    assert load_whisper(tmp_path / "B" / "model.pt").ctc_head is None
    assert set(off["val"][0]) == {"step", "loss"} and off["val"][0]["loss"] == m["val"][0]["text_loss"]


def test_saved_ctc_head_is_the_trained_one(fake_librispeech, tmp_path):
    # A base that already has rotary positions: they must survive adding the head.
    arch = ArchOptions(positions="rope", rope_mix=1.0)
    small_run(tmp_path / "D.pt", fake_librispeech.root, tmp_path / "G", "--ctc-weight", "0.3", "--positions", "rope",
              arch=arch)
    saved = load_whisper(tmp_path / "G" / "model.pt")
    assert saved.arch == ArchOptions(ctc_head=True, positions="rope", rope_mix=1.0)
    start = load_whisper(tmp_path / "D.pt")
    start.add_layer("ctc_head", 0)  # 0 = the default --seed
    for name, value in saved.ctc_head.state_dict().items():
        assert not torch.equal(value, start.ctc_head.state_dict()[name]), name


def test_ctc_head_from_the_base_checkpoint_goes_on_from_there(fake_librispeech, tmp_path, monkeypatch):
    small_run(tmp_path / "base.pt", fake_librispeech.root, tmp_path / "E", "--ctc-weight", "0.3")
    first = small_run(tmp_path / "E" / "model.pt", fake_librispeech.root, tmp_path / "E2", "--ctc-weight", "0.3")
    before = json.loads((tmp_path / "E" / "metrics.json").read_text())
    assert first["val"][0] == {**before["val"][-1], "step": 0}  # nothing was reset


def test_each_group_has_its_own_learning_rate_and_clipping(fake_librispeech, tmp_path, monkeypatch):
    clipped, real = [], torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda p, m: clipped.append(len(p)) or real(p, m))
    small_run(tmp_path / "base.pt", fake_librispeech.root, tmp_path / "E", "--ctc-weight", "0.3", "--warmup-steps", "0")
    whisper, head = torch.load(tmp_path / "E" / "state.pt", weights_only=False)["optimizer"]["param_groups"]
    assert len(head["params"]) == 2 and clipped == [len(whisper["params"]), 2] * 4
    assert whisper["lr"] == pytest.approx(1e-5 / 4) and head["lr"] == pytest.approx(3e-3 / 4)  # last of 4 steps


def test_ctc_run_can_be_resumed(fake_librispeech, tmp_path, monkeypatch):
    def run(out, *extra):
        return small_run(tmp_path / "base.pt", fake_librispeech.root, tmp_path / out, "--ctc-weight", "0.3", *extra)

    whole, real, calls = run("whole"), finetune.compute_losses, []

    def stops(*a):
        calls.append(1)
        if len(calls) == 8:  # after the save at step 2
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(finetune, "compute_losses", stops)
    with pytest.raises(KeyboardInterrupt):
        run("stopped")
    monkeypatch.setattr(finetune, "compute_losses", real)
    resumed = run("stopped", "--resume")
    assert resumed["val"] == whole["val"]
    a, b = (load_whisper(tmp_path / d / "model.pt").state_dict() for d in ("whole", "stopped"))
    assert "ctc_head.weight" in a and all(torch.equal(a[k], b[k]) for k in a)


def test_encoder_runs_once_for_both_losses():
    torch.manual_seed(0)
    model = Whisper(ModelDimensions(80, 100, 32, 2, 1, 50, 16, 32, 2, 1), ArchOptions(ctc_head=True))
    torch.nn.init.normal_(model.decoder.positional_embedding)
    calls = []
    model.encoder.register_forward_hook(lambda *_: calls.append(1))
    mel, tokens = torch.randn(1, 80, 200), torch.tensor([[1, 2, 3]])
    parts = finetune.compute_losses(model, finetune.TrainBatch(mel, tokens, tokens, ["so it is"]), 0.3)
    assert len(calls) == 1
    assert torch.equal(parts["text_loss"], compute_loss(model, mel, tokens, tokens))
