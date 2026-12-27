"""Tag head in training: the joint loss, clips without speech, and whole runs."""

import json

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn.functional as F

from scribelake_voice.model.heads import tag_logits, tag_loss
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import ArchOptions, ModelDimensions, Whisper, load_whisper
from scribelake_voice.train import finetune
from scribelake_voice.train.data import SAMPLE_RATE, BatchBuilder, BatchConfig, LibriSpeech
from scribelake_voice.train.finetune import (
    IGNORE, SILENT_TEXT_WEIGHT, TrainBatch, batch_to_tensors, build_labels, compute_loss, compute_losses,
    save_checkpoint,
)

TINY = ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2, n_audio_layer=1,
                       n_vocab=51864, n_text_ctx=448, n_text_state=32, n_text_head=8, n_text_layer=6)


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root, rng = tmp_path_factory.mktemp("speech"), np.random.default_rng(0)
    chapter = root / "1" / "2"
    chapter.mkdir(parents=True)
    lines = []
    for k in range(12):
        n = int(rng.uniform(1.0, 3.0) * SAMPLE_RATE)
        sf.write(str(chapter / f"1-2-{k:04d}.flac"), (0.05 * rng.standard_normal(n)).astype(np.float32), SAMPLE_RATE)
        lines.append(f"1-2-{k:04d} HELLO WORLD NUMBER {k}")
    (chapter / "1-2.trans.txt").write_text("\n".join(lines))
    return LibriSpeech(root)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """A tiny random model, saved like a real checkpoint."""
    torch.manual_seed(0)
    model = Whisper(TINY)
    torch.nn.init.normal_(model.decoder.positional_embedding, std=0.02)
    torch.nn.init.normal_(model.decoder.token_embedding.weight, std=0.02)
    path = tmp_path_factory.mktemp("base") / "tiny.pt"
    save_checkpoint(model, path)
    return path


def test_empty_text_has_only_the_end_token():
    tok = get_tokenizer()
    prompt = list(tok.sot_sequence_including_notimestamps)
    for empty in ("", "  "):
        inputs, targets = build_labels(tok, [empty])
        assert inputs.tolist() == [prompt] and targets.tolist() == [[IGNORE] * (len(prompt) - 1) + [tok.eot]]
    _, targets = build_labels(tok, ["hello there", ""])  # also next to a longer text
    assert targets[1][targets[1] != IGNORE].tolist() == [tok.eot]


# -- the loss --------------------------------------------------------------
def test_loss_is_text_plus_every_weighted_head_and_encoder_runs_once(ds, base):
    model = load_whisper(base, arch=ArchOptions(tag_head=True, ctc_head=True))
    model.encoder.variable_length = True
    cfg = BatchConfig(batch_size=2, length_mode="variable", length_range=(3.0, 3.0), partial_background=True)
    batch = batch_to_tensors(BatchBuilder(ds, cfg).build(0), get_tokenizer(), model)
    features = model.encoder(batch.mel)
    assert batch.tags.shape == (2, features.shape[1], 3) and 0 < batch.tags[..., 0].mean() < 1

    runs = []
    hook = model.encoder.register_forward_hook(lambda *_: runs.append(1))
    parts = compute_losses(model, batch, 0.2, 0.3)
    hook.remove()
    assert len(runs) == 1 and list(parts) == ["loss", "text_loss", "ctc_loss", "tag_loss"]
    logits = model.decoder(batch.inputs, features)
    text = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.targets.reshape(-1), ignore_index=IGNORE)
    assert parts["text_loss"].item() == pytest.approx(text.item(), abs=1e-6)
    assert parts["tag_loss"].item() == pytest.approx(tag_loss(tag_logits(model, features), batch.tags).item(), abs=1e-6)
    total = parts["text_loss"] + 0.2 * parts["ctc_loss"] + 0.3 * parts["tag_loss"]
    assert parts["loss"].item() == pytest.approx(total.item(), abs=1e-6)
    parts["loss"].backward()
    for layer in (model.tag_head, model.ctc_head, model.encoder.conv1):
        assert layer.weight.grad.abs().sum() > 0

    # One head alone gives the same numbers for its part, and no head only the text loss.
    assert {k: v.item() for k, v in compute_losses(model, batch, 0.0, 0.3).items() if k != "loss"} == {
        k: parts[k].item() for k in ("text_loss", "tag_loss")}
    assert list(compute_losses(model, batch)) == ["loss"]


def test_a_batch_without_any_text_pulls_less(base):
    """One end token must not weigh as much as all the words of a clip with speech."""
    model, tok = load_whisper(base, arch=ArchOptions(tag_head=True)), get_tokenizer()
    model.encoder.variable_length = True
    mel, tags = torch.randn(2, 80, 100), torch.zeros(2, 50, 3)

    def plain(inputs, targets):
        logits = model.decoder(inputs, model.encoder(mel))
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=IGNORE).item()

    for texts, weight in ((["", ""], SILENT_TEXT_WEIGHT), (["", "hello"], 1), (["a", "a"], 1), (["yes", "no"], 1)):
        inputs, targets = build_labels(tok, texts)
        text = weight * plain(inputs, targets)
        assert compute_loss(model, mel, inputs, targets).item() == pytest.approx(text, abs=1e-6)
        parts = compute_losses(model, TrainBatch(mel, inputs, targets, texts, tags), 0.0, 0.5)
        assert parts["text_loss"].item() == pytest.approx(text, abs=1e-6)  # the tag loss keeps its full weight
        assert parts["loss"].item() == pytest.approx(text + 0.5 * parts["tag_loss"].item(), abs=1e-6)
    assert SILENT_TEXT_WEIGHT == 0.1


def test_the_tag_layer_can_learn_a_batch(ds, base):
    torch.manual_seed(0)
    model = load_whisper(base, arch=ArchOptions(tag_head=True)).train()
    model.encoder.variable_length = True
    cfg = BatchConfig(batch_size=4, length_mode="variable", length_range=(3, 3), partial_background=True, p_clean=0.0)
    batch = batch_to_tensors(BatchBuilder(ds, cfg).build(0), get_tokenizer(), model)
    opt, history = torch.optim.AdamW(model.parameters(), lr=3e-3), []
    for _ in range(40):
        parts = compute_losses(model, batch, 0.0, 1.0)
        parts["loss"].backward()
        opt.step()
        opt.zero_grad()
        history.append(parts["tag_loss"].item())
    assert history[-1] < 0.6 * history[0], history[::10]


def test_odd_number_of_spectrogram_steps(ds, base):
    model = load_whisper(base, arch=ArchOptions(tag_head=True))
    model.encoder.variable_length = True
    for steps in (301, 302):
        cfg = BatchConfig(batch_size=1, length_mode="variable", length_range=(steps / 100, steps / 100))
        batch = batch_to_tensors(BatchBuilder(ds, cfg).build(0), get_tokenizer(), model)
        assert batch.mel.shape[-1] == steps and batch.tags.shape[1] == model.encoder(batch.mel).shape[1] == 151


# -- whole training runs ---------------------------------------------------
def run(ds, base, out, *extra):
    return finetune.main(["--base", str(base), "--train-root", str(ds.root), "--val-root", str(ds.root),
                          "--out", str(out), "--device", "cpu", "--length-mode", "variable", "--length-range", "1", "3",
                          "--batch-size", "2", "--max-steps", "4", "--eval-every", "2", "--val-batches", "2",
                          "--log-every", "3", *extra])


TAG_FLAGS = ["--tag-weight", "0.1", "--partial-background", "--background-only-prob", "0.3"]


def test_training_with_tags_logs_both_losses_and_saves_the_layer(ds, base, tmp_path):
    m = run(ds, base, tmp_path / "f", *TAG_FLAGS, "--lr", "1e-5", "--tag-lr", "1e-2")
    for row in m["train"] + m["val"]:
        assert row["loss"] == pytest.approx(row["text_loss"] + 0.1 * row["tag_loss"], abs=1e-6)
    assert json.loads((tmp_path / "f" / "metrics.json").read_text())["val"] == m["val"]
    trained = load_whisper(tmp_path / "f" / "model.pt")
    assert trained.arch == ArchOptions(tag_head=True)
    # Only the new layer uses the higher learning rate. Adam moves a weight by about its rate per step.
    start = load_whisper(base)
    start.add_layer("tag_head", 0)  # 0 = the default --seed
    moved = {n: (p - dict(start.named_parameters())[n]).abs().max().item() for n, p in trained.named_parameters()}
    assert moved["tag_head.weight"] > 5e-3 and moved["tag_head.bias"] > 5e-3
    assert max(v for n, v in moved.items() if "tag_head" not in n) < 1e-4


ALL_FLAGS = [*TAG_FLAGS, "--ctc-weight", "0.3", "--positions", "rope"]


def test_run_g_is_e_plus_f_plus_d(ds, base, tmp_path, monkeypatch):
    """With every option on, each new layer starts from the numbers it has in its own run and all of them train."""
    starts, real = [], finetune.validate

    def look(model, *a):
        if len(starts) < len(names):  # the first call of a run: step 0
            starts.append({k: v.clone() for k, v in model.state_dict().items() if "_head." in k})
        return real(model, *a)

    results, names = {}, []
    monkeypatch.setattr(finetune, "validate", look)
    for name, flags in (("e", ["--ctc-weight", "0.3"]), ("f", TAG_FLAGS), ("g", ALL_FLAGS)):
        names.append(name)
        results[name] = run(ds, base, tmp_path / name, *flags)
    e, f, g = starts
    assert set(g) == set(e) | set(f) and all(torch.equal(g[k], v) for k, v in {**e, **f}.items())

    row = results["g"]["train"][-1]
    assert row["loss"] == pytest.approx(row["text_loss"] + 0.3 * row["ctc_loss"] + 0.1 * row["tag_loss"], abs=1e-5)
    trained = load_whisper(tmp_path / "g" / "model.pt")
    assert trained.arch == ArchOptions(ctc_head=True, tag_head=True, positions="rope", rope_mix=1.0)
    assert all(not torch.equal(trained.state_dict()[k], v) for k, v in g.items())

    # A next run from this model goes on with its layers.
    again = run(ds, tmp_path / "g" / "model.pt", tmp_path / "g2", *ALL_FLAGS)
    assert again["val"][0]["tag_loss"] == results["g"]["val"][-1]["tag_loss"]


HEADS_ONLY = [*TAG_FLAGS, "--ctc-weight", "0.3", "--heads-only"]


def test_heads_only_keeps_everything_else_exactly_as_it_was(ds, base, tmp_path):
    """The heads of --base go on training. Every other weight stays the same to the last bit, so the text does too."""
    start = load_whisper(base, arch=ArchOptions(tag_head=True, ctc_head=True))
    save_checkpoint(start, tmp_path / "start.pt")
    both = run(ds, tmp_path / "start.pt", tmp_path / "both", *TAG_FLAGS, "--ctc-weight", "0.3")
    m = run(ds, tmp_path / "start.pt", tmp_path / "heads", *HEADS_ONLY, "--ctc-lr", "1e-2", "--tag-lr", "1e-2")

    before, after = start.state_dict(), load_whisper(tmp_path / "heads" / "model.pt").state_dict()
    assert set(before) == set(after)
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {"ctc_head.weight", "ctc_head.bias", "tag_head.weight", "tag_head.bias"}
    # The heads learn at their own rates: Adam moves a weight by about its rate per step. The log shows that rate.
    assert all((after[k] - before[k]).abs().max().item() > 5e-3 for k in changed)
    assert m["train"][0]["lr"] == pytest.approx(finetune.lr_at(2, 4, 1, 1e-2))
    # Same clips and same first losses as when everything trains, only without the text loss.
    assert set(m["val"][0]) == {"step", "loss", "ctc_loss", "tag_loss"}
    for part in ("ctc_loss", "tag_loss"):
        assert m["val"][0][part] == both["val"][0][part]
    for row in m["train"] + m["val"]:
        assert row["loss"] == pytest.approx(0.3 * row["ctc_loss"] + 0.1 * row["tag_loss"], abs=1e-6)
    meta = torch.load(tmp_path / "heads" / "model.pt", weights_only=True)["meta"]
    assert meta["heads_only"] is True and meta["base"] == str(tmp_path / "start.pt")


def test_heads_only_refuses_what_makes_no_sense(ds, base, tmp_path):
    with pytest.raises(SystemExit, match="nothing else to train"):
        run(ds, base, tmp_path / "x", "--heads-only")
    with pytest.raises(SystemExit, match="would change it"):
        run(ds, base, tmp_path / "x", *HEADS_ONLY, "--positions", "rope")


@pytest.mark.parametrize("flags", [TAG_FLAGS, ALL_FLAGS, HEADS_ONLY])
def test_stopped_run_with_tags_continues_exactly(ds, base, tmp_path, monkeypatch, flags):
    whole = run(ds, base, tmp_path / "whole", *flags)
    real, calls = finetune.compute_losses, []

    def stops(*a):
        calls.append(1)
        if len(calls) == 8:  # 2 validation + 2 steps + 2 validation + step 3, then step 4
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(finetune, "compute_losses", stops)
    with pytest.raises(KeyboardInterrupt):
        run(ds, base, tmp_path / "stopped", *flags)
    monkeypatch.setattr(finetune, "compute_losses", real)
    resumed = run(ds, base, tmp_path / "stopped", *flags, "--resume")
    drop_time = [{k: v for k, v in row.items() if k != "seconds"} for row in whole["train"]]
    assert [{k: v for k, v in row.items() if k != "seconds"} for row in resumed["train"]] == drop_time
    assert resumed["val"] == whole["val"]
    a, b = (load_whisper(tmp_path / d / "model.pt").state_dict() for d in ("whole", "stopped"))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_options_off_adds_nothing(ds, base, tmp_path):
    m = run(ds, base, tmp_path / "b")
    assert [set(row) for row in m["train"]] == [{"step", "loss", "lr", "seconds"}] * 2
    assert all(set(row) == {"step", "loss"} for row in m["val"])
    assert load_whisper(tmp_path / "b" / "model.pt").tag_head is None


def test_new_data_without_the_tag_head(ds, base, tmp_path):
    m = run(ds, base, tmp_path / "ablation", "--partial-background", "--background-only-prob", "0.3")
    assert "tag_loss" not in m["val"][0] and load_whisper(tmp_path / "ablation" / "model.pt").tag_head is None
