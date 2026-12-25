"""Model options in the checkpoint: rebuilt on load, and nothing else may be missing."""

from pathlib import Path

import pytest
import torch

from scribelake_voice.model.whisper import ArchOptions, ModelDimensions, Whisper, load_whisper
from scribelake_voice.train.finetune import save_checkpoint

WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "weights" / "base.en.pt"
TINY = ModelDimensions(n_mels=80, n_audio_ctx=100, n_audio_state=32, n_audio_head=2, n_audio_layer=1,
                       n_vocab=50, n_text_ctx=16, n_text_state=32, n_text_head=2, n_text_layer=1)
EXTRA = {"ctc_head.weight", "ctc_head.bias", "tag_head.weight", "tag_head.bias"}


def tiny(**options):
    torch.manual_seed(0)
    model = Whisper(TINY, ArchOptions(**options))
    torch.nn.init.normal_(model.decoder.positional_embedding)
    return model


def test_everything_is_off_by_default():
    model = tiny()
    assert model.arch == ArchOptions(ctc_head=False, tag_head=False)
    assert not EXTRA & set(model.state_dict())
    assert set(tiny(ctc_head=True, tag_head=True).state_dict()) == set(model.state_dict()) | EXTRA


@pytest.mark.parametrize("options", [{}, {"ctc_head": True}, {"tag_head": True}, {"ctc_head": True, "tag_head": True}])
def test_saved_model_is_rebuilt_from_its_own_options(tmp_path, options):
    model = tiny(**options)
    save_checkpoint(model, tmp_path / "m.pt", {"max_steps": 5})
    again = load_whisper(tmp_path / "m.pt")
    assert again.arch == model.arch
    a, b = model.state_dict(), again.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert torch.load(tmp_path / "m.pt", weights_only=True)["meta"]["max_steps"] == 5


def test_new_layers_may_be_missing_when_asked_for(tmp_path):
    save_checkpoint(tiny(), tmp_path / "m.pt")
    model = load_whisper(tmp_path / "m.pt", arch=ArchOptions(ctc_head=True))
    assert model.ctc_head.out_features == 29 and model.tag_head is None
    assert torch.equal(model.encoder.conv1.weight, tiny().encoder.conv1.weight)


def test_added_layer_starts_the_same_whatever_else_is_added():
    both, one = tiny(), tiny()
    both.add_layer("tag_head", seed=0)
    both.add_layer("ctc_head", seed=0)
    torch.rand(7)
    before = torch.get_rng_state()
    one.add_layer("ctc_head", seed=0)
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(one.ctc_head.weight, both.ctc_head.weight) and torch.equal(one.ctc_head.bias, both.ctc_head.bias)
    assert one.arch == ArchOptions(ctc_head=True) and both.arch == ArchOptions(ctc_head=True, tag_head=True)
    assert set(both.state_dict()) == set(tiny().state_dict()) | EXTRA
    with pytest.raises(ValueError, match="already"):  # never replaces a trained layer
        one.add_layer("ctc_head", seed=0)
    other = tiny()
    other.add_layer("ctc_head", seed=1)
    assert not torch.equal(other.ctc_head.weight, one.ctc_head.weight)


def test_anything_else_missing_is_an_error(tmp_path):
    path = tmp_path / "m.pt"
    save_checkpoint(tiny(ctc_head=True), path)
    full = torch.load(path, weights_only=True)

    for key in ("encoder.conv1.weight", "decoder.token_embedding.weight", "ctc_head.bias"):
        broken = {**full, "model_state_dict": {k: v for k, v in full["model_state_dict"].items() if k != key}}
        torch.save(broken, path)
        with pytest.raises(RuntimeError, match=key):
            load_whisper(path)
        with pytest.raises(RuntimeError, match=key):  # also when another new layer is allowed
            load_whisper(path, arch=ArchOptions(ctc_head=True, tag_head=True))


def test_trained_layer_is_never_dropped_silently(tmp_path):
    save_checkpoint(tiny(ctc_head=True), tmp_path / "m.pt")
    with pytest.raises(RuntimeError, match="ctc_head"):
        load_whisper(tmp_path / "m.pt", arch=ArchOptions())


def test_unknown_option_is_an_error(tmp_path):
    path = tmp_path / "m.pt"
    save_checkpoint(tiny(), path)
    ckpt = torch.load(path, weights_only=True)
    ckpt["meta"]["arch"]["from_the_future"] = True
    torch.save(ckpt, path)
    with pytest.raises(ValueError, match="from_the_future"):
        load_whisper(path)


@pytest.mark.skipif(not WEIGHTS.exists(), reason="base.en weights not downloaded")
def test_openai_file_plus_new_heads_keeps_openai_weights():
    plain = load_whisper(WEIGHTS)
    model = load_whisper(WEIGHTS, arch=ArchOptions(ctc_head=True, tag_head=True))
    a, b = plain.state_dict(), model.state_dict()
    assert set(b) - set(a) == EXTRA
    assert all(torch.equal(a[k], b[k]) for k in a)
