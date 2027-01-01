"""Averaging a trained model with the one it started from."""

import pytest
import torch

from scribelake_voice.model.whisper import ArchOptions, ModelDimensions, Whisper, load_whisper
from scribelake_voice.train.finetune import save_checkpoint
from scribelake_voice.train.mix import main, mix

TINY = ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2, n_audio_layer=1,
                       n_vocab=51864, n_text_ctx=448, n_text_state=32, n_text_head=8, n_text_layer=1)


@pytest.fixture
def two(tmp_path):
    """(trained model with both heads, the model it started from), saved. Like OpenAI's file, the second holds 16-bit numbers."""
    paths = []
    for seed, name, arch in ((0, "trained", ArchOptions(ctc_head=True, tag_head=True)), (1, "base", ArchOptions())):
        torch.manual_seed(seed)
        model = Whisper(TINY, arch)
        for weights in model.parameters():  # some start equal in every new model
            torch.nn.init.normal_(weights)
        model.half()
        if name == "trained":
            model.float()
        paths.append(tmp_path / f"{name}.pt")
        save_checkpoint(model, paths[-1], {"length_mode": "variable"} if name == "trained" else None)
    return paths


def test_every_shared_weight_is_averaged_and_the_heads_are_kept(two, tmp_path):
    ours, theirs = (load_whisper(p).state_dict() for p in two)
    main(["--checkpoint", str(two[0]), "--base", str(two[1]), "--share", "25", "--out", str(tmp_path / "mix")])
    mixed = load_whisper(tmp_path / "mix" / "model.pt")
    assert mixed.arch == ArchOptions(ctc_head=True, tag_head=True)
    for k, v in mixed.state_dict().items():
        if "_head." in k:
            assert torch.equal(v, ours[k])
        else:
            assert torch.allclose(v, 0.25 * ours[k] + 0.75 * theirs[k], atol=1e-7)
            # The encoder's fixed table of positions is the same in both models.
            assert torch.equal(v, ours[k]) == torch.equal(ours[k], theirs[k]) == (k == "encoder.positional_embedding")
    meta = torch.load(tmp_path / "mix" / "model.pt", weights_only=True)["meta"]
    assert meta["mixed_with_base"] == 0.75 and meta["length_mode"] == "variable"


def test_the_ends_are_the_two_models_themselves(two):
    ours, theirs = (load_whisper(p).state_dict() for p in two)
    assert all(torch.equal(v, ours[k]) for k, v in mix(*two, 1.0)["model_state_dict"].items())
    assert all(torch.equal(v, theirs.get(k, v)) for k, v in mix(*two, 0.0)["model_state_dict"].items())


def test_what_cannot_be_averaged_is_refused(two, tmp_path):
    with pytest.raises(ValueError, match="between 0 and 1"):
        mix(*two, 25)
    with pytest.raises(ValueError, match="different layers"):
        mix(two[1], two[0], 0.5)  # the wrong way round
    rotary = torch.load(two[0], weights_only=True)
    rotary["meta"]["arch"]["positions"] = "rope"
    torch.save(rotary, tmp_path / "rope.pt")
    with pytest.raises(ValueError, match="rotary"):
        mix(tmp_path / "rope.pt", two[1], 0.5)
    with pytest.raises(SystemExit, match="Did you mean 25"):
        main(["--checkpoint", str(two[0]), "--base", str(two[1]), "--share", "0.25", "--out", str(tmp_path / "new")])
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "model.pt").write_text("")
    with pytest.raises(SystemExit, match="already exists"):
        main(["--checkpoint", str(two[0]), "--base", str(two[1]), "--share", "25", "--out", str(tmp_path / "used")])
