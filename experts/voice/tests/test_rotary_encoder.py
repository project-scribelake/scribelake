"""Rotary positions inside the model, its checkpoints and the training loop.

Everything uses a tiny model with random weights, so no download is needed.
"""

import numpy as np
import pytest
import soundfile as sf
import torch
import whisper.model as ref

from scribelake_voice.model.blocks import MultiHeadAttention
from scribelake_voice.model.rotary import ramp_mix, rotary_angles
from scribelake_voice.model.whisper import ArchOptions, ModelDimensions, Whisper, load_whisper
from scribelake_voice.train import finetune
from scribelake_voice.train.finetune import save_checkpoint

TINY = ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2, n_audio_layer=2,
                       n_vocab=51864, n_text_ctx=448, n_text_state=32, n_text_head=2, n_text_layer=1)
SECONDS = [2, 30, 90]


def tiny(**options):
    """The same random weights every time; only the options differ."""
    torch.manual_seed(0)
    model = Whisper(TINY, ArchOptions(**options))
    torch.nn.init.normal_(model.decoder.positional_embedding, std=0.01)
    model.encoder.variable_length = True
    return model.eval()


def mel(seconds, batch=1):
    return torch.randn(batch, 80, seconds * 100, generator=torch.Generator().manual_seed(1))


@torch.no_grad()
def encode(model, seconds, fast=False):
    model.encoder.use_fast_attention(fast)
    return model.encoder(mel(seconds))


# ---- switched off, or mix 0: nothing changes

def test_off_by_default_and_still_openais_model():
    model = tiny()
    assert (model.arch.positions, model.arch.rope_mix) == ("abs", 0.0)
    theirs = ref.Whisper(ref.ModelDimensions(**vars(TINY))).eval()
    theirs.load_state_dict(model.state_dict(), strict=True)  # same names and shapes, nothing extra
    model.encoder.variable_length = False
    x = mel(30)
    with torch.no_grad(), ref.disable_sdpa():
        assert torch.allclose(model.encoder(x), theirs.encoder(x), atol=1e-5)


def test_rotary_adds_no_weights():
    a, b = tiny().state_dict(), tiny(positions="rope", rope_mix=1.0).state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("seconds", [2, 30, 45])
def test_mix_zero_is_exactly_the_current_encoder(seconds, fast):
    assert torch.equal(encode(tiny(), seconds, fast), encode(tiny(positions="rope"), seconds, fast))


@pytest.mark.parametrize("mix", [0.0, 1.0])
def test_works_with_variable_length_off(mix):
    model = tiny(positions="rope", rope_mix=mix)
    any_length = encode(model, 30)
    model.encoder.variable_length = False
    assert torch.equal(encode(model, 30), any_length)
    with pytest.raises(AssertionError):
        encode(model, 2)


# ---- switched on

@pytest.mark.parametrize("mix", [0.5, 1.0])
@pytest.mark.parametrize("seconds", SECONDS)
def test_any_length_and_both_attention_paths(seconds, mix):
    model = tiny(positions="rope", rope_mix=mix)
    manual, fast = encode(model, seconds), encode(model, seconds, fast=True)
    assert manual.shape == (1, seconds * 50, 32)  # one vector per 20 ms
    assert torch.isfinite(manual).all() and torch.isfinite(fast).all()
    assert torch.allclose(manual, fast, atol=1e-5)
    assert not torch.allclose(manual, encode(tiny(), seconds), atol=1e-2)  # it does something


def test_full_mix_does_not_use_the_old_addresses():
    model = tiny(positions="rope", rope_mix=1.0)
    before = encode(model, 2)
    model.encoder.positional_embedding.fill_(123.0)
    assert torch.equal(encode(model, 2), before)
    model.set_positions("abs", 0.0)  # the same constant for every frame: no sense of order
    assert not torch.allclose(encode(model, 2), before, atol=1e-2)


@torch.no_grad()
def test_attention_only_sees_distance():
    torch.manual_seed(0)
    attn, x, at = MultiHeadAttention(512, 8), torch.randn(1, 100, 512), torch.arange(100)
    out, qk = attn(x, rotary=rotary_angles(at, 64))
    later, qk_later = attn(x, rotary=rotary_angles(at + 4500, 64))
    assert torch.allclose(qk, qk_later, atol=1e-3) and torch.allclose(out, later, atol=1e-3)
    assert not torch.allclose(qk, attn(x)[1], atol=1e-1)


@torch.no_grad()
def test_decoder_is_untouched():
    tokens, heard = torch.tensor([[50257, 50362, 464]]), encode(tiny(), 2)
    assert torch.equal(tiny().logits(tokens, heard), tiny(positions="rope", rope_mix=1.0).logits(tokens, heard))


@pytest.mark.parametrize("seconds", [2, 40])
def test_training_step_in_16_bit(seconds):
    """What --amp bf16 does on the GPU: q, k and v must share one dtype, and gradients must arrive."""
    model = tiny(positions="rope", rope_mix=0.5)
    model.encoder.use_fast_attention()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model.encoder(mel(seconds)).float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.encoder.parameters())


# ---- checkpoints

def test_checkpoint_restores_positions_and_mix(tmp_path):
    model = tiny()
    model.set_positions("rope", 0.37)
    save_checkpoint(model, tmp_path / "m.pt")
    again = load_whisper(tmp_path / "m.pt")
    assert again.arch == model.arch == ArchOptions(positions="rope", rope_mix=0.37)
    assert (again.encoder.positions, again.encoder.rope_mix) == ("rope", 0.37)
    again.encoder.variable_length = True
    assert torch.equal(encode(again, 2), encode(model, 2))


def test_rotary_checkpoint_is_never_loaded_as_something_else(tmp_path):
    save_checkpoint(tiny(positions="rope", rope_mix=1.0), tmp_path / "m.pt")
    for arch in (ArchOptions(ctc_head=True), ArchOptions(positions="rope", ctc_head=True)):  # mix forgotten
        with pytest.raises(ValueError, match="rope_mix=1.0"):
            load_whisper(tmp_path / "m.pt", arch=arch)
    model = load_whisper(tmp_path / "m.pt", arch=ArchOptions(positions="rope", rope_mix=1.0, ctc_head=True))
    assert model.encoder.rope_mix == 1.0 and model.ctc_head is not None


def test_checkpoint_from_before_this_option_loads_as_abs(tmp_path):
    save_checkpoint(tiny(), tmp_path / "m.pt")
    ckpt = torch.load(tmp_path / "m.pt", weights_only=True)
    ckpt["meta"]["arch"] = {"ctc_head": False, "tag_head": False}
    torch.save(ckpt, tmp_path / "m.pt")
    assert load_whisper(tmp_path / "m.pt").encoder.positions == "abs"


@pytest.mark.parametrize("bad", [{"positions": "rotary"}, {"positions": "rope", "rope_mix": 1.5}])
def test_wrong_options_are_an_error(bad):
    with pytest.raises(ValueError, match="positions"):
        ArchOptions(**bad)


# ---- training: the ramp, what is saved, and --resume

@pytest.fixture(scope="module")
def speech(tmp_path_factory):
    chapter = tmp_path_factory.mktemp("ls") / "1" / "2"
    chapter.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for k in range(6):
        sf.write(str(chapter / f"1-2-{k:04d}.flac"), (0.1 * rng.standard_normal(24000)).astype(np.float32), 16000)
    (chapter / "1-2.trans.txt").write_text("\n".join(f"1-2-{k:04d} HELLO NUMBER {k}" for k in range(6)))
    return str(chapter.parents[1])


@pytest.fixture
def train(speech, tmp_path, monkeypatch):
    """train(out, *flags) runs finetune on the tiny model -> the mix used at every loss computation.

    die_at=n stops the run at its n-th loss computation, like a crash would.
    """
    base = tmp_path / "base.pt"
    save_checkpoint(tiny(), base)
    real = finetune.compute_loss

    def run(out, *flags, base=base, die_at=None):
        mixes = []

        def watched(model, *rest):
            mixes.append(model.encoder.rope_mix)
            if len(mixes) == die_at:
                raise KeyboardInterrupt
            return real(model, *rest)

        monkeypatch.setattr(finetune, "compute_loss", watched)
        try:
            finetune.main(["--base", str(base), "--train-root", speech, "--val-root", speech, "--device", "cpu",
                           "--out", str(tmp_path / out), "--length-mode", "variable", "--length-range", "1", "2",
                           "--batch-size", "1", "--max-steps", "6", "--eval-every", "2", "--val-batches", "1", *flags])
        except KeyboardInterrupt:
            assert die_at
        return mixes

    return run


def saved_mix(folder):
    return torch.load(folder / "model.pt", weights_only=True)["meta"]["arch"]["rope_mix"]


def test_training_follows_the_ramp_and_resume_continues_it(train, tmp_path):
    rope = ("--positions", "rope", "--rope-ramp", "0.5")
    a = [ramp_mix(step, 6, 0.5) for step in range(6)]
    assert a == pytest.approx([0, 1 / 3, 2 / 3, 1, 1, 1])
    # Validation (before step 1, and after steps 2, 4, 6) uses the mix of the last training step.
    whole = train("whole", *rope)
    assert whole == [a[0], a[0], a[1], a[1], a[2], a[3], a[3], a[4], a[5], a[5]]
    assert saved_mix(tmp_path / "whole") == 1.0

    # Crash in step 3, after the save at step 2: in the middle of the ramp.
    stopped = train("stopped", *rope, die_at=5)
    assert saved_mix(tmp_path / "stopped") == a[1]
    with pytest.raises(ValueError, match="rope_ramp was 0.5"):
        train("stopped", "--positions", "rope", "--rope-ramp", "0", "--resume")
    assert stopped[:4] + train("stopped", *rope, "--resume") == whole

    one, two = (load_whisper(tmp_path / d / "model.pt") for d in ("whole", "stopped"))
    assert one.arch == two.arch == ArchOptions(positions="rope", rope_mix=1.0)
    x, y = one.state_dict(), two.state_dict()
    assert all(torch.equal(x[k], y[k]) for k in x)


def test_hard_swap_and_default(train, tmp_path):
    assert set(train("hard", "--positions", "rope", "--rope-ramp", "0")) == {1.0}
    assert set(train("plain")) == {0.0}
    assert load_whisper(tmp_path / "plain" / "model.pt").arch == ArchOptions()


def test_training_on_from_a_rotary_model(train, tmp_path):
    save_checkpoint(tiny(positions="rope", rope_mix=1.0), tmp_path / "D.pt")
    with pytest.raises(SystemExit, match="--positions rope"):
        train("lost", base=tmp_path / "D.pt")
    assert set(train("on", "--positions", "rope", base=tmp_path / "D.pt")) == {1.0}  # never back to the addresses
