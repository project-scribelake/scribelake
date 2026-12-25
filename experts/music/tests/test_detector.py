"""The 2-output detector with the real PANNs weights (skipped if they are absent)."""

import copy
from pathlib import Path

import pytest
import torch
from torch import nn

from scribelake_music.model.load import load_cnn14
from scribelake_music.train import detector as D
from scribelake_music.train import finetune as T

WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "weights"
PANNS = WEIGHTS / "Cnn14_DecisionLevelMax_mAP=0.385.pth"
TAGGER = WEIGHTS / "Cnn14_mAP=0.431.pth"
SR = 32000
needs_weights = pytest.mark.skipif(not PANNS.exists(), reason="PANNs weights not downloaded")


def tone_and_noise(seconds, batch=2):
    """A chord in the first clip, noise in the others."""
    t = torch.arange(int(seconds * SR)) / SR
    audio = 0.1 * torch.randn(batch, len(t), generator=torch.Generator().manual_seed(0))
    audio[0] = sum(0.1 * torch.sin(2 * torch.pi * f * t) for f in (220.0, 277.2, 329.6))
    return audio


@pytest.fixture(scope="module")
def pretrained():
    return D.MusicSpeechDetector.from_panns(PANNS)


@pytest.fixture
def model(pretrained):
    """A fresh copy, so tests cannot influence each other."""
    return copy.deepcopy(pretrained).train()


@needs_weights
def test_step_0_equals_panns(model):
    model.eval()
    original = load_cnn14(PANNS, framewise=True)  # the parity-tested loader, not our new code
    audio = tone_and_noise(10)
    raw = []
    original.fc_audioset.register_forward_hook(lambda module, args, output: raw.append(output))
    with torch.inference_mode():
        want = original(audio)["framewise_output"]
        got = model.scores(audio)
        logits = model.step_logits(audio)
    assert got.shape == (2, 1001, 2) and got.dtype == torch.float32 and logits.shape == (2, 31, 2)
    assert (got[..., 0] - want[..., 137]).abs().max() < 1e-6
    assert (got[..., 1] - want[..., 0]).abs().max() < 1e-6
    # The logits are the same scores before the sigmoid: step k covers frames 32k to 32k + 31.
    assert torch.equal(torch.sigmoid(logits), got[:, :992:32])
    # Generated sounds get low scores, where 1e-6 is a loose limit. Before the
    # sigmoid the values are large, so there the comparison is strict.
    assert (logits - raw[0][..., [137, 0]]).abs().max() < 1e-4
    assert (logits[..., 0] - logits[..., 1]).abs().max() > 0.5  # a swap would not go unnoticed


@needs_weights
def test_load_detector_tells_files_apart(model, tmp_path):
    audio = tone_and_noise(2)
    original = load_cnn14(PANNS, framewise=True)
    baseline = D.load_detector(PANNS, "cpu")
    assert baseline.fc_audioset.out_features == 527 and not baseline.training
    assert baseline.kind == "panns" and baseline.split_hash is None
    with torch.inference_mode():
        want = original(audio)["framewise_output"]
        assert torch.equal(baseline.scores(audio), want[..., [137, 0]])

    # Our file: only the music bias is moved, so only column 0 may change. The
    # misleading file name must not matter.
    with torch.no_grad():
        model.fc_audioset.bias[0] += 3.0
    ours = tmp_path / PANNS.name
    T.save_torch({"format": D.FORMAT, "model": T.cpu_weights(model), "meta": {"step": 5, "split_hash": "abc"}}, ours)
    loaded = D.load_detector(ours, "cpu")
    assert not any(m.training for m in loaded.modules())
    assert loaded.kind == "ours" and loaded.split_hash == "abc"
    with torch.inference_mode():
        got = loaded.scores(audio)
    assert got.shape == (2, 201, 2)
    assert torch.allclose(torch.logit(got[..., 0], 1e-9), torch.logit(want[..., 137], 1e-9) + 3.0, atol=1e-2)
    assert (got[..., 1] - want[..., 0]).abs().max() < 1e-6
    # Training must start from the original, not from an earlier run.
    with pytest.raises(ValueError, match="not the original"):
        D.MusicSpeechDetector.from_panns(ours)


def test_unknown_files_are_refused(tmp_path):
    path = tmp_path / "x.pt"
    with pytest.raises(FileNotFoundError):
        D.load_detector(path)
    path.write_text("hello")
    with pytest.raises(ValueError, match="cannot be read"):
        D.load_detector(path)
    for content in ({"a": 1}, [1, 2], {"model": {"w": torch.zeros(2)}}, {"format": "other", "model": {}}):
        torch.save(content, path)
        with pytest.raises(ValueError, match="neither"):
            D.load_detector(path)
    torch.save({"format": D.FORMAT, "model": {"w": torch.zeros(2)}}, path)
    with pytest.raises(RuntimeError, match="Missing key"):  # strict loading
        D.load_detector(path)


@pytest.mark.skipif(not TAGGER.exists(), reason="PANNs weights not downloaded")
def test_clip_level_panns_file_is_refused():
    # Same names and shapes as the right file, but trained for something else.
    with pytest.raises(ValueError, match="660000"):
        D.load_detector(TAGGER)


@needs_weights
@pytest.mark.parametrize("amp", ["none", "bf16"])
def test_silent_and_very_quiet_audio(model, amp):
    audio = torch.zeros(2, SR // 2)  # one label step; bf16 is slow on many CPUs
    noise = torch.randn(SR // 2, generator=torch.Generator().manual_seed(1))
    audio[1] = noise / noise.square().mean().sqrt() * 10 ** (-60 / 20)  # -60 dBFS
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp == "bf16"):
        logits = model.step_logits(audio)
    target = torch.zeros_like(logits)
    target[1] = 1
    loss = T.masked_bce(logits, target, torch.ones_like(target))
    loss.backward()
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    for name, p in model.named_parameters():
        frontend = name.startswith(("spectrogram_extractor", "logmel_extractor"))
        assert p.requires_grad != frontend, name
        assert p.grad is None if frontend else torch.isfinite(p.grad).all(), name


@needs_weights
def test_frontend_ignores_autocast(model):
    audio = tone_and_noise(1) * 1e-3
    plain = model.log_mel(audio)
    seen = {}
    model.bn0.register_forward_hook(lambda m, args, out: seen.update(into=args[0].dtype, out=out.dtype))
    model.conv_block1.conv1.register_forward_hook(lambda m, args, out: seen.update(conv=out.dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        under_autocast = model.log_mel(audio)
        model.step_logits(audio)
    assert under_autocast.dtype == torch.float32 and torch.equal(under_autocast, plain)
    assert seen == {"into": torch.float32, "out": torch.float32, "conv": torch.bfloat16}  # autocast was really on


@needs_weights
def test_training_step_keeps_batchnorm_statistics(model):
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(norms) == 13 and model.training and not any(m.training for m in norms)
    assert model.spec_augmenter.time_dropper.drop_width == 16 and model.spec_augmenter.freq_dropper.drop_width == 8
    assert model.spec_augmenter.time_dropper.training
    before = copy.deepcopy(model.state_dict())
    batch = {"audio": tone_and_noise(2), "steps": torch.ones(2, 6, 2), "loss_mask": torch.ones(2, 6, 2)}
    optimizer = T.make_optimizer(model, 1e-3, 1e-3, 0.01)
    done = T.train_step(model, [batch], optimizer, torch.amp.GradScaler("cuda", enabled=False))
    assert done["loss"] > 0 and done["grad_norm"] > 0 and not done["skipped"]
    frozen = ("running_mean", "running_var", "num_batches_tracked", "conv_real.weight", "conv_imag.weight", "melW")
    for name, now in model.state_dict().items():
        if name.endswith(frozen):
            assert torch.equal(now, before[name]), name
        else:  # includes the BatchNorm scale and shift
            assert not torch.equal(now, before[name]), name


@needs_weights
def test_loss_falls_on_one_tiny_batch(model):
    """In real training mode, with dropout and SpecAugment."""
    torch.manual_seed(0)
    batch = {"audio": tone_and_noise(2), "steps": torch.zeros(2, 6, 2), "loss_mask": torch.ones(2, 6, 2)}
    batch["steps"][0, :, 0] = 1  # the chord is music, the noise is nothing
    optimizer = T.make_optimizer(model, 2e-5, 1e-3, 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    def loss():  # measured without dropout, whose noise is as large as the change of a few steps
        model.eval()
        with torch.inference_mode():
            value = T.masked_bce(model.step_logits(batch["audio"]), batch["steps"], batch["loss_mask"]).item()
        model.train()
        return value
    before = loss()
    for _ in range(6):
        T.train_step(model, [batch], optimizer, scaler)
    assert loss() < 0.5 * before


@needs_weights
def test_scores_refuse_training_mode(model):
    with pytest.raises(RuntimeError, match="eval mode"):
        model.scores(torch.zeros(1, SR))
