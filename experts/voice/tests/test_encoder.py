import numpy as np
import pytest
import torch
import whisper

from scribelake_voice.model.encoder import AudioEncoder
from scribelake_voice.model.mel import log_mel_spectrogram, pad_or_trim

DIMS = (80, 1500, 512, 8, 6)


@pytest.fixture(scope="module")
def ref():
    return whisper.load_model("base.en", device="cpu", download_root="data/weights").eval()


@pytest.fixture(scope="module")
def ours(ref):
    m = AudioEncoder(*DIMS).eval()
    m.load_state_dict(ref.encoder.state_dict(), strict=True)
    return m


def _diff(ours, ref, x):
    with torch.no_grad():
        a = ours(x)
        b = ref.encoder(x)
    assert a.shape == b.shape
    return (a - b).abs().max().item()


@pytest.mark.parametrize("batch", [1, 2])
def test_matches_reference(ours, ref, batch):
    torch.manual_seed(0)
    d = _diff(ours, ref, torch.randn(batch, 80, 3000))
    print(f"max abs diff batch={batch}: {d:.3e}")
    assert d < 1e-4


def test_param_count(ours):
    n = sum(p.numel() for p in ours.parameters())
    print("param count:", n)
    assert n == 19_822_592


def test_return_layers(ours):
    torch.manual_seed(1)
    x = torch.randn(2, 80, 3000)
    with torch.no_grad():
        final, hidden = ours(x, return_layers=[0, 5])
        plain = ours(x)
    assert set(hidden) == {0, 5}
    assert all(h.shape == (2, 1500, 512) for h in hidden.values())
    assert final.shape == (2, 1500, 512)
    assert torch.equal(final, plain)
    with torch.no_grad():
        assert torch.allclose(ours.ln_post(hidden[5]), final, atol=1e-6)


def test_freeze_layers():
    m = AudioEncoder(*DIMS)
    assert m.freeze_layers(3) is None
    for name, p in m.named_parameters():
        frozen = name.startswith(("conv1", "conv2", "blocks.0.", "blocks.1.", "blocks.2."))
        assert p.requires_grad == (not frozen), name
    assert all(p.requires_grad for p in m.ln_post.parameters())


def test_freezing_zero_layers_freezes_nothing():
    m = AudioEncoder(*DIMS)
    m.freeze_layers(0)
    assert all(p.requires_grad for p in m.parameters())


def test_end_to_end_tone(ours, ref):
    sr = 16000
    t = np.arange(sr * 3) / sr
    audio = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    audio = pad_or_trim(audio)
    mel = log_mel_spectrogram(audio)
    mel = torch.as_tensor(mel)[None]
    assert mel.shape == (1, 80, 3000)
    d = _diff(ours, ref, mel)
    print(f"max abs diff tone: {d:.3e}")
    assert d < 1e-4


@pytest.mark.parametrize("frames", [3000, 6000])
def test_fast_attention_matches_manual(ours, frames):
    """The memory-saving path used in training gives the same features, at 30 s and 60 s."""
    assert not any(b.attn.use_sdpa for b in ours.blocks)  # off by default
    torch.manual_seed(2)
    x = torch.randn(1, 80, frames)
    ours.variable_length = True
    try:
        with torch.no_grad():
            manual = ours(x)
            ours.use_fast_attention()
            fast = ours(x)
    finally:
        ours.use_fast_attention(False)
        ours.variable_length = False
    d = (manual - fast).abs().max().item()
    print(f"fast vs manual, {frames} frames: {d:.3e}")
    assert d < 1e-4


def test_long_clips_keep_full_precision_positions_in_16_bit_training():
    """Below and above 30 s the blocks must receive the same number type (float32)."""
    m = AudioEncoder(80, 100, 32, 2, 1).eval()  # tiny: its table ends at 100 frames
    m.variable_length = True
    seen = []
    m.blocks[0].register_forward_pre_hook(lambda _m, args: seen.append(args[0].dtype))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for frames in (100, 400):
            m(torch.randn(1, 80, frames))
    assert seen == [torch.float32, torch.float32]
