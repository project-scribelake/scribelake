import pytest
import torch
import whisper
from whisper.tokenizer import get_tokenizer

from scribelake_voice.model.decoder import TextDecoder


@pytest.fixture(scope="module")
def ref():
    return whisper.load_model("base.en", device="cpu", download_root="data/weights").eval()


@pytest.fixture(scope="module")
def ours(ref):
    m = TextDecoder(51864, 448, 512, 8, 6)
    m.load_state_dict(ref.decoder.state_dict(), strict=True)
    return m.eval()


def test_param_count(ours):
    n = sum(p.numel() for p in ours.parameters())
    print("params", n)
    assert n == 52_002_816


@pytest.mark.parametrize("batch", [1, 2])
def test_matches_reference(ref, ours, batch):
    torch.manual_seed(0)
    tok = torch.randint(0, 51864, (batch, 12))
    xa = torch.randn(batch, 1500, 512)
    with torch.no_grad():
        d = (ours(tok, xa) - ref.decoder(tok, xa)).abs().max().item()
    print("maxdiff", batch, d)
    assert d < 1e-4


def test_real_prefix(ref, ours):
    t = get_tokenizer(False, language="en", task="transcribe")
    ids = torch.tensor([[t.sot, t.no_timestamps]])
    xa = torch.randn(1, 1500, 512)
    with torch.no_grad():
        a, b = ours(ids, xa), ref.decoder(ids, xa)
    d = (a - b).abs().max().item()
    print("prefix ids", ids.tolist(), "maxdiff", d)
    assert d < 1e-4


def test_causality(ours):
    torch.manual_seed(1)
    a = torch.randint(0, 51864, (1, 10))
    b = a.clone()
    b[0, 7] = (b[0, 7] + 1) % 51864
    xa = torch.randn(1, 1500, 512)
    with torch.no_grad():
        la, lb = ours(a, xa), ours(b, xa)
    assert torch.equal(la[:, :7], lb[:, :7])
    assert not torch.allclose(la[:, 7:], lb[:, 7:])


def test_return_layers(ours):
    tok = torch.randint(0, 51864, (2, 5))
    xa = torch.randn(2, 1500, 512)
    with torch.no_grad():
        logits, h = ours(tok, xa, return_layers=[0, 3, 5])
        plain = ours(tok, xa)
    assert sorted(h) == [0, 3, 5]
    assert all(v.shape == (2, 5, 512) for v in h.values())
    assert logits.shape == (2, 5, 51864)
    assert torch.equal(logits, plain)
