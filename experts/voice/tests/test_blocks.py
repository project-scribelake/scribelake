"""Compare our attention blocks against OpenAI's reference implementation."""

import pytest
import torch
import whisper.model as ref

from scribelake_voice.model.blocks import MultiHeadAttention, ResidualAttentionBlock, sinusoids

N_STATE, N_HEAD, ATOL = 512, 8, 1e-5
DIFFS = {}


@pytest.fixture(autouse=True)
def _no_sdpa():
    """The reference only returns qk when its SDPA fast path is disabled."""
    with ref.disable_sdpa():
        yield


def _causal(n):
    return torch.empty(n, n).fill_(-float("inf")).triu_(1)


def _pair(ours_cls, ref_cls, *args):
    torch.manual_seed(0)
    r = ref_cls(N_STATE, N_HEAD, *args).eval()
    o = ours_cls(N_STATE, N_HEAD, *args).eval()
    o.load_state_dict(r.state_dict(), strict=True)
    return o, r


def _record(name, a, b):
    DIFFS[name] = (a - b).abs().max().item()
    print(f"\n{name}: max abs diff = {DIFFS[name]:.3e}")
    assert torch.allclose(a, b, atol=ATOL)


def test_sinusoids():
    a, b = sinusoids(1500, 512), ref.sinusoids(1500, 512)
    assert a.shape == (1500, 512)
    assert torch.allclose(a, b, atol=1e-6)
    _record("sinusoids", a, b)


@torch.no_grad()
def test_self_attention_no_mask():
    o, r = _pair(MultiHeadAttention, ref.MultiHeadAttention)
    x = torch.randn(2, 10, N_STATE)
    (yo, qo), (yr, qr) = o(x), r(x)
    _record("self_attn out", yo, yr)
    _record("self_attn qk", qo, qr)
    assert qo.shape == (2, N_HEAD, 10, 10)


@torch.no_grad()
def test_self_attention_masked():
    o, r = _pair(MultiHeadAttention, ref.MultiHeadAttention)
    x, m = torch.randn(2, 10, N_STATE), _causal(10)
    (yo, qo), (yr, qr) = o(x, mask=m), r(x, mask=m)
    _record("masked out", yo, yr)
    _record("masked qk", torch.nan_to_num(qo, neginf=-1e9), torch.nan_to_num(qr, neginf=-1e9))


@torch.no_grad()
def test_cross_attention():
    o, r = _pair(MultiHeadAttention, ref.MultiHeadAttention)
    x, xa = torch.randn(2, 7, N_STATE), torch.randn(2, 30, N_STATE)
    (yo, qo), (yr, qr) = o(x, xa), r(x, xa)
    _record("cross out", yo, yr)
    _record("cross qk", qo, qr)
    assert qo.shape == (2, N_HEAD, 7, 30)


@torch.no_grad()
def test_cross_attention_kv_cache():
    o, _ = _pair(MultiHeadAttention, ref.MultiHeadAttention)
    x, xa = torch.randn(2, 7, N_STATE), torch.randn(2, 30, N_STATE)
    cache = {o.key: o.key(xa), o.value: o.value(xa)}
    assert torch.allclose(o(x, xa)[0], o(x, xa, kv_cache=cache)[0], atol=ATOL)


@torch.no_grad()
def test_block_encoder_style():
    o, r = _pair(ResidualAttentionBlock, ref.ResidualAttentionBlock)
    x = torch.randn(2, 12, N_STATE)
    _record("encoder block", o(x), r(x))


@torch.no_grad()
def test_block_decoder_style():
    o, r = _pair(ResidualAttentionBlock, ref.ResidualAttentionBlock, True)
    x, xa = torch.randn(2, 9, N_STATE), torch.randn(2, 30, N_STATE)
    m = _causal(9)
    _record("decoder block", o(x, xa, mask=m), r(x, xa, mask=m))


def test_param_counts():
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(ResidualAttentionBlock(512, 8)) == 3_151_872
    assert count(ResidualAttentionBlock(512, 8, cross_attention=True)) == 4_203_008


@torch.no_grad()
def test_causal_mask_blocks_future():
    torch.manual_seed(0)
    m = MultiHeadAttention(N_STATE, N_HEAD).eval()
    x = torch.randn(1, 8, N_STATE)
    x2 = x.clone()
    x2[:, 5:] += torch.randn(1, 3, N_STATE)  # change later tokens
    mask = _causal(8)
    y1, y2 = m(x, mask=mask)[0], m(x2, mask=mask)[0]
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-6)
    assert not torch.allclose(y1[:, 5:], y2[:, 5:], atol=1e-6)


@pytest.mark.parametrize("masked", [False, True])
def test_built_in_attention_equals_manual(masked):
    """Same output and same gradients; only the score table is not available."""
    torch.manual_seed(0)
    m = MultiHeadAttention(N_STATE, N_HEAD)
    x = torch.randn(2, 40, N_STATE)
    mask = _causal(40) if masked else None
    results = []
    for m.use_sdpa in (False, True):
        m.zero_grad()
        inp = x.clone().requires_grad_()
        out, qk = m(inp, mask=mask)
        out.square().mean().backward()
        results.append((out.detach(), inp.grad, m.query.weight.grad.clone(), qk))
    (y0, gx0, gq0, qk0), (y1, gx1, gq1, qk1) = results
    _record(f"built-in vs manual (mask={masked})", y0, y1)
    assert torch.allclose(gx0, gx1, atol=1e-7) and torch.allclose(gq0, gq1, atol=1e-6)
    assert qk0 is not None and qk1 is None
