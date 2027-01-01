"""Candidate new layers start switched off: the model still equals the original.

Random-weight tests always run; the real-checkpoint test needs data/weights and
data/reference_outputs (git-ignored) and is skipped otherwise.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from scribelake_lips.model.model import VSRModel
from scribelake_lips.model_ext import (AttentionPool2d, RobustVSRModel, StageFiLM, freeze_base,
                                       load_robust, new_parameter_count, set_base_eval)

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth"
REF_OUT = ROOT / "data" / "reference_outputs"
ALL_ON = dict(use_film=True, use_attn_pool=True, use_visibility=True)


def _small(**flags):
    """Small random model (2+1 blocks) so the tests stay fast."""
    kw = dict(encoder_blocks=2, decoder_blocks=1)
    torch.manual_seed(0)
    base = VSRModel(**kw).eval()
    robust = RobustVSRModel(**flags, **kw)
    result = robust.load_state_dict(base.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert all(k.startswith("ext_") for k in result.missing_keys)
    return base, robust.eval()


def _inputs(t=12, seed=1):
    g = torch.Generator().manual_seed(seed)
    video = torch.randn(1, t, 1, 88, 88, generator=g)
    face_px = 20 + 80 * torch.rand(1, t, generator=g)
    yaw = 60 * (torch.rand(1, t, generator=g) - 0.5)
    tokens = torch.randint(1, 5048, (1, 5), generator=g)
    return video, face_px, yaw, tokens


def test_stage_film_and_attention_pool_are_identity_at_init():
    x = torch.randn(6, 64, 5, 5)
    assert torch.equal(StageFiLM(64)(x, torch.randn(6, 2)), x)
    y = torch.randn(6, 512, 3, 3)
    assert torch.equal(AttentionPool2d(512)(y), torch.nn.AdaptiveAvgPool2d(1)(y).flatten(1))


@pytest.mark.parametrize("flags", [{}, {"use_film": True}, {"use_attn_pool": True},
                                   {"use_visibility": True}, ALL_ON])
def test_switched_off_equals_original_random_weights(flags):
    base, robust = _small(**flags)
    video, face_px, yaw, tokens = _inputs()
    with torch.no_grad():
        ref = base.encode(video)
        enc, q = robust.encode_robust(video, face_px=face_px, yaw=yaw)
        assert torch.equal(enc, ref), (enc - ref).abs().max().item()     # bit-exact
        assert torch.equal(robust.ctc(enc), base.ctc(ref))
        assert torch.equal(robust.decoder(tokens, enc), base.decoder(tokens, ref))
        assert torch.equal(robust.encode(video), ref)
    if flags.get("use_visibility"):
        assert q.shape == (1, 12) and bool(((q > 0) & (q < 1)).all())
    else:
        assert q is None


def test_missing_frames_mask_matches_original_padding_mask():
    base, robust = _small(**ALL_ON)
    video, *_ = _inputs()
    missing = torch.zeros(1, 12, dtype=torch.bool)
    missing[0, 4:7] = True
    with torch.no_grad():
        ours, _ = robust.encode_robust(video, missing=missing)
        ref = base.encode(video, mask=(~missing).unsqueeze(1))
        assert torch.equal(ours, ref)
        assert not torch.equal(ours, base.encode(video))   # the mask really does something


def test_gradients_reach_new_layers_and_freeze_works():
    _, robust = _small(**ALL_ON)
    trainable = freeze_base(robust)
    assert trainable and all(n.startswith("ext_") for n in trainable)
    robust.train()
    set_base_eval(robust)
    assert not robust.frontend.training and robust.ext_vis.training
    video, face_px, yaw, _ = _inputs()
    enc, q = robust.encode_robust(video, face_px=face_px, yaw=yaw)
    (enc.square().mean() + q.mean()).backward()
    for name in ["ext_film.stages.0.mlp.2.weight", "ext_film.stages.3.mlp.2.bias",
                 "ext_pool.score.weight", "ext_vis.gates", "ext_vis.net.3.bias"]:
        grad = dict(robust.named_parameters())[name].grad
        assert grad is not None and grad.abs().sum() > 0, name
    assert all(p.grad is None for n, p in robust.named_parameters() if not n.startswith("ext_"))


def test_new_parameter_count_full_size():
    model = RobustVSRModel(**ALL_ON)
    base = sum(p.numel() for p in VSRModel().parameters())
    assert sum(p.numel() for p in model.parameters()) == base + new_parameter_count(model)
    assert base == 250_383_410


@pytest.mark.skipif(not CKPT.exists() or not (REF_OUT / "READY").exists(),
                    reason="needs data/weights and data/reference_outputs")
def test_switched_off_equals_original_real_checkpoint():
    model, report = load_robust(CKPT, **ALL_ON)
    assert report["loaded"] == 767 and all(k.startswith("ext_") for k in report["new_keys"])
    vid = sorted(p.stem for p in REF_OUT.glob("*.npz"))[0]
    ref = np.load(REF_OUT / f"{vid}.npz")
    video = torch.from_numpy(ref["model_input"]).unsqueeze(0)
    t = video.shape[1]
    face_px = torch.full((1, t), 40.0)
    with torch.no_grad():
        original = VSRModel.encode(model, video)                 # original modules only
        ours, q = model.encode_robust(video, face_px=face_px)
        assert torch.equal(ours, original)
        assert (ours[0] - torch.from_numpy(ref["encoder_out"])).abs().max().item() < 1e-4
        ys = torch.from_numpy(ref["token_ids"][:-1]).unsqueeze(0)
        assert torch.equal(model.decoder(ys, ours), model.decoder(ys, original))
    # VSRModel.transcribe would call our encode override, so decode the original encoding directly
    from scribelake_lips.model.beam_search import greedy_attention
    from scribelake_lips.model.tokenizer import default_tokenizer
    text_original = default_tokenizer().decode(greedy_attention(model, original[0]))
    assert model.transcribe(video[0], method="greedy", face_px=face_px[0]) == text_original
