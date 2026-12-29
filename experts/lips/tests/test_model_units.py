"""Unit tests of our Auto-AVSR rebuild that need no checkpoint and no reference code."""

import math

import pytest
import torch

import test_model_helpers as H  # noqa: F401  (puts src/ on sys.path)
from scribelake_lips.model import VSRModel, Tokenizer, beam_search, ctc_greedy, end_detect
from scribelake_lips.model.beam_search import Hypothesis
from scribelake_lips.model.blocks import RelPositionMultiHeadedAttention, RelPositionalEncoding
from scribelake_lips.model.ctc_prefix_score import CTCPrefixScorer
from scribelake_lips.model.frontend import VisualFrontend


def small_model(vocab=30):
    torch.manual_seed(0)
    return VSRModel(vocab=vocab, channels=64, n_head=4, hidden=128,
                    encoder_blocks=2, decoder_blocks=2, kernel_size=5).eval()


def test_frontend_shape():
    torch.manual_seed(0)
    fe = VisualFrontend().eval()
    with torch.no_grad():
        out = fe(torch.randn(2, 7, 1, 88, 88))
    assert out.shape == (2, 7, 512)


def test_full_size_shapes_and_param_count():
    model = VSRModel().eval()
    n = sum(p.numel() for p in model.parameters())
    # ~250M per the model zoo; the exact number is compared with the reference
    # and KEYS.txt in test_model_parity.py.
    assert 240e6 < n < 260e6, n
    with torch.no_grad():
        video = torch.randn(1, 9, 1, 88, 88)
        enc = model.encode(video)
        assert enc.shape == (1, 9, 768)
        assert model.ctc(enc).shape == (1, 9, 5049)
        logits = model.decoder(torch.tensor([[5048, 5, 6]]), enc)
        assert logits.shape == (1, 3, 5049)


def test_rel_shift_is_distance_lookup():
    """Entry (i, j) after rel_shift must be the score for distance i - j."""
    T = 6
    # Column k of the input holds distance (T-1) - k; put the distance itself there.
    dist = torch.arange(T - 1, -T, -1, dtype=torch.float32)
    x = dist.expand(1, 1, T, 2 * T - 1).clone()
    out = RelPositionMultiHeadedAttention.rel_shift(x)
    i = torch.arange(T).view(T, 1)
    j = torch.arange(T).view(1, T)
    assert torch.equal(out[0, 0], (i - j).float())


def test_rel_pos_table_centre_is_distance_zero():
    pe = RelPositionalEncoding(8, 0.0).table(5, torch.zeros(1))
    assert pe.shape == (1, 9, 8)
    zero = pe[0, 4]
    assert torch.allclose(zero[0::2], torch.zeros(4)) and torch.allclose(zero[1::2], torch.ones(4))


def test_decoder_cache_matches_full_pass():
    model = small_model()
    enc = model.encode(torch.randn(1, 8, 1, 88, 88))
    tokens = torch.tensor([[29, 3, 7, 11, 2]])
    with torch.no_grad():
        full = torch.log_softmax(model.decoder(tokens, enc), dim=-1)
        cache = None
        for L in range(1, tokens.shape[1] + 1):
            step, cache = model.decoder.forward_one_step(tokens[:, :L], enc, cache=cache)
            assert torch.allclose(step[0], full[0, L - 1], atol=1e-5)


def test_ctc_prefix_eos_score_equals_ctc_loss():
    """psi(h + <eos>) must be the full CTC probability of h (checked with torch's CTC loss)."""
    torch.manual_seed(0)
    T, V, eos = 12, 8, 7
    logp = torch.log_softmax(torch.randn(T, V), dim=-1)
    scorer = CTCPrefixScorer(logp, blank=0, eos=eos)
    state = scorer.init_state()
    yseq = torch.tensor([[eos]])
    for token in [3, 3, 5]:
        scores, full = scorer.score(yseq, state)
        state = CTCPrefixScorer.select(full, torch.tensor([0]), torch.tensor([token]))
        yseq = torch.cat([yseq, torch.tensor([[token]])], 1)
    _, full = scorer.score(yseq, state)
    log_p_h = full[1][0, eos]
    loss = torch.nn.functional.ctc_loss(logp.unsqueeze(1), torch.tensor([[3, 3, 5]]),
                                        torch.tensor([T]), torch.tensor([3]),
                                        blank=0, reduction="sum")
    assert math.isclose(float(log_p_h), -float(loss), rel_tol=1e-5)


def test_beam_search_runs_and_ctc_only_matches_greedy_when_peaky():
    """With CTC alone and very confident (one-hot-like) frames, beam = greedy CTC."""
    model = small_model(vocab=10)
    # Replace the CTC head's output by hand-made, very confident frame scores.
    frames = [0, 3, 3, 0, 5, 0, 0, 2, 2, 0]
    logits = torch.full((len(frames), 10), -20.0)
    logits[torch.arange(len(frames)), torch.tensor(frames)] = 0.0
    model.ctc.forward = lambda x: torch.log_softmax(logits, -1).unsqueeze(0)
    enc = torch.zeros(len(frames), 64)
    hyps = beam_search(model, enc, beam_size=4, ctc_weight=1.0)
    assert hyps[0].yseq[1:-1] == ctc_greedy(torch.log_softmax(logits, -1)) == [3, 5, 2]


def test_beam_search_small_model_returns_sorted():
    model = small_model()
    enc = model.encode(torch.randn(1, 10, 1, 88, 88))[0]
    hyps = beam_search(model, enc.detach(), beam_size=5)
    assert hyps and all(h.yseq[0] == 29 and h.yseq[-1] == 29 for h in hyps)
    assert [h.score for h in hyps] == sorted((h.score for h in hyps), reverse=True)


def test_end_detect():
    ended = [Hypothesis([1, 2, 1], -1.0)]
    assert not end_detect(ended, 3)
    ended += [Hypothesis([1] * 5, -50.0), Hypothesis([1] * 4, -50.0), Hypothesis([1] * 3, -50.0)]
    # lengths i, i-1, i-2 = 5, 4, 3 all far worse than the best
    assert end_detect([Hypothesis([1, 2, 9, 1], -1.0)] + ended[1:], 5) is False  # best has length 4
    assert end_detect([Hypothesis([1, 1], -1.0)] + ended[1:], 5)


def test_tokenizer_roundtrip_ids():
    tok = Tokenizer()
    assert len(tok) == 5049 and tok.eos == 5048 and tok.token_list[0] == "<blank>"
    ids = [tok.piece_to_id["\u2581HELLO"], tok.piece_to_id["\u2581WORLD"], tok.eos]
    assert tok.decode(ids) == "HELLO WORLD"


def test_tokenizer_encode_with_sentencepiece():
    pytest.importorskip("sentencepiece")
    tok = Tokenizer()
    assert tok.decode(tok.encode("HELLO WORLD")) == "HELLO WORLD"
