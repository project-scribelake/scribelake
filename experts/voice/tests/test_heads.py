"""Tag labels, tag loss and the confidence head. No downloads: a tiny random model is enough."""

import numpy as np
import pytest
import torch

from scribelake_voice.model.decode import greedy_decode, suppressed_tokens
from scribelake_voice.model.heads import (
    TAGS, ConfidenceHead, is_loop, load_head, log_odds, mean_tags, save_head, span_labels, tag_labels, tag_logits,
    tag_loss, tag_probabilities, word_inputs,
)
from scribelake_voice.model.timing import WordTiming
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import ArchOptions, ModelDimensions, Whisper

# Real vocabulary and number of heads (word times need them), everything else small.
TINY = ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2, n_audio_layer=1,
                       n_vocab=51864, n_text_ctx=448, n_text_state=32, n_text_head=8, n_text_layer=6)


def tiny(tag_head=True):
    torch.manual_seed(0)
    model = Whisper(TINY, ArchOptions(tag_head=tag_head))
    torch.nn.init.normal_(model.decoder.positional_embedding, std=0.5)
    model.encoder.variable_length = True
    return model.eval()


# -- labels ----------------------------------------------------------------
def test_tag_order_never_changes():
    assert TAGS == ("speech", "music", "noise")


@pytest.mark.parametrize("span, on", [
    ((0, 320), [0]),                # exactly one frame
    ((320, 960), [1, 2]),
    ((160, 640), [0, 1]),           # half of frame 0: on
    ((161, 640), [1]),              # one sample less than half: off
    ((0, 479), [0]),                # frame 1 not half covered
    ((0, 480), [0, 1]),
    ((400, 500), []),               # shorter than half a frame
    ((1200, 99999), [4]),           # runs past the end; frame 3 only a quarter covered
    ((-100, 320), [0]),
    ((640, 640), []),               # empty span
])
def test_partly_covered_frames(span, on):
    assert np.flatnonzero(span_labels([span], 5)).tolist() == on


def test_pieces_in_one_frame_add_up_but_overlaps_count_once():
    assert span_labels([(0, 80), (240, 320)], 1).tolist() == [True]
    assert span_labels([(0, 80), (0, 80)], 1).tolist() == [False]


def test_labels_of_a_batch():
    y = tag_labels(speech=[[(0, 640)], []], music=[[(320, 960)], [(0, 960)]], noise=[[], []], n_frames=3)
    assert y.dtype == torch.float32 and y.shape == (2, 3, 3)
    assert y[0].tolist() == [[1, 0, 0], [1, 1, 0], [0, 1, 0]]  # speech and music overlap in the middle
    assert y[1].tolist() == [[0, 1, 0]] * 3


# -- loss ------------------------------------------------------------------
def test_loss_by_hand():
    # log(1 + e^-x) for a true tag, log(1 + e^x) for a false one, averaged over the 3 tags
    logits, labels = torch.tensor([[[0.0, 2.0, -1.0]]]), torch.tensor([[[1.0, 1.0, 0.0]]])
    by_hand = (np.log(2) + np.log(1 + np.exp(-2)) + np.log(1 + np.exp(-1))) / 3
    assert tag_loss(logits, labels).item() == pytest.approx(by_hand, abs=1e-6)


def test_tags_are_independent():
    logits = torch.tensor([[[5.0, 5.0, 5.0]]], requires_grad=True)
    p = torch.sigmoid(logits)
    assert (p > 0.99).all()  # all three can be on together, a softmax could not do that
    tag_loss(logits, torch.tensor([[[1.0, 1.0, 1.0]]])).backward()
    assert torch.allclose(logits.grad, logits.grad[0, 0, 0].expand_as(logits))


def test_tag_scores_and_loss_stay_in_float32_under_autocast():
    model = tiny()
    x = torch.randn(1, 4, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert model.tag_head(x).dtype == torch.bfloat16  # what would happen without care
        logits = tag_logits(model, x.to(torch.bfloat16))
        loss = tag_loss(logits, torch.zeros(1, 4, 3))
    assert logits.dtype == torch.float32 and loss.dtype == torch.float32
    assert torch.equal(tag_logits(model, x.to(torch.bfloat16)), logits)


def test_no_tag_head_is_a_clear_error():
    with pytest.raises(ValueError, match="no tag head"):
        tag_logits(tiny(tag_head=False), torch.randn(1, 4, 32))


def test_mean_tags_during_a_word():
    p = torch.arange(10.0)[:, None].expand(10, 3)
    assert mean_tags(p, 0.04, 0.10).tolist() == [3.0] * 3  # frames 2, 3, 4
    assert mean_tags(p, 0.04, 0.04).tolist() == [2.0] * 3  # no length: one frame
    assert mean_tags(p, 0.30, 0.40).tolist() == [9.0] * 3  # past the end: last frame


# -- inputs of the confidence head -----------------------------------------
@torch.no_grad()
def test_state_is_the_vector_the_token_was_chosen_from():
    model, tok = tiny(), get_tokenizer()
    mel = torch.randn(1, 80, 200)
    tokens = greedy_decode(model, mel, tok, max_new_tokens=12)
    assert len(tokens) >= 5
    features = model.encoder(mel)
    words = [WordTiming("x", [t], 0.1 * i, 0.1 * i + 0.1, 0.5) for i, t in enumerate(tokens)]
    state, probability, tags = word_inputs(model, tok, features, words)
    assert state.shape == (len(tokens), 32) and probability.tolist() == [0.5] * len(tokens)
    scores = state @ model.decoder.token_embedding.weight.T
    scores[:, suppressed_tokens(tok)] = -np.inf
    scores[0, tok.encode(" ") + [tok.eot]] = -np.inf  # also forbidden at the first step
    assert scores.argmax(dim=1).tolist() == tokens
    assert torch.allclose(tags[1], tag_probabilities(model, features)[0, 5:10].mean(0))

    # A word made of two tokens gets the average of both.
    pair = [WordTiming("xy", tokens[:2], 0.0, 0.1, 0.5)] + words[2:]
    assert torch.allclose(word_inputs(model, tok, features, pair)[0][0], state[:2].mean(0), atol=1e-5)
    assert word_inputs(tiny(tag_head=False), tok, features, words)[2] is None


# -- the head itself -------------------------------------------------------
@pytest.mark.parametrize("off, n_in", [(None, 12), ("use_state", 4), ("use_probability", 11), ("use_tags", 9)])
def test_inputs_can_be_switched_off(off, n_in):
    torch.manual_seed(3)
    head = ConfidenceHead(n_state=8, hidden=16, **({off: False} if off else {}))
    state, probability, tags = torch.randn(5, 8), torch.rand(5), torch.rand(5, 3)
    assert head.join(state, probability, tags).shape == (5, n_in)
    before = head.confidence(state, probability, tags)
    assert before.shape == (5,) and ((before > 0) & (before < 1)).all()
    changed = {"use_state": (state + 1, probability, tags), "use_probability": (state, probability / 2, tags),
               "use_tags": (state, probability, tags / 2)}
    for name, inputs in changed.items():
        assert torch.equal(head.confidence(*inputs), before) == (name == off)


def test_bad_inputs_are_clear_errors():
    with pytest.raises(ValueError, match="at least one"):
        ConfidenceHead(use_state=False, use_probability=False, use_tags=False)
    with pytest.raises(ValueError, match="no tag head"):
        ConfidenceHead(n_state=8).confidence(torch.randn(2, 8), torch.rand(2), None)
    certain = ConfidenceHead(n_state=8).confidence(torch.randn(2, 8), torch.tensor([0.0, 1.0]), torch.rand(2, 3))
    assert torch.isfinite(certain).all()


def test_log_odds_keep_the_order_of_almost_certain_words():
    p = torch.tensor([0.5, 0.99999, 0.999999, 0.9999998, 0.9999999, 1.0])
    x = log_odds(p)
    assert x[0] == 0 and torch.isfinite(x).all() and (x.diff() > 0).all()


def test_temperature_changes_confidence_but_not_the_order():
    torch.manual_seed(1)
    head = ConfidenceHead(n_state=8)
    inputs = torch.randn(20, 8), torch.rand(20), torch.rand(20, 3)
    sharp = head.confidence(*inputs)
    head.temperature.fill_(4.0)
    soft = head.confidence(*inputs)
    assert torch.allclose(torch.logit(soft) * 4, torch.logit(sharp), atol=1e-4)
    assert torch.equal(soft.argsort(), sharp.argsort())


@pytest.mark.parametrize("use_state", [True, False])
def test_head_can_start_from_the_probability(use_state, tmp_path):
    torch.manual_seed(4)
    head = ConfidenceHead(n_state=8, use_state=use_state, start_from_probability=True)
    head.scale.fill_(0.5)
    head.shift.fill_(-0.3)
    head.mean.fill_(0.2)  # must not matter: the raw log-odds are used, not the standardised ones
    state, probability, tags = torch.randn(6, 8), torch.rand(6), torch.rand(6, 3)
    line = torch.sigmoid(0.5 * log_odds(probability) - 0.3).float()
    assert torch.allclose(head.confidence(state, probability, tags), line)  # the layers add nothing yet
    torch.nn.init.normal_(head.layers[-1].weight)
    before = head.confidence(state, probability, tags)
    assert not torch.allclose(before, line)
    save_head(head, tmp_path / "head.pt")
    assert torch.equal(load_head(tmp_path / "head.pt")[0].confidence(state, probability, tags), before)


def test_no_probability_no_start_from_it():
    torch.manual_seed(5)
    plain = ConfidenceHead(n_state=8, use_probability=False)
    torch.manual_seed(5)
    asked = ConfidenceHead(n_state=8, use_probability=False, start_from_probability=True)
    assert asked.settings == plain.settings and not asked.settings["start_from_probability"]
    assert all(torch.equal(a, b) for a, b in zip(asked.state_dict().values(), plain.state_dict().values(), strict=True))
    assert not ConfidenceHead(n_state=8).settings["start_from_probability"]  # off unless asked for


def test_loops_are_spotted_from_the_text_alone():
    assert is_loop("dead " + "said " * 200) and is_loop("and why indulged in poetic fantasies " * 30)
    assert not is_loop("") and not is_loop("no no no")
    assert not is_loop("wabi on the other hand was an indian in appearance from his moccasins to the crown of his "
                       "head swarthy sinewy as agile as a lynx and with every instinct in him crying for the life of "
                       "the wild")


def test_save_and_load(tmp_path):
    torch.manual_seed(2)
    head = ConfidenceHead(n_state=8, hidden=5, use_tags=False)
    for name, value in (("mean", 0.3), ("std", 2.0), ("temperature", 1.7)):
        getattr(head, name).fill_(value)
    save_head(head, tmp_path / "new" / "head.pt", {"note": "x"})
    again, meta = load_head(tmp_path / "new" / "head.pt")
    assert meta == {"note": "x"} and again.settings == head.settings
    inputs = torch.randn(6, 8), torch.rand(6)
    assert torch.equal(again.confidence(*inputs), head.confidence(*inputs))
    assert (tmp_path / "new" / "head.pt").stat().st_size < 20_000
