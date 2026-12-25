"""CTC head: text to classes, the loss and the forced aligner. No downloads needed."""

import itertools

import numpy as np
import pytest
import torch

from scribelake_voice.model import ctc
from scribelake_voice.model.ctc import BLANK, CHARS
from scribelake_voice.model.whisper import ADDED_LAYERS, ArchOptions, ModelDimensions, Whisper

TINY = ModelDimensions(n_mels=80, n_audio_ctx=100, n_audio_state=32, n_audio_head=2, n_audio_layer=1,
                       n_vocab=50, n_text_ctx=16, n_text_state=32, n_text_head=2, n_text_layer=1)


def frames(picture: str) -> np.ndarray:
    """One character per frame ("_" = blank) -> log-probabilities that clearly favour it."""
    x = np.full((len(picture), ctc.N_CLASSES), np.log(0.1 / 28), dtype=np.float32)
    for t, c in enumerate(picture):
        x[t, BLANK if c == "_" else CHARS.index(c)] = np.log(0.9)
    return x


def random_log_probs(batch: int, n_frames: int) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(batch, n_frames, ctc.N_CLASSES).log_softmax(-1).requires_grad_()


# -- text -----------------------------------------------------------------
def test_classes_match_the_head():
    assert ctc.N_CLASSES == ADDED_LAYERS["ctc_head"] == 29
    assert len(set(CHARS)) == 28 and BLANK not in ctc.text_to_ids(CHARS)


def test_text_becomes_only_the_28_characters():
    assert ctc.normalize_text("  Mister Quilter’s CAFÉ, well-known: 42! ") == "mister quilter's cafe well known"
    assert ctc.text_to_ids("Hi, Al") == [7, 8, 27, 0, 11]
    assert ctc.text_to_ids("") == ctc.text_to_ids("... 42") == []


# -- loss -----------------------------------------------------------------
def test_loss_is_the_sum_over_all_placements():
    log_probs = random_log_probs(1, 4)
    p = log_probs[0].detach().exp()
    total = 0.0
    for path in itertools.product([0, 1, BLANK], repeat=4):  # "ab" placed on 4 frames
        if [k for k, _ in itertools.groupby(path) if k != BLANK] == [0, 1]:
            total += np.prod([p[t, c].item() for t, c in enumerate(path)])
    assert ctc.ctc_loss(log_probs, ["ab"]).item() == pytest.approx(-np.log(total) / 2, rel=1e-5)


def test_loss_is_finite_for_empty_and_too_long_text():
    log_probs = random_log_probs(3, 20)
    texts = ["hello there", "", "far too long for twenty frames of audio"]
    loss = ctc.ctc_loss(log_probs, texts)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(log_probs.grad).all()
    # The text that cannot fit is left out, the other two count.
    assert (log_probs.grad[2] == 0).all() and (log_probs.grad[:2] != 0).any(dim=(1, 2)).all()
    assert torch.isclose(loss, ctc.ctc_loss(log_probs[:2], texts[:2]))
    # Empty text: every frame should be blank.
    assert torch.isclose(ctc.ctc_loss(log_probs[1:2], [""]), -log_probs[1, :, BLANK].mean())


def test_loss_is_zero_when_no_text_fits():
    log_probs = random_log_probs(1, 5)
    loss = ctc.ctc_loss(log_probs, ["hello"])  # 5 letters, but "ll" needs a blank: 6 frames
    loss.backward()
    assert loss.item() == 0 and (log_probs.grad == 0).all()
    assert ctc.ctc_loss(random_log_probs(1, 6), ["hello"]).item() > 0


def test_loss_is_the_same_under_autocast():
    torch.manual_seed(0)
    head, features = torch.nn.Linear(16, ctc.N_CLASSES), torch.randn(2, 30, 16)
    plain = ctc.ctc_loss(ctc.char_log_probs(head, features), ["hello", "you"])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert head(features).dtype == torch.bfloat16  # autocast is really on
        log_probs = ctc.char_log_probs(head, features)
        loss = ctc.ctc_loss(log_probs, ["hello", "you"])
    assert log_probs.dtype == loss.dtype == torch.float32
    assert torch.equal(loss, plain)


# -- aligner ---------------------------------------------------------------
def test_aligner_on_a_known_answer():
    #                             0123456789012345
    words = ctc.align_words(frames("__hh_i___ _yo_u_"), "Hi, you")
    assert [w.word for w in words] == ["Hi,", "you"]
    assert [(w.start, w.end) for w in words] == [pytest.approx((0.04, 0.12)), pytest.approx((0.22, 0.30))]
    assert words[0].tokens == ctc.text_to_ids("hi")
    assert words[0].probability == pytest.approx(0.9, abs=1e-4)


def test_double_letters_need_a_blank_between_them():
    first, last = ctc.forced_align(frames("hel_lo"), ctc.text_to_ids("hello"))
    assert first.tolist() == last.tolist() == [0, 1, 2, 4, 5]
    # The sound says one long "l". The path must still put a blank inside it.
    ids = ctc.text_to_ids("all")
    first, last = ctc.forced_align(frames("_allll_"), ids)
    assert first[2] - last[1] == 2
    # Different letters may touch, equal ones may not.
    assert ctc.frames_needed(ctc.text_to_ids("abc")) == 3 and ctc.frames_needed(ids) == 4
    with pytest.raises(ValueError, match="needs 4 frames"):
        ctc.forced_align(frames("all"), ids)


def test_aligner_finds_the_best_of_all_paths():
    rng = np.random.default_rng(0)
    for ids in ([0], [0, 0], [0, 1], [1, 0, 0], [0, 1, 0]):
        for n_frames in (4, 6):
            x = torch.tensor(rng.normal(size=(n_frames, ctc.N_CLASSES)) * 3).log_softmax(-1).numpy()
            valid = [p for p in itertools.product([0, 1, BLANK], repeat=n_frames)
                     if [k for k, _ in itertools.groupby(p) if k != BLANK] == ids]
            best = max(valid, key=lambda p: sum(x[t, c] for t, c in enumerate(p)))
            first, last = ctc.forced_align(x, ids)
            mine = np.full(n_frames, BLANK)
            for c, a, b in zip(ids, first, last):
                mine[a : b + 1] = c
            assert mine.tolist() == list(best)


def test_words_without_letters_and_empty_text():
    words = ctc.align_words(frames("_a__b_"), "42 a 7 b 9")
    assert [w.word for w in words] == ["42", "a", "7", "b", "9"]
    assert [round(w.start, 2) for w in words] == [0.0, 0.02, 0.04, 0.08, 0.10]
    assert [round(w.end, 2) for w in words] == [0.02, 0.04, 0.08, 0.10, 0.12]
    assert [w.probability > 0 for w in words] == [False, True, False, True, False]
    assert ctc.align_words(frames("___"), "") == []


def test_words_with_a_digit_get_no_confidence():
    words = ctc.align_words(frames("_the_ rd_ _day_"), "the 3rd day")
    assert [w.probability > 0.5 for w in words] == [True, False, True]
    assert words[1].probability == 0 and words[1].tokens == ctc.text_to_ids("rd")  # timed by its letters only


def test_one_minute_of_audio():
    rng = np.random.default_rng(0)
    text = " ".join("".join(rng.choice(list(CHARS[:26]), 5)) for _ in range(167))  # 1001 characters
    x = torch.tensor(rng.normal(size=(3000, ctc.N_CLASSES)), dtype=torch.float32).log_softmax(-1)
    words = ctc.align_words(x, text)
    assert [w.word for w in words] == text.split()
    assert all(a.start < a.end <= b.start for a, b in zip(words, words[1:])) and words[-1].end <= 60


# -- with a model ----------------------------------------------------------
def test_word_times_from_a_model_ignore_padding():
    torch.manual_seed(0)
    model = Whisper(TINY, ArchOptions(ctc_head=True)).eval()
    words = ctc.ctc_word_timestamps(model, torch.randn(80, 200), "so it is", num_frames=60)
    assert [w.word for w in words] == ["so", "it", "is"]
    assert words[-1].end <= 0.6  # 60 mel frames of 10 ms are real, the rest is padding
    with pytest.raises(ValueError, match="no CTC head"):
        ctc.ctc_word_timestamps(Whisper(TINY), torch.randn(80, 200), "so", num_frames=60)
