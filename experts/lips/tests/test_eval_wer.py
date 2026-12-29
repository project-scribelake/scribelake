"""WER scorer: hand-computed cases for edits, corpus WER, normaliser, numbers, bootstrap."""

import sys
from pathlib import Path

import pytest

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.evaluate.wer import (  # noqa: E402
    Normaliser, bootstrap_range, number_to_words, score_corpus, score_pair, summarise, word_errors,
)


def _e(ref, hyp):
    e = word_errors(ref.split(), hyp.split())
    return e["sub"], e["del"], e["ins"]


@pytest.mark.parametrize("ref,hyp,expected", [
    ("a b c", "a b c", (0, 0, 0)),
    ("a b c", "a x c", (1, 0, 0)),          # one wrong word
    ("a b c", "a c", (0, 1, 0)),            # one missing word
    ("a b", "a b c", (0, 0, 1)),            # one extra word
    ("a b c d", "", (0, 4, 0)),             # nothing said -> all deletions
    ("", "x y", (0, 0, 2)),
    ("a b c d e", "x b c e", (1, 1, 0)),    # a->x, d missing
    ("a b c d e", "x b c e f", (3, 0, 0)),  # 3 edits either way (1+1+1 or 3 subs): tie -> subs
    ("a b c", "z a b c", (0, 0, 1)),        # extra word at the start
    ("the cat sat", "cat sat on", (0, 1, 1)),
    ("a b", "x y", (2, 0, 0)),              # tie: prefer 2 subs over del+ins pairs
])
def test_word_errors_hand_computed(ref, hyp, expected):
    assert _e(ref, hyp) == expected


def test_score_pair_reference_example():
    """Same numbers as the reference script's WER for clip bbae2a (4/6)."""
    s = score_pair("bin blue at e two again", "BE BLUE 82 AGAIN", Normaliser())
    assert (s["sub"], s["del"], s["ins"], s["errors"], s["ref_words"]) == (2, 2, 0, 4, 6)
    s2 = score_pair("bin blue at e two again", "BE BLUE 82 AGAIN", Normaliser(digits_to_words=True))
    assert s2["hyp_norm"] == "be blue eighty two again" and s2["errors"] == 3


def test_corpus_wer_is_total_errors_over_total_words():
    r = score_corpus([("a b c d", "a b c x"), ("a b c d e f", "a")], Normaliser(), resamples=50)
    # 1 error / 4 words and 5 errors / 6 words -> 6/10 (not the mean of 0.25 and 0.83)
    assert r["errors"] == 6 and r["ref_words"] == 10
    assert r["wer"] == pytest.approx(0.6)
    assert r["normaliser"]["applied_to"] == "reference and hypothesis alike"
    assert len(r["per_utterance"]) == 2


@pytest.mark.parametrize("text,words", [
    ("HELLO, World!", ["hello", "world"]),
    ("  lots   of\tspace ", ["lots", "of", "space"]),
    ("I'M here", ["i'm", "here"]),
    ("well-known", ["well", "known"]),
    ("'quoted'", ["quoted"]),
])
def test_normaliser_default(text, words):
    assert Normaliser().words(text) == words


def test_normaliser_options():
    assert Normaliser(keep_apostrophes=False).words("I'M OK") == ["i", "m", "ok"]
    d = Normaliser(digits_to_words=True)
    assert d.words("BE BLUE 82 AGAIN") == ["be", "blue", "eighty", "two", "again"]
    assert d.words("1,000 people.") == ["one", "thousand", "people"]
    assert d.words("K42") == ["k42"]      # digits glued to letters are left alone
    assert Normaliser().words("82") == ["82"]  # off by default
    desc = d.describe()
    assert desc["digits_to_words"] is True and "digits -> English words" in desc["steps"]


@pytest.mark.parametrize("n,words", [
    (0, "zero"), (7, "seven"), (13, "thirteen"), (20, "twenty"), (82, "eighty two"),
    (100, "one hundred"), (105, "one hundred five"), (2026, "two thousand twenty six"),
    (1_000_000, "one million"), (-3, "minus three"),
])
def test_number_to_words(n, words):
    assert number_to_words(n) == words


def test_bootstrap_same_rate_everywhere_gives_a_point():
    lo, hi = bootstrap_range([1, 2, 3], [10, 20, 30], resamples=200)
    assert lo == pytest.approx(0.1) and hi == pytest.approx(0.1)


def test_bootstrap_is_repeatable_and_contains_the_estimate():
    errs, nref = [0, 5, 1, 3, 2, 6, 0, 1], [5, 6, 4, 6, 5, 7, 3, 5]
    a = bootstrap_range(errs, nref, resamples=1000, seed=0)
    assert a == bootstrap_range(errs, nref, resamples=1000, seed=0)
    assert a != bootstrap_range(errs, nref, resamples=1000, seed=1)
    wer = sum(errs) / sum(nref)
    assert a[0] < wer < a[1]


def test_summarise_by_group():
    utts = [{"errors": 1, "sub": 1, "del": 0, "ins": 0, "ref_words": 5, "video": "v1"},
            {"errors": 4, "sub": 2, "del": 1, "ins": 1, "ref_words": 5, "video": "v1"},
            {"errors": 0, "sub": 0, "del": 0, "ins": 0, "ref_words": 10, "video": "v2"}]
    s = summarise(utts, resamples=100, group_key="video")
    assert s["wer"] == pytest.approx(0.25) and s["groups"] == 2
    assert (s["sub"], s["del"], s["ins"]) == (3, 1, 1)
    assert s["wer_95_by_group"][0] <= s["wer"] <= s["wer_95_by_group"][1]
