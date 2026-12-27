"""Metrics against small examples worked out by hand (arithmetic in the comments)."""

import math
import time

import numpy as np
import pytest

from scribelake_music.train import metrics as M


def _two(music, speech=None):
    """Music column [n, T] (and speech column) -> [n, T, 2]."""
    music = np.asarray(music)
    return np.stack([music, np.zeros_like(music) if speech is None else np.asarray(speech)], axis=-1)


def _random_conditions(rng, n=3, steps=6, repeat=4, decimals=1):
    """All seven conditions, with block-like scores and many equal values."""
    scores, labels = {}, {}
    for c in M.ALL_CONDITIONS:
        y = rng.random((n, steps * repeat, 2)) < 0.5
        y[0, 0, :] = True  # never without a positive label
        if c in ("speech_only", "noise_only"):
            y[..., M.MUSIC] = False
        labels[c] = y
        scores[c] = np.repeat(rng.random((n, steps, 2)).round(decimals), repeat, axis=1).astype(np.float32)
    return scores, labels


# --------------------------------------------------------------- counts and F1

def test_counts_and_f1_by_hand():
    scores = np.array([0.9, 0.8, 0.5, 0.4, 0.1])
    labels = np.array([1, 0, 1, 1, 0])
    # threshold 0.5: marked = first three (0.5 counts, because >=)
    # right: 0.9, 0.5 -> tp 2; wrong: 0.8 -> fp 1; missed: 0.4 -> fn 1; 0.1 -> tn 1
    assert M.counts(scores, labels, 0.5) == (2, 1, 1, 1)
    # F1 = 2*2 / (2*2 + 1 + 1) = 4/6 = 66.67
    assert M.f1(2, 1, 1) == pytest.approx(400 / 6)


def test_f1_edge_cases():
    assert math.isnan(M.f1(0, 5, 0))  # no music in the labels: F1 has no meaning
    assert math.isnan(M.f1(0, 0, 0))
    assert M.f1(0, 0, 7) == 0.0       # music exists, nothing found
    assert M.f1(9, 0, 0) == 100.0


def test_all_music_and_no_music():
    s = np.full((2, 10), 0.7)
    assert M.counts(s, np.ones((2, 10)), 0.5) == (20, 0, 0, 0)
    assert M.counts(s, np.zeros((2, 10)), 0.5) == (0, 20, 0, 0)
    assert M.false_alarm_pct(20, 0) == 100.0
    assert M.false_alarm_pct(5, 15) == 25.0  # 5 of 20
    assert math.isnan(M.false_alarm_pct(0, 0))


def test_always_music_is_not_perfect_on_half_music_clips():
    labels = np.zeros((4, 1000), bool)
    labels[:, :500] = True
    # tp 2000, fp 2000, fn 0 -> 4000 / 6000 = 66.67, not 100
    assert M.f1(*M.counts(np.ones((4, 1000)), labels, 0.5)[:3]) == pytest.approx(200 / 3)


def test_threshold_is_not_rounded_to_float32():
    # float32(0.7) is 0.69999999, which is below 0.7
    assert M.counts(np.array([0.7], np.float32), [1], 0.7) == (0, 0, 1, 0)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        M.counts([0.1, float("nan")], [0, 1], 0.5)
    with pytest.raises(ValueError):
        M.counts(np.zeros((2, 3)), np.zeros((3, 2)), 0.5)


def test_clip_counts_add_up_to_counts():
    rng = np.random.default_rng(0)
    s, y = rng.random((5, 40)), rng.random((5, 40)) < 0.4
    c = M.clip_counts(s, y, 0.3)
    assert c.shape == (5, 4) and tuple(c.sum(0)) == M.counts(s, y, 0.3)
    keep = np.zeros((5, 40), bool)
    keep[:, :10] = True
    assert (M.clip_counts(s, y, 0.3, keep) == M.clip_counts(s[:, :10], y[:, :10], 0.3)).all()


# ----------------------------------------------------------------- thresholds

def test_choose_threshold_by_hand():
    # Condition A: scores .9 .6 .3, music on the first two.
    #   t=.9: 2*1/(1+2)=66.7   t=.6: 2*2/(2+2)=100   t=.3: 2*2/(3+2)=80
    # Condition B: scores .8 .5 .2, music on the first only.
    #   t=.8: 2*1/(1+1)=100    t=.5: 2*1/(2+1)=66.7  t=.2: 2*1/(3+1)=50
    # Mean per candidate: .9 -> (66.7+0)/2=33.3; .8 -> (66.7+100)/2=83.3;
    #   .6 -> (100+100)/2=100; .5 -> (100+66.7)/2=83.3; the rest is lower.
    scores = {"a": _two([[.9, .6, .3]]), "b": _two([[.8, .5, .2]])}
    labels = {"a": _two([[1, 1, 0]]), "b": _two([[1, 0, 0]])}
    assert M.choose_threshold(scores, labels, conditions=("a", "b")) == 0.6


def test_threshold_ties_take_the_highest():
    # Scores .8 .4 .2 .1, music on 1st and 4th (P = 2).
    # t=.8: 2*1/(1+2)=66.7; .4: 2/(2+2)=50; .2: 2/(3+2)=40; .1: 4/(4+2)=66.7
    # .8 and .1 are equally good -> .8, which marks less.
    assert M.choose_threshold({"a": _two([[.8, .4, .2, .1]])}, {"a": _two([[1, 0, 0, 1]])}, ("a",)) == 0.8


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("squeeze", ["normal", "tiny", "near_one"])
def test_threshold_equals_brute_force(seed, squeeze):
    scores, labels = _random_conditions(np.random.default_rng(seed))
    if squeeze == "tiny":
        scores = {c: s * np.float32(1e-3) for c, s in scores.items()}
    if squeeze == "near_one":
        scores = {c: 1 - s * np.float32(1e-6) for c, s in scores.items()}

    def mean_f1(t):
        return np.mean([M.f1(*M.counts(scores[c][..., 0], labels[c][..., 0], t)[:3]) for c in M.MUSIC_CONDITIONS])

    values = np.unique(np.concatenate([scores[c][..., 0].ravel() for c in M.MUSIC_CONDITIONS]).astype(float))
    # every score, every gap between two scores, and beyond both ends
    tries = np.concatenate([values, (values[1:] + values[:-1]) / 2, [values[0] - 1, values[-1] + 1]])
    best = max(mean_f1(t) for t in tries)
    chosen = M.choose_threshold(scores, labels)
    assert mean_f1(chosen) == pytest.approx(best, abs=1e-9)
    # tie rule: every higher score is really worse
    assert all(mean_f1(t) < best - 1e-10 for t in values[values > chosen])


def test_choose_threshold_refuses_missing_or_empty_conditions():
    scores, labels = _random_conditions(np.random.default_rng(0))
    without = {c: v for c, v in scores.items() if c != "music_equal"}
    with pytest.raises(ValueError, match="music_equal"):
        M.choose_threshold(without, labels)
    labels["music_equal"][..., 0] = False
    with pytest.raises(ValueError, match="no positive"):
        M.choose_threshold(scores, labels)


def test_threshold_for_false_alarms_by_hand():
    s, y = np.array([[.9, .8, .7, .6, .5]]), np.zeros((1, 5))

    def fa(t):
        return M.false_alarm_pct(*np.array(M.counts(s, y, t))[[1, 3]])

    # start .55 marks 4 of 5 = 80%. At most 40% = 2 frames: .7 must go, .8 may stay.
    t = M.threshold_for_false_alarms(s, y, 40.0, start=0.55)
    assert 0.7 < t < 0.7001 and fa(t) == 40.0
    # 39% allows only 1 frame (2 would be 40%), so .8 must go too
    t = M.threshold_for_false_alarms(s, y, 39.0, start=0.55)
    assert 0.8 < t < 0.8001 and fa(t) == 20.0
    # 0% allowed: just above the highest score
    assert fa(M.threshold_for_false_alarms(s, y, 0.0, start=0.55)) == 0.0
    # already low enough: never lowered
    assert M.threshold_for_false_alarms(s, y, 90.0, start=0.55) == 0.55


def test_threshold_for_false_alarms_with_ties_and_saturation():
    # Two frames share .9. One may stay (25% of 4), but they go together.
    s = np.array([[.9, .9, .5, .1]])
    t = M.threshold_for_false_alarms(s, np.zeros((1, 4)), 25.0, start=0.2)
    assert M.counts(s, np.zeros((1, 4)), t)[1] == 0
    ones = np.ones((1, 4), np.float32)
    t = M.threshold_for_false_alarms(ones, np.zeros((1, 4)), 0.0, start=0.2)
    assert M.counts(ones, np.zeros((1, 4)), t)[1] == 0


# ------------------------------------------------------------------ intervals

def test_bootstrap_uses_groups_not_clips():
    good, bad = [10, 0, 0, 10], [0, 0, 10, 10]  # F1 100 and F1 0
    c = np.array([good] * 5 + [bad] * 5)
    # Everything from one song: every resample is the same -> zero width.
    # Pooled: tp 50, fn 50 -> 100 / 150 = 66.67
    low, high = M.bootstrap_ci(c, ["song"] * 10, seed=0)
    assert low == high == pytest.approx(200 / 3)
    # Two songs: a quarter of the draws are "good, good" and a quarter "bad, bad",
    # so the middle 95% reaches both ends.
    assert M.bootstrap_ci(c, ["a"] * 5 + ["b"] * 5, seed=0) == (0.0, 100.0)
    # Ten independent clips: narrower than two songs. None = each clip on its own.
    low, high = M.bootstrap_ci(c, None, seed=0)
    assert 0 < low < 200 / 3 < high <= 100
    assert (low, high) == M.bootstrap_ci(c, [None] * 10, seed=0) == M.bootstrap_ci(c, list(range(10)), seed=0)


def test_bootstrap_is_deterministic_and_handles_false_alarms():
    c = np.array([[0, k, 0, 10 - k] for k in range(10)])
    a = M.bootstrap_ci(c, None, seed=3, statistic="false_alarm")
    assert a == M.bootstrap_ci(c, None, seed=3, statistic="false_alarm")
    assert a != M.bootstrap_ci(c, None, seed=4, statistic="false_alarm")
    assert a[0] < 45 < a[1]  # pooled: 45 of 100 frames
    assert all(math.isnan(v) for v in M.bootstrap_ci(c, None, seed=0))  # F1 without music


def test_paired_bootstrap():
    before = np.array([[k, 0, 10 - k, 10] for k in range(1, 9)])
    # The same model twice: no change in any resample, although each has a wide interval.
    assert M.paired_bootstrap_ci(before, before, None, seed=0) == (0.0, 0.0)
    after = before + np.array([1, 0, -1, 0])  # one more frame found in every clip
    low, high = M.paired_bootstrap_ci(before, after, None, seed=0)
    assert 0 < low < high
    with pytest.raises(ValueError):  # different labels = not the same clips
        M.paired_bootstrap_ci(before, before + 1, None, seed=0)


# -------------------------------------------------------------------- summary

def test_summarise_by_hand():
    # 4 frames per clip, one clip per condition. Music on in frames 0 and 1.
    # Music scores .9 .6 .4 .1 -> best threshold .6 gives F1 100 everywhere.
    scores = {c: _two([[.9, .6, .4, .1]], [[.8, .7, .2, .1]]) for c in M.MUSIC_CONDITIONS}
    labels = {c: _two([[1, 1, 0, 0]], [[1, 0, 1, 0]]) for c in M.MUSIC_CONDITIONS}
    scores["speech_only"] = _two([[.7, .1, .1, .1]], [[.9, .9, .9, .9]])  # 1 of 4 marked = 25%
    labels["speech_only"] = _two([[0, 0, 0, 0]], [[1, 1, 1, 1]])
    scores["noise_only"] = _two([[.7, .8, .1, .1]], [[0, 0, 0, 0]])  # 2 of 4 = 50%
    labels["noise_only"] = _two([[0, 0, 0, 0]])
    # Normal music alone, 3 of its 4 frames. It has its own F1 row, but is not in the mean.
    scores["music_normal_alone"] = _two([[.1, .1, .1, .1]], [[.9, .1, .1, .1]])
    labels["music_normal_alone"] = _two([[1, 1, 1, 0]], [[0, 0, 0, 0]])
    out = M.summarise(scores, labels)
    assert out["threshold"] == 0.6
    assert out["mean_music_f1"] == 100.0 and out["music_f1"] == {c: 100.0 for c in M.MUSIC_CONDITIONS}
    assert out["speech_only_false_alarm_pct"] == 25.0
    assert out["noise_only_false_alarm_pct"] == 50.0
    # Speech: frame 1 of the music clips (music on, nobody talking) is left out, so
    # its .7 is no false positive. t=.2 finds .8 and .2 in all, plus 4 speech_only: F1 100.
    assert out["speech_threshold"] == 0.2 and out["speech_f1"] == 100.0
    assert out["music_as_speech_pct"] is None  # nobody said which songs have singing

    # Thresholds given by the caller are used as they are. At .95 nothing is found.
    out = M.summarise(scores, labels, threshold=0.95, speech_threshold=0.5)
    assert out["threshold"] == 0.95 and out["mean_music_f1"] == 0.0
    # speech: tp = 4*1 + 4 = 8, fn = 4 -> 16 / 20 = 80
    assert out["speech_f1"] == pytest.approx(80.0)


def test_speech_in_music_counts_unless_the_song_is_sung():
    # One clip per condition: the music plays in frames 0 to 3 of 4, and only
    # "music_equal" and "speech_only" have speech. Speech scores as written here.
    music = _two([[.9] * 4], [[.8, .6, .1, .1]])
    scores = {c: music for c in M.WITH_MUSIC}
    labels = {c: _two([[1, 1, 1, 1]]) for c in M.WITH_MUSIC}
    labels["music_equal"] = _two([[1, 1, 1, 1]], [[1, 1, 1, 1]])
    scores["music_equal"] = _two([[.9] * 4], [[.8, .8, .8, .8]])
    scores["speech_only"], labels["speech_only"] = _two([[.1] * 4], [[.9] * 4]), _two([[0] * 4], [[1] * 4])
    scores["noise_only"], labels["noise_only"] = _two([[.1] * 4]), _two([[0] * 4])
    nobody = {c: np.array([False]) for c in M.ALL_CONDITIONS}

    # No singing: every frame counts. At .7, frame 0 of the four other music
    # clips is wrong: tp 8, fp 4 -> 16 / 20 = 80. Two of the 8 frames of the
    # two music-alone clips are marked.
    out = M.summarise(scores, labels, speech_threshold=0.7, sung_by_condition=nobody)
    assert out["speech_f1"] == pytest.approx(80.0) and out["music_as_speech_pct"] == 25.0
    # Without the notes about singing all of that stays hidden, as in the first version.
    assert M.summarise(scores, labels, speech_threshold=0.7)["speech_f1"] == 100.0

    # A sung song: its frames are left out of both numbers.
    sung = {**nobody, "music_normal_alone": np.array([True])}
    out = M.summarise(scores, labels, speech_threshold=0.55, sung_by_condition=sung)
    # tp 8, fp 2 in each of three clips = 6 -> 16 / 22; the quiet clip alone: 2 of 4 frames.
    assert out["speech_f1"] == pytest.approx(1600 / 22) and out["music_as_speech_pct"] == 50.0
    # Only sung songs play alone: there is nothing to measure.
    both = {**sung, "music_quiet_alone": np.array([True])}
    assert M.summarise(scores, labels, speech_threshold=0.55, sung_by_condition=both)["music_as_speech_pct"] is None

    # The threshold search sees the wrong frames too: .7 or less would mark them, so it goes up to .8,
    # where frame 0 still is wrong but no speech is lost. With all songs sung it has no reason to.
    assert M.choose_speech_threshold(scores, labels, nobody) == 0.8
    # The sung clips are chosen one by one, not per condition.
    two = np.concatenate([labels["music_quiet_alone"]] * 2)
    assert M.speech_keep(two, np.array([True, False])).tolist() == [[False] * 4, [True] * 4]
    assert not M.speech_keep(two).any()


def test_summarise_needs_all_conditions():
    scores, labels = _random_conditions(np.random.default_rng(0))
    del scores["noise_only"]
    with pytest.raises(ValueError, match="noise_only"):
        M.summarise(scores, labels)


def test_full_size_validation_is_fast():
    rng = np.random.default_rng(0)
    scores, labels = {}, {}
    idx = np.minimum(np.arange(1001) // 32, 30)
    for c in M.ALL_CONDITIONS:  # 100 clips each, as in the frozen validation set
        scores[c] = rng.random((100, 31, 2)).astype(np.float32)[:, idx]
        labels[c] = rng.random((100, 1001, 2)) < 0.5
    start = time.perf_counter()
    M.summarise(scores, labels)
    seconds = time.perf_counter() - start
    print(f"summarise on 700 clips: {seconds:.2f} s")
    assert seconds < 5
