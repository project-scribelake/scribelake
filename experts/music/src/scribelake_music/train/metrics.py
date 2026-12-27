"""The numbers we judge a detector by. Pure numpy: no model, no files.

Words used here:
  score      0..1 from the detector for one 10 ms frame.
  positive   a frame whose score is >= the threshold.
  counts     (tp, fp, fn, tn): correct positives, wrong positives, missed
             frames, and correct negatives.
  F1         100 * 2*tp / (2*tp + fp + fn). It is 100 only if every frame with
             music is found and nothing else is marked.

Shapes: one condition is [n_clips, 1001, 2], column 0 = music, 1 = speech.
Everything is compared in float64. numpy would otherwise round the threshold to
the type of the scores, and a frame exactly on the line could change sides.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

MUSIC, SPEECH = 0, 1  # column order everywhere
MUSIC_CONDITIONS = ("music_louder", "music_equal", "music_much_quieter", "music_quiet_alone")
MUSIC_ALONE = ("music_quiet_alone", "music_normal_alone")  # nobody talks in these clips
# Normal music alone is easy to hear, so it is not one of the four conditions the
# music threshold and the best checkpoint are chosen on. It shows false speech.
WITH_MUSIC = MUSIC_CONDITIONS + ("music_normal_alone",)
ALL_CONDITIONS = WITH_MUSIC + ("speech_only", "noise_only")
TIE = 1e-9  # F1 values (0-100) closer than this are equal; only rounding differs


# ---------------------------------------------------------------- basic numbers

def f1(tp, fp, fn) -> float:
    """F1 from 0 to 100. nan if there was nothing to find (tp + fn == 0)."""
    if tp + fn == 0:
        return float("nan")
    return float(100.0 * 2 * tp / (2 * tp + fp + fn))


def false_alarm_pct(fp, tn) -> float:
    """% of the frames without music that were marked as music. nan if none exist."""
    return float(100.0 * fp / (fp + tn)) if fp + tn else float("nan")


def _checked(scores, labels) -> Tuple[np.ndarray, np.ndarray]:
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels).astype(bool)
    if scores.shape != labels.shape:
        raise ValueError(f"scores {scores.shape} and labels {labels.shape} differ in shape")
    if not np.isfinite(scores).all():
        # nan >= threshold is False, so a broken model would look like "no music".
        raise ValueError("scores contain nan or inf")
    return scores, labels


def counts(scores, labels, threshold: float) -> Tuple[int, int, int, int]:
    """(tp, fp, fn, tn) over all frames. Any shape, but ONE output (one column)."""
    scores, labels = _checked(scores, labels)
    found = scores >= float(threshold)
    tp = int((found & labels).sum())
    fp = int((found & ~labels).sum())
    fn = int((~found & labels).sum())
    return tp, fp, fn, int(labels.size - tp - fp - fn)


def clip_counts(scores, labels, threshold: float, keep=None) -> np.ndarray:
    """Counts for each clip: [n_clips, frames] -> int array [n_clips, 4].

    keep (bool, same shape) leaves out the frames where it is False.
    Adding up the rows gives the same numbers as `counts`.
    """
    scores, labels = _checked(scores, labels)
    keep = np.ones(labels.shape, bool) if keep is None else np.asarray(keep, bool)
    found = scores >= float(threshold)
    return np.stack([(found & labels & keep).sum(1), (found & ~labels & keep).sum(1),
                     (~found & labels & keep).sum(1), (~found & ~labels & keep).sum(1)], axis=1)


def speech_keep(labels, sung=None) -> np.ndarray:
    """Frames that count for speech F1: all, except "a sung song plays, nobody talks".

    "Is singing speech?" has no clear answer (training masks it too). Music
    without singing is clearly not speech, so there every frame counts.

    labels [n_clips, frames, 2]. sung: one bool per clip, True if its song has
    singing. Without it, any song may be sung, and all such frames are left out.
    The price is then that a model that mistakes music for speech looks fine.
    """
    labels = np.asarray(labels).astype(bool)
    unclear = labels[..., MUSIC] & ~labels[..., SPEECH]
    if sung is not None:
        unclear &= np.asarray(sung, dtype=bool)[:, None]
    return ~unclear


def false_speech_counts(scores, labels, threshold: float) -> np.ndarray:
    """Per clip (0, fp, 0, tn): the time with music and nobody talking, and how much of it is marked as speech."""
    labels = np.asarray(labels).astype(bool)
    return clip_counts(np.asarray(scores)[..., SPEECH], labels[..., SPEECH], threshold,
                       labels[..., MUSIC] & ~labels[..., SPEECH])


# ------------------------------------------------------------------- thresholds

def _best_threshold(sets: Sequence[Tuple[np.ndarray, np.ndarray]]) -> float:
    """The threshold with the highest mean F1 over `sets` of (scores, labels).

    Exact, not a grid: the counts only change when the threshold passes a score
    that really occurs, so trying every distinct score tries everything. This
    works equally well for scores near 0.001 and scores packed against 1.
    Scores repeat (32 frames per step), so there are few distinct ones.
    Ties: the HIGHEST threshold wins, because it marks the fewest frames.
    """
    curves = []
    for scores, labels in sets:
        scores, labels = _checked(scores, labels)
        if not labels.any():
            raise ValueError("cannot choose a threshold: a condition has no positive labels")
        values, where = np.unique(scores.ravel(), return_inverse=True)
        n = np.bincount(where, minlength=len(values))
        pos = np.bincount(where, weights=labels.ravel(), minlength=len(values))
        # Sum from the top: how many frames have a score >= values[i]. The extra 0
        # is for a threshold above every score.
        marked = np.append(np.cumsum(n[::-1])[::-1], 0)
        tp = np.append(np.cumsum(pos[::-1])[::-1], 0)
        # 2*tp + fp + fn = (tp + fp) + (tp + fn) = marked frames + real frames
        curves.append((values, 200.0 * tp / (marked + labels.sum())))
    candidates = np.unique(np.concatenate([values for values, _ in curves]))
    mean = np.mean([f[np.searchsorted(values, candidates)] for values, f in curves], axis=0)
    return float(candidates[np.flatnonzero(mean >= mean.max() - TIE)[-1]])


def _need(by_condition: Dict[str, np.ndarray], names) -> None:
    missing = [c for c in names if c not in by_condition]
    if missing:
        raise ValueError(f"missing conditions: {missing}")


def choose_threshold(scores_by_condition: Dict[str, np.ndarray],
                     labels_by_condition: Dict[str, np.ndarray],
                     conditions: Sequence[str] = MUSIC_CONDITIONS) -> float:
    """Music threshold with the highest mean of the F1s of the music conditions.

    Give it VALIDATION data only. Other conditions in the dicts are ignored, and
    a missing music condition is an error. The search is exact; among equally
    good thresholds the highest one is returned (see _best_threshold).
    """
    _need(scores_by_condition, conditions)
    _need(labels_by_condition, conditions)
    return _best_threshold([(np.asarray(scores_by_condition[c])[..., MUSIC],
                             np.asarray(labels_by_condition[c])[..., MUSIC]) for c in conditions])


def choose_speech_threshold(scores_by_condition, labels_by_condition, sung_by_condition=None) -> float:
    """Speech threshold with the highest speech F1, all conditions pooled.

    Speech has its own output, so it needs its own threshold. Same exact search
    and tie rule as for music; the frames of `speech_keep` count.
    """
    s, y = [], []
    for c in scores_by_condition:
        keep = speech_keep(labels_by_condition[c], sung_by_condition and sung_by_condition[c])
        s.append(np.asarray(scores_by_condition[c])[..., SPEECH][keep])
        y.append(np.asarray(labels_by_condition[c])[..., SPEECH][keep])
    return _best_threshold([(np.concatenate(s), np.concatenate(y))])


def threshold_for_false_alarms(scores, labels, max_pct: float, start: float) -> float:
    """Raise `start` just enough that false alarms are <= max_pct.

    scores, labels: the music column of the validation speech-only clips.
    Never goes below `start`: if false alarms are already low enough, `start`
    is returned. Otherwise the result lies a hair above the highest score that
    must no longer count, so it is the lowest (kindest) threshold that qualifies.
    """
    scores, labels = _checked(scores, labels)
    quiet = np.sort(scores[~labels])[::-1]  # frames without music, highest score first
    if not len(quiet):
        raise ValueError("no music-free frames to measure false alarms on")
    # +1e-6 of a frame, so that rounding in max_pct cannot cost a whole frame
    allowed = int(np.floor(max_pct * len(quiet) / 100.0 + 1e-6))
    if (scores[~labels] >= start).sum() <= allowed:
        return float(start)
    return float(np.nextafter(quiet[allowed], np.inf))


# -------------------------------------------------------------------- intervals

def _f1_rows(c: np.ndarray) -> np.ndarray:
    found = c[..., 0] + c[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(found > 0, 200.0 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2]), np.nan)


def _false_alarm_rows(c: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100.0 * c[..., 1] / (c[..., 1] + c[..., 3])


STATISTICS = {"f1": _f1_rows, "false_alarm": _false_alarm_rows}


def _group_index(groups: Optional[Sequence], n_clips: int) -> np.ndarray:
    """Number the groups 0, 1, ... A clip whose group is None is its own group."""
    if groups is None:
        groups = [None] * n_clips
    if len(groups) != n_clips:
        raise ValueError(f"{len(groups)} groups for {n_clips} clips")
    seen: dict = {}
    return np.array([seen.setdefault(("clip", i) if g is None else ("group", g), len(seen))
                     for i, g in enumerate(groups)], dtype=int)


def _resampled(per_clip_counts, index: np.ndarray, seed: int, n_resamples: int) -> np.ndarray:
    """Pooled counts of each resample, [n_resamples, 4]."""
    n_groups = index.max() + 1
    per_group = np.zeros((n_groups, 4))
    np.add.at(per_group, index, per_clip_counts)
    # Drawing G groups with replacement = how often each group was drawn.
    drawn = np.random.default_rng(seed).multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), n_resamples)
    return drawn @ per_group


def _middle_95(values: np.ndarray) -> Tuple[float, float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _count_table(per_clip_counts) -> np.ndarray:
    c = np.asarray(per_clip_counts, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 4 or not len(c):
        raise ValueError(f"expected per-clip counts [n_clips, 4], got {c.shape}")
    return c


def bootstrap_ci(per_clip_counts, groups: Optional[Sequence], seed: int, statistic: str = "f1",
                 n_resamples: int = 5000) -> Tuple[float, float]:
    """95% interval (low, high) for the pooled "f1" or "false_alarm" (in %).

    per_clip_counts: [n_clips, 4] from clip_counts. groups: one name per clip.
    Clips made from the same music are alike, so 200 clips of 5 songs are not
    200 independent facts. We therefore draw whole music groups, not clips.

    Clips with group None (speech only, noise only) have no music to group by:
    each clip is its own group. Clips that share a speaker are then treated as
    independent, so those intervals can be a little too narrow.

    One group only gives an interval of zero width. That means "cannot be
    estimated", not "certain". The threshold is kept fixed, so its own
    uncertainty is not included.
    """
    c = _count_table(per_clip_counts)
    index = _group_index(groups, len(c))
    return _middle_95(STATISTICS[statistic](_resampled(c, index, seed, n_resamples)))


def paired_bootstrap_ci(before_counts, after_counts, groups: Optional[Sequence], seed: int,
                        statistic: str = "f1", n_resamples: int = 5000) -> Tuple[float, float]:
    """95% interval for (after - before) of two models on the SAME clips.

    Both models get the same drawn groups each time, so songs that are hard for
    both cancel out. If the interval does not contain 0, the change is larger
    than the luck of which songs we picked. Row i must be the same clip in both.
    """
    a, b = _count_table(before_counts), _count_table(after_counts)
    if a.shape != b.shape or not np.array_equal(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2]) \
            or not np.array_equal(a.sum(1), b.sum(1)):
        raise ValueError("the two models were not scored on the same clips")
    index = _group_index(groups, len(a))
    stat = STATISTICS[statistic]
    return _middle_95(stat(_resampled(b, index, seed, n_resamples)) - stat(_resampled(a, index, seed, n_resamples)))


# ---------------------------------------------------------------------- summary

def summarise(scores_by_condition: Dict[str, np.ndarray], labels_by_condition: Dict[str, np.ndarray],
              threshold: Optional[float] = None, speech_threshold: Optional[float] = None,
              sung_by_condition: Optional[Dict[str, np.ndarray]] = None) -> dict:
    """The few numbers training looks at after each validation.

    scores/labels: {condition: [n_clips, 1001, 2]} with all frozen conditions.
    sung: {condition: one bool per clip}, does its song have singing? See speech_keep.
    A threshold that is not given is chosen on this same data, which is right
    for validation. For test data ALWAYS pass both thresholds.

    Returns {"threshold", "speech_threshold", "mean_music_f1",
             "music_f1": {condition: F1}, "speech_only_false_alarm_pct",
             "noise_only_false_alarm_pct", "speech_f1", "music_as_speech_pct"}, all
    plain floats. The last one is the % of the time with music without singing,
    playing alone, that was marked as speech; None if `sung` is not given or
    there is no such song.
    """
    _need(scores_by_condition, ALL_CONDITIONS)
    _need(labels_by_condition, ALL_CONDITIONS)
    scores = {c: np.asarray(scores_by_condition[c]) for c in ALL_CONDITIONS}
    labels = {c: np.asarray(labels_by_condition[c]).astype(bool) for c in ALL_CONDITIONS}
    if threshold is None:
        threshold = choose_threshold(scores, labels)
    if speech_threshold is None:
        speech_threshold = choose_speech_threshold(scores, labels, sung_by_condition)

    music = {c: counts(scores[c][..., MUSIC], labels[c][..., MUSIC], threshold) for c in ALL_CONDITIONS}
    speech = np.sum([clip_counts(scores[c][..., SPEECH], labels[c][..., SPEECH], speech_threshold,
                                 speech_keep(labels[c], sung_by_condition and sung_by_condition[c])).sum(0)
                     for c in ALL_CONDITIONS], axis=0)
    false_speech = None
    if sung_by_condition is not None:
        plain = np.sum([false_speech_counts(scores[c], labels[c], speech_threshold)[
            ~np.asarray(sung_by_condition[c], dtype=bool)].sum(0) for c in MUSIC_ALONE], axis=0)
        false_speech = false_alarm_pct(plain[1], plain[3]) if plain.sum() else None
    music_f1 = {c: f1(*music[c][:3]) for c in MUSIC_CONDITIONS}
    return {
        "threshold": float(threshold),
        "speech_threshold": float(speech_threshold),
        "mean_music_f1": float(np.mean(list(music_f1.values()))),
        "music_f1": music_f1,
        "speech_only_false_alarm_pct": false_alarm_pct(music["speech_only"][1], music["speech_only"][3]),
        "noise_only_false_alarm_pct": false_alarm_pct(music["noise_only"][1], music["noise_only"][3]),
        "speech_f1": f1(*speech[:3]),
        "music_as_speech_pct": false_speech,
    }
