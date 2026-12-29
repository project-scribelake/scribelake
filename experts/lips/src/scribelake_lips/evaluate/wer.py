"""Word error rate (WER): how many words the lip reader got wrong.

    from scribelake_lips.evaluate.wer import Normaliser, score_corpus
    norm = Normaliser(digits_to_words=True)
    result = score_corpus([("bin blue at e two again", "BE BLUE 82 AGAIN")], norm)
    result["wer"], result["wer_95"]

How it works, simply:
  1. Both texts (the true one = "ref", the model's guess = "hyp") go through the
     SAME normaliser, so "Hello," and "HELLO" count as the same word.
  2. We find the fewest word edits that turn hyp into ref (Levenshtein distance):
       substitution = a wrong word, deletion = a ref word that is missing,
       insertion = an extra word the model added.
  3. Corpus WER = all edits / all ref words (NOT the mean of per-clip WERs:
     long clips count more, which is the standard way).
  4. 95% range (bootstrap): draw the clips again at random, with repeats,
     1000 times (fixed seed), compute the WER each time, and keep the middle
     95% of those numbers. It shows how much the WER could move with a
     different sample of clips of the same kind.

Rule for the paper: the normalisation choices are fixed BEFORE looking at test
results and are written into every results file (`Normaliser.describe()`).
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

# ---------------------------------------------------------------- numbers -> words

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_to_words(n: int) -> str:
    """Whole number 0..999,999,999 -> English words, no 'and', no hyphens.

    82 -> "eighty two", 105 -> "one hundred five", 2000 -> "two thousand".
    (Simple on purpose: years like 1999 become "one thousand nine hundred
    ninety nine", not "nineteen ninety nine". Documented limit.)
    """
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + ("" if ones == 0 else " " + _ONES[ones])
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return _ONES[hundreds] + " hundred" + ("" if rest == 0 else " " + number_to_words(rest))
    for size, name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")):
        if n >= size:
            big, rest = divmod(n, size)
            return number_to_words(big) + " " + name + ("" if rest == 0 else " " + number_to_words(rest))
    raise AssertionError("unreachable")


# ---------------------------------------------------------------- normaliser

@dataclass(frozen=True)
class Normaliser:
    """Turns a sentence into a clean list of words. Used for BOTH ref and hyp.

    Steps, in this order:
      1. lower case                                   "HELLO" -> "hello"
      2. digits -> words (only if digits_to_words)    "82" -> "eighty two"
         (only stand-alone whole numbers, commas inside allowed: "1,000";
         "3.5" becomes "three five", "1st" is left alone: documented limits)
      3. hyphens and underscores -> space             "well-known" -> "well known"
      4. remove all other punctuation; apostrophes inside a word are kept
         if keep_apostrophes ("i'm" stays "i'm"), else removed ("im")
      5. collapse runs of spaces, split on spaces
    """

    digits_to_words: bool = False
    keep_apostrophes: bool = True

    def words(self, text: str) -> list[str]:
        text = text.lower()
        if self.digits_to_words:
            text = re.sub(r"(?<!\w)\d{1,3}(?:,\d{3})+(?!\w)|(?<!\w)\d+(?!\w)",
                          lambda m: " " + number_to_words(int(m.group().replace(",", ""))) + " ", text)
        text = re.sub(r"[-_]", " ", text)
        if self.keep_apostrophes:
            text = re.sub(r"(?<=\w)['’](?=\w)", "\0", text)  # protect in-word apostrophes
        text = re.sub(r"[^\w\s\0]", " ", text)
        text = text.replace("\0", "'")
        return text.split()

    def __call__(self, text: str) -> str:
        return " ".join(self.words(text))

    def describe(self) -> dict:
        """What this normaliser does, for the results JSON."""
        return {
            **asdict(self),
            "steps": [
                "lower case",
                "digits -> English words" if self.digits_to_words else "digits kept as they are",
                "hyphens/underscores -> space",
                "other punctuation removed" + (" (in-word apostrophes kept)" if self.keep_apostrophes
                                               else " (apostrophes removed too)"),
                "collapse spaces",
            ],
            "applied_to": "reference and hypothesis alike",
        }


# ---------------------------------------------------------------- edit distance

def word_errors(ref: Sequence[str], hyp: Sequence[str]) -> dict:
    """Fewest word edits turning hyp into ref, split by kind.

    Returns {"sub", "del", "ins", "errors", "ref_words", "hits"}.
    When several edit paths have the same total, we prefer the one with the
    most substitutions (fewest del+ins) — the usual tie-break (as in sclite).
    """
    n, m = len(ref), len(hyp)
    # cost[i][j] = (total edits, -subs) to turn hyp[:j] into ref[:i]; backtrack via op table
    INF = (10**9, 0)
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    op = [[""] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = (0, 0)
    for i in range(1, n + 1):
        cost[i][0], op[i][0] = (i, 0), "D"
    for j in range(1, m + 1):
        cost[0][j], op[0][j] = (j, 0), "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = ref[i - 1] == hyp[j - 1]
            c, s = cost[i - 1][j - 1]
            choices = [((c, s), "H") if same else ((c + 1, s - 1), "S"),
                       ((cost[i - 1][j][0] + 1, cost[i - 1][j][1]), "D"),
                       ((cost[i][j - 1][0] + 1, cost[i][j - 1][1]), "I")]
            cost[i][j], op[i][j] = min(choices, key=lambda x: x[0])
    counts = {"H": 0, "S": 0, "D": 0, "I": 0}
    i, j = n, m
    while i > 0 or j > 0:
        o = op[i][j]
        counts[o] += 1
        if o in "HS":
            i, j = i - 1, j - 1
        elif o == "D":
            i -= 1
        else:
            j -= 1
    errors = counts["S"] + counts["D"] + counts["I"]
    return {"sub": counts["S"], "del": counts["D"], "ins": counts["I"], "errors": errors,
            "ref_words": n, "hits": counts["H"]}


def score_pair(ref: str, hyp: str, norm: Normaliser) -> dict:
    """Score one utterance. Keeps the normalised texts so a reader can check."""
    r, h = norm.words(ref), norm.words(hyp)
    e = word_errors(r, h)
    return {"ref_norm": " ".join(r), "hyp_norm": " ".join(h), **e,
            "wer": e["errors"] / e["ref_words"] if e["ref_words"] else None}


# ---------------------------------------------------------------- corpus + bootstrap

def corpus_wer(errors: Sequence[int], ref_words: Sequence[int]) -> float:
    total = sum(ref_words)
    return sum(errors) / total if total else float("nan")


def bootstrap_range(errors: Sequence[int], ref_words: Sequence[int], resamples: int = 1000,
                    seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap over utterances: (low, high) of the corpus WER.

    Each resample draws len(errors) utterances with replacement and computes
    the corpus WER. Fixed seed -> the same range every run.
    """
    k = len(errors)
    if k == 0:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    stats = []
    for _ in range(resamples):
        picks = [rng.randrange(k) for _ in range(k)]
        nref = sum(ref_words[p] for p in picks)
        stats.append(sum(errors[p] for p in picks) / nref if nref else 0.0)
    stats.sort()
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    # simple percentile: with 1000 resamples, the 26th smallest and the 975th smallest
    lo = stats[int(math.floor(lo_q * resamples))]
    hi = stats[max(0, int(math.ceil(hi_q * resamples)) - 1)]
    return (lo, hi)


def group_totals(utts: Sequence[dict], key: str) -> tuple[list[int], list[int]]:
    """Add up errors and ref words per group (e.g. per source video)."""
    errs: dict = {}
    nref: dict = {}
    for u in utts:
        g = u[key]
        errs[g] = errs.get(g, 0) + u["errors"]
        nref[g] = nref.get(g, 0) + u["ref_words"]
    return list(errs.values()), list(nref.values())


def summarise(utterances: Iterable[dict], resamples: int = 1000, seed: int = 0,
              group_key: str | None = None) -> dict:
    """Corpus numbers from already scored utterances (each has errors/sub/del/ins/ref_words).

    group_key: if given (e.g. "video"), ALSO give a 95% range that resamples whole
    groups instead of single utterances. Clips from the same video share a
    speaker and setting, so they are not independent; the group range is the
    more honest (usually wider) one.
    """
    utts = [u for u in utterances if u.get("ref_words")]
    errs = [u["errors"] for u in utts]
    nref = [u["ref_words"] for u in utts]
    lo, hi = bootstrap_range(errs, nref, resamples, seed)
    extra = {}
    if group_key is not None:
        g_errs, g_nref = group_totals(utts, group_key)
        g_lo, g_hi = bootstrap_range(g_errs, g_nref, resamples, seed)
        extra = {"groups": len(g_errs), "wer_95_by_group": [g_lo, g_hi], "group_key": group_key}
    return {
        "utterances": len(utts),
        "ref_words": sum(nref),
        "errors": sum(errs),
        "sub": sum(u["sub"] for u in utts),
        "del": sum(u["del"] for u in utts),
        "ins": sum(u["ins"] for u in utts),
        "wer": corpus_wer(errs, nref),
        "wer_95": [lo, hi],
        "bootstrap": {"resamples": resamples, "seed": seed, "unit": "utterance",
                      "method": "percentile"},
        **extra,
    }


def score_corpus(pairs: Iterable[tuple[str, str]], norm: Normaliser, resamples: int = 1000,
                 seed: int = 0) -> dict:
    """[(ref, hyp), ...] -> per-utterance scores + corpus WER + 95% range + normaliser used."""
    per = [score_pair(r, h, norm) for r, h in pairs]
    return {**summarise(per, resamples, seed), "normaliser": norm.describe(), "per_utterance": per}
