"""Scoring the lip reader.

    wer.py     word error rate, text normaliser, 95% bootstrap range
    common.py  video -> text decoder with timings, provenance (commit, weights MD5, versions)
    grid.py    the 10 local GRID clips (sanity check + match with the original code)
    voxmm.py   LRS-VoxMM test set (real YouTube conversations) loader + evaluator
"""

from .wer import Normaliser, number_to_words, score_corpus, score_pair, summarise, word_errors

__all__ = ["Normaliser", "number_to_words", "score_corpus", "score_pair", "summarise", "word_errors"]
