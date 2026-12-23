"""The tokenizer: text <-> token ids.

Whisper does not read letters or whole words. It reads BPE "word pieces":
common chunks like " the" or "ing" get one id each, rare words are split into
several pieces. The vocabulary (51,864 pieces for base.en) is fixed by OpenAI's
training, so we must use exactly their vocabulary, or the ids would mean
different pieces than the ones the weights learned.

We reuse OpenAI's tokenizer instead of rewriting it: it is a lookup table,
not part of the neural network, so there is nothing about the model to learn
by reimplementing it. It needs the `openai-whisper` package (the `reference`
extra in pyproject.toml).
"""

from __future__ import annotations


def get_tokenizer(multilingual: bool = False):
    """Return OpenAI's tokenizer. multilingual=False is the English-only (.en) one."""
    try:
        from whisper.tokenizer import get_tokenizer as _get
    except ImportError as e:
        raise ImportError(
            "The tokenizer comes from openai-whisper. "
            "Install it with: pip install -e 'experts/voice[reference]'"
        ) from e
    return _get(multilingual=multilingual)
