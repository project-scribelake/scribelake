"""Key/value cache: stop recomputing what can never change.

In every attention layer each token produces a key and a value vector. Because
of the causal mask, the key/value of a token that is already written does not
depend on later tokens, so it never changes. Recomputing them at every step is
wasted work: step N would redo N-1 tokens' worth of projections.

The cache keeps them. Each step we feed only the NEWEST token, compute its one
new key/value, and append it to what was stored.

Cross-attention (decoder looking at the audio) is even simpler: its keys and
values come from the encoder output, which is fixed for the whole transcript.
They are computed once (1500 audio frames) and never appended to.

We attach forward hooks to the `key` and `value` Linear layers; a hook sees the
layer's output and decides what to store, so the model code stays unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, List, Tuple

from torch import Tensor


def install_kv_cache_hooks(decoder) -> Tuple[Dict, List]:
    """Register hooks on every key/value Linear of the decoder.

    Returns (cache, hooks). The cache maps each Linear module to its stored
    tensor [batch, seq, n_state]. Remove the hooks with `h.remove()` when done.
    """
    cache: Dict = {}
    hooks: List = []
    n_text_ctx = decoder.positional_embedding.shape[0]

    def save_to_cache(module, _inputs, output: Tensor):
        if module not in cache or output.shape[1] > n_text_ctx:
            # First time, or cross-attention (audio is longer than any text
            # context): store once. Later cross-attention calls reuse it
            # (MultiHeadAttention skips the Linear), so this is not hit again.
            cache[module] = output.detach()
        else:
            # Self-attention: append the new token(s) after the stored ones.
            cache[module] = torch_cat(cache[module], output.detach())
        return cache[module]

    for block in decoder.blocks:
        attns = [block.attn] + ([block.cross_attn] if block.cross_attn is not None else [])
        for attn in attns:
            hooks.append(attn.key.register_forward_hook(save_to_cache))
            hooks.append(attn.value.register_forward_hook(save_to_cache))
    return cache, hooks


def torch_cat(old: Tensor, new: Tensor) -> Tensor:
    import torch

    return torch.cat([old, new], dim=1)


@contextmanager
def kv_cache_hooks(decoder):
    """Yield a fresh cache with hooks installed; ALWAYS remove the hooks after."""
    cache, hooks = install_kv_cache_hooks(decoder)
    try:
        yield cache
    finally:
        for h in hooks:
            h.remove()
