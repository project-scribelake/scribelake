"""The Whisper text decoder: predicts the next text token given previous tokens and audio."""

from typing import Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from scribelake_voice.model.blocks import ResidualAttentionBlock


class TextDecoder(nn.Module):
    """Turn (previous tokens + encoded audio) into scores for the next token.

    It is a stack of transformer blocks where each block lets the tokens look at
    earlier tokens (masked self-attention) and at the audio (cross-attention).
    """

    def __init__(self, n_vocab: int, n_ctx: int, n_state: int, n_head: int, n_layer: int):
        super().__init__()
        self.token_embedding = nn.Embedding(n_vocab, n_state)
        # Learned (not sinusoidal) position vectors, one per text position.
        self.positional_embedding = nn.Parameter(torch.empty(n_ctx, n_state))
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head, cross_attention=True) for _ in range(n_layer)]
        )
        self.ln = nn.LayerNorm(n_state)

        # Causal mask: -inf above the diagonal so token i cannot see tokens > i.
        # Training predicts every next token in parallel, so without this the model
        # would just copy the answer. Non-persistent: it is derived, not learned.
        mask = torch.empty(n_ctx, n_ctx).fill_(-np.inf).triu_(1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(
        self,
        x: Tensor,
        xa: Tensor,
        kv_cache: Optional[dict] = None,
        return_layers: Optional[Sequence[int]] = None,
    ):
        """Return logits [batch, n_tokens, n_vocab].

        x are token ids, xa the encoder output the blocks cross-attend to. With
        a kv_cache, x holds only new tokens and `offset` (the cached length)
        shifts which position vectors they get. If return_layers is given,
        also return {block_index: hidden state after that block}.
        """
        offset = next(iter(kv_cache.values())).shape[1] if kv_cache else 0
        x = self.token_embedding(x) + self.positional_embedding[offset : offset + x.shape[-1]]
        x = x.to(xa.dtype)

        wanted = set(return_layers) if return_layers is not None else set()
        hidden = {}
        for i, block in enumerate(self.blocks):
            x = block(x, xa, mask=self.mask, kv_cache=kv_cache)
            if i in wanted:
                hidden[i] = x

        x = self.ln(x)
        # Weight tying: reuse the embedding matrix as the output layer. A token's
        # score is its similarity to the final vector; this saves ~26M parameters
        # and keeps input and output meanings of a token consistent.
        logits = (x @ self.token_embedding.weight.to(x.dtype).T).float()

        if return_layers is None:
            return logits
        return logits, hidden
