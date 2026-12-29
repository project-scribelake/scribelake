"""Transformer decoder: writes the text one token at a time while looking at the video.

Shapes:
    tokens  [batch, L]          token ids written so far (starts with <sos>)
    memory  [batch, T, 768]     encoder output (the video)
    logits  [batch, L, 5049]    a score for every possible next token, per position

Each of the 6 blocks (pre-layer-norm, shortcut around every part):
    x = x + SelfAttention(LN1(x), causal)   look at the tokens already written
                                            (never at future ones)
    x = x + CrossAttention(LN2(x), memory)  look at the video frames
    x = x + FeedForward(LN3(x))

Weight names match the checkpoint (prefix "decoder."), e.g. "embed.0.weight",
"decoders.5.src_attn.linear_v.bias", "after_norm.weight", "output_layer.weight".
"""

from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn

from .blocks import FeedForward, LayerNorm, MultiHeadedAttention, PositionalEncoding


def causal_mask(length: int, device=None) -> Tensor:
    """[length, length] bool, True below and on the diagonal: token i sees tokens 0..i."""
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))


class DecoderBlock(nn.Module):
    """One decoder block (see the file docstring).

    With `cache` (the block's output for the earlier tokens, [batch, L-1, 768]) only
    the newest token is computed and appended: the same result, much less work
    during step-by-step decoding.
    """

    def __init__(self, channels: int, n_head: int, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadedAttention(n_head, channels, dropout)
        self.src_attn = MultiHeadedAttention(n_head, channels, dropout)
        self.feed_forward = FeedForward(channels, hidden, dropout)
        self.norm1 = LayerNorm(channels)
        self.norm2 = LayerNorm(channels)
        self.norm3 = LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Optional[Tensor], memory: Tensor,
                memory_mask: Optional[Tensor] = None, cache: Optional[Tensor] = None) -> Tensor:
        h = self.norm1(x)
        if cache is None:
            query, residual, query_mask = h, x, mask
        else:
            query, residual = h[:, -1:], x[:, -1:]
            query_mask = None if mask is None else mask[:, -1:]
        x = residual + self.dropout(self.self_attn(query, h, h, query_mask))
        x = x + self.dropout(self.src_attn(self.norm2(x), memory, memory, memory_mask))
        x = x + self.dropout(self.feed_forward(self.norm3(x)))
        if cache is not None:
            x = torch.cat([cache, x], dim=1)
        return x


class TransformerDecoder(nn.Module):
    """Token embedding + position codes -> 6 decoder blocks -> layer norm -> scores.

    vocab = 5049 (0 = CTC blank, 1..5047 = SentencePiece pieces, 5048 = <sos>/<eos>).
    """

    def __init__(self, vocab: int, channels: int = 768, n_head: int = 12,
                 hidden: int = 3072, num_blocks: int = 6, dropout: float = 0.1):
        super().__init__()
        # embed.0 = token table (names match the checkpoint), embed.1 = position codes.
        self.embed = nn.Sequential(nn.Embedding(vocab, channels),
                                   PositionalEncoding(channels, dropout))
        self.decoders = nn.ModuleList(
            DecoderBlock(channels, n_head, hidden, dropout) for _ in range(num_blocks)
        )
        self.after_norm = LayerNorm(channels)
        self.output_layer = nn.Linear(channels, vocab)

    def forward(self, tokens: Tensor, memory: Tensor,
                memory_mask: Optional[Tensor] = None) -> Tensor:
        """Teacher-forced pass over all positions at once: logits [batch, L, vocab]."""
        mask = causal_mask(tokens.shape[1], tokens.device).unsqueeze(0)  # [1, L, L]
        x = self.embed(tokens)
        for block in self.decoders:
            x = block(x, mask, memory, memory_mask)
        return self.output_layer(self.after_norm(x))

    def forward_one_step(self, tokens: Tensor, memory: Tensor,
                         cache: Optional[List[Tensor]] = None,
                         memory_mask: Optional[Tensor] = None) -> Tuple[Tensor, List[Tensor]]:
        """Scores for the NEXT token only, reusing earlier work.

        tokens [batch, L], memory [batch, T, 768], cache None or a list (one per
        block) of [batch, L-1, 768]. Returns (log-probabilities [batch, vocab],
        new cache: a list of [batch, L, 768]).
        """
        mask = causal_mask(tokens.shape[1], tokens.device).unsqueeze(0)
        x = self.embed(tokens)
        if cache is None:
            cache = [None] * len(self.decoders)
        new_cache = []
        for block, c in zip(self.decoders, cache):
            x = block(x, mask, memory, memory_mask, cache=c)
            new_cache.append(x)
        y = self.output_layer(self.after_norm(x[:, -1]))
        return torch.log_softmax(y, dim=-1), new_cache
