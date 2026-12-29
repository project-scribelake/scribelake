"""Shared building blocks: layer norm, feed-forward, position codes, attention.

Shapes in this file use the sequence layout:
    [batch, time, channels]     channels = 768 in this model ("attention_dim")
"time" is video frames in the encoder and text tokens in the decoder.
"""

import math
from typing import Optional

import torch
from torch import Tensor, nn


class LayerNorm(nn.LayerNorm):
    """Layer norm with eps=1e-12, as in the original (ESPnet) code.

    Rescales each position's 768 numbers to mean 0 and spread 1, then applies a
    learned scale ("weight") and shift ("bias"). Keeps values in a steady range.
    """

    def __init__(self, channels: int):
        super().__init__(channels, eps=1e-12)


class FeedForward(nn.Module):
    """Position-wise feed-forward: 768 -> 3072 -> ReLU -> 768, for every position alone.

    This is where the model does most of its "thinking" per position; attention
    only moves information between positions. Names w_1, w_2 match the checkpoint.
    Input and output: [batch, time, 768].
    """

    def __init__(self, channels: int, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(channels, hidden)
        self.w_2 = nn.Linear(hidden, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_2(self.dropout(torch.relu(self.w_1(x))))


def _frequencies(channels: int) -> Tensor:
    """The ladder of wave speeds used by the sine/cosine position codes, [channels/2]."""
    return torch.exp(torch.arange(0, channels, 2, dtype=torch.float32)
                     * -(math.log(10000.0) / channels))


class PositionalEncoding(nn.Module):
    """Absolute position codes (used by the decoder on text tokens).

    out = x * sqrt(768) + table[position]. The table holds sine/cosine waves of
    many speeds (sin in even channels, cos in odd ones), so each position gets a
    unique fixed pattern. Nothing is learned and nothing is stored in the checkpoint.
    Input and output: [batch, time, 768].
    """

    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        self.channels = channels
        self.xscale = math.sqrt(channels)
        self.dropout = nn.Dropout(dropout)

    def table(self, length: int, like: Tensor) -> Tensor:
        """Position codes for positions 0 .. length-1, shape [1, length, channels]."""
        position = torch.arange(0, length, dtype=torch.float32).unsqueeze(1)
        angle = position * _frequencies(self.channels)
        pe = torch.zeros(length, self.channels)
        pe[:, 0::2] = torch.sin(angle)
        pe[:, 1::2] = torch.cos(angle)
        return pe.unsqueeze(0).to(device=like.device, dtype=like.dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(x * self.xscale + self.table(x.shape[1], x))


class RelPositionalEncoding(nn.Module):
    """Relative position codes (used by the Conformer encoder).

    Instead of adding "I am frame 7" to each frame, the encoder's attention asks
    "how far is that frame from me?". So this module returns two things:
      x * sqrt(768)                      the frames, only scaled  [batch, T, 768]
      a table of codes for the distances  +(T-1), ..., +1, 0, -1, ..., -(T-1)
                                                                   [1, 2T-1, 768]
    The distance codes use the same sine/cosine waves as above. (Transformer-XL
    style, ESPnet's "new" RelPositionalEncoding.)
    """

    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        self.channels = channels
        self.xscale = math.sqrt(channels)
        self.dropout = nn.Dropout(dropout)

    def table(self, length: int, like: Tensor) -> Tensor:
        """Codes for distances +(length-1) down to -(length-1), [1, 2*length-1, channels]."""
        position = torch.arange(0, length, dtype=torch.float32).unsqueeze(1)
        freq = _frequencies(self.channels)
        positive = torch.zeros(length, self.channels)
        negative = torch.zeros(length, self.channels)
        positive[:, 0::2] = torch.sin(position * freq)
        positive[:, 1::2] = torch.cos(position * freq)
        negative[:, 0::2] = torch.sin(-1 * position * freq)
        negative[:, 1::2] = torch.cos(-1 * position * freq)
        # Largest positive distance first, then 0, then the negative ones (skip -0).
        pe = torch.cat([torch.flip(positive, [0]), negative[1:]], dim=0).unsqueeze(0)
        return pe.to(device=like.device, dtype=like.dtype)

    def forward(self, x: Tensor):
        pos_emb = self.table(x.shape[1], x)
        return self.dropout(x * self.xscale), self.dropout(pos_emb)


class MultiHeadedAttention(nn.Module):
    """Standard multi-head attention (decoder self-attention and cross-attention).

    Queries ask "what am I looking for?", keys say "what do I contain?", values
    carry the content. Softmax of query-key similarity gives weights that average
    the values. 12 heads of 64 channels each run side by side.

    query [batch, Tq, 768], key/value [batch, Tk, 768]
    mask  None, or [batch, 1, Tk] / [batch, Tq, Tk] with True = "may look here"
    out   [batch, Tq, 768]
    """

    def __init__(self, n_head: int, channels: int, dropout: float = 0.0):
        super().__init__()
        assert channels % n_head == 0
        self.d_k = channels // n_head
        self.h = n_head
        self.linear_q = nn.Linear(channels, channels)
        self.linear_k = nn.Linear(channels, channels)
        self.linear_v = nn.Linear(channels, channels)
        self.linear_out = nn.Linear(channels, channels)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, query: Tensor, key: Tensor, value: Tensor):
        """Project and cut into heads: each becomes [batch, heads, time, 64]."""
        b = query.shape[0]
        q = self.linear_q(query).view(b, -1, self.h, self.d_k).transpose(1, 2)
        k = self.linear_k(key).view(b, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(value).view(b, -1, self.h, self.d_k).transpose(1, 2)
        return q, k, v

    def attend(self, v: Tensor, scores: Tensor, mask: Optional[Tensor]) -> Tensor:
        """Softmax the scores [batch, heads, Tq, Tk], average v, merge heads, project."""
        if mask is not None:
            blocked = mask.unsqueeze(1).eq(0)  # [batch, 1, *, Tk], True = may NOT look
            scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=-1).masked_fill(blocked, 0.0)
        else:
            weights = torch.softmax(scores, dim=-1)
        x = torch.matmul(self.dropout(weights), v)  # [batch, heads, Tq, 64]
        x = x.transpose(1, 2).contiguous().view(v.shape[0], -1, self.h * self.d_k)
        return self.linear_out(x)

    def forward(self, query: Tensor, key: Tensor, value: Tensor,
                mask: Optional[Tensor] = None) -> Tensor:
        q, k, v = self.split_heads(query, key, value)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        return self.attend(v, scores, mask)


class RelPositionMultiHeadedAttention(MultiHeadedAttention):
    """Multi-head self-attention that also knows how FAR apart two frames are.

    score(i, j) = [ (q_i + u) . k_j            "content": does frame j fit what i wants?
                  + (q_i + v) . P(i - j) ]     "distance": is that distance useful?
                  / sqrt(64)
    P(d) is the distance code from RelPositionalEncoding passed through linear_pos.
    u and v (pos_bias_u, pos_bias_v) are learned per-head bias vectors.
    (Transformer-XL, https://arxiv.org/abs/1901.02860 section 3.3.)

    x [batch, T, 768], pos_emb [1, 2T-1, 768] -> out [batch, T, 768]
    """

    def __init__(self, n_head: int, channels: int, dropout: float = 0.0):
        super().__init__(n_head, channels, dropout)
        self.linear_pos = nn.Linear(channels, channels, bias=False)
        self.pos_bias_u = nn.Parameter(torch.empty(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.empty(self.h, self.d_k))
        nn.init.xavier_uniform_(self.pos_bias_u)
        nn.init.xavier_uniform_(self.pos_bias_v)

    @staticmethod
    def rel_shift(x: Tensor) -> Tensor:
        """Turn scores against "distance codes" into scores against "frame j".

        Input  [batch, heads, T, 2T-1]: row i has one score per distance
               (+(T-1) ... -(T-1)).
        Output [batch, heads, T, T]: entry (i, j) is the score for distance i - j.
        Trick: pad one zero column, reshape so each row slides one step left,
        drop the first row, reshape back and keep the first T columns. This is pure
        re-indexing (no arithmetic), identical to the original.
        """
        b, h, t, n = x.shape
        padded = torch.cat([x.new_zeros(b, h, t, 1), x], dim=-1)  # [b, h, T, 2T]
        padded = padded.view(b, h, n + 1, t)
        return padded[:, :, 1:].view_as(x)[:, :, :, : n // 2 + 1]

    def forward(self, query: Tensor, key: Tensor, value: Tensor, pos_emb: Tensor,
                mask: Optional[Tensor] = None) -> Tensor:
        q, k, v = self.split_heads(query, key, value)
        q = q.transpose(1, 2)                                    # [batch, T, heads, 64]
        p = self.linear_pos(pos_emb).view(pos_emb.shape[0], -1, self.h, self.d_k)
        p = p.transpose(1, 2)                                    # [1, heads, 2T-1, 64]
        q_u = (q + self.pos_bias_u).transpose(1, 2)              # [batch, heads, T, 64]
        q_v = (q + self.pos_bias_v).transpose(1, 2)
        content = torch.matmul(q_u, k.transpose(-2, -1))         # [batch, heads, T, T]
        distance = self.rel_shift(torch.matmul(q_v, p.transpose(-2, -1)))
        scores = (content + distance) / math.sqrt(self.d_k)
        return self.attend(v, scores, mask)
