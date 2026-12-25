"""Building blocks of the Whisper transformer: position table, attention, residual block."""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from scribelake_voice.model.rotary import rotate


def sinusoids(length: int, channels: int, max_timescale: float = 10000) -> Tensor:
    """Build a fixed table of sine/cosine position codes, shape [length, channels].

    Attention itself has no sense of order, so we add a unique "address" to each
    time step. Each channel pair is a sine/cosine wave of a different frequency
    (from fast to slow), so every position gets a distinct pattern and nearby
    positions get similar ones. The table is fixed, not learned.
    """
    assert channels % 2 == 0
    # Geometric ladder of frequencies from 1 down to 1/max_timescale.
    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
    scaled_time = torch.arange(length)[:, None] * inv_timescales[None, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


class MultiHeadAttention(nn.Module):
    """Let every position look at other positions and mix in what is relevant.

    Queries ask "what am I looking for?", keys say "what do I contain?", and
    values carry the content. Query-key similarity becomes softmax weights that
    average the values. Several heads run in parallel on slices of the vector so
    each can learn a different kind of relationship. If `xa` is given, keys and
    values come from it (cross-attention, e.g. decoder looking at audio).
    """

    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.query = nn.Linear(n_state, n_state)
        self.key = nn.Linear(n_state, n_state, bias=False)  # bias on keys is redundant under softmax
        self.value = nn.Linear(n_state, n_state)
        self.out = nn.Linear(n_state, n_state)
        # Off by default. On: use PyTorch's built-in attention, which gives the same
        # output but never stores the [n_q x n_kv] score table, so training needs far
        # less memory on long audio. The scores are then not available (qk is None).
        self.use_sdpa = False

    def forward(
        self,
        x: Tensor,
        xa: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        kv_cache: Optional[dict] = None,
        rotary: Optional[Tuple[Tensor, Tensor]] = None,
    ):
        """Return (output, qk); qk is the pre-softmax score [batch, heads, n_q, n_kv].

        With use_sdpa on, qk is None.

        kv_cache (optional) maps this module's key/value Linear layers to saved
        tensors (filled by hooks elsewhere) so past work is not recomputed.

        rotary (optional) is (cos, sin) from rotary_angles: queries and keys are
        turned by them, which tells attention the time of each frame.
        """
        q = self.query(x)

        if kv_cache is None or xa is None or self.key not in kv_cache:
            source = x if xa is None else xa
            k = self.key(source)
            v = self.value(source)
        else:
            # Cross-attention over the audio never changes, so reuse it.
            k = kv_cache[self.key]
            v = kv_cache[self.value]

        wv, qk = self._attend(q, k, v, mask, rotary)
        return self.out(wv), qk

    def _attend(self, q: Tensor, k: Tensor, v: Tensor, mask: Optional[Tensor],
                rotary: Optional[Tuple[Tensor, Tensor]] = None):
        """Scaled dot-product attention, written out explicitly so qk is available.

        With use_sdpa on, PyTorch's fused version of the same formula runs instead.
        """
        n_ctx = q.shape[1]
        # Split the vector into heads: [batch, heads, time, head_dim].
        q = q.view(*q.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)
        k = k.view(*k.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)
        v = v.view(*v.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)
        if rotary is not None:
            q, k = rotate(q, *rotary), rotate(k, *rotary)

        if self.use_sdpa:
            attn_mask = None if mask is None else mask[:n_ctx, :n_ctx]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            return out.permute(0, 2, 1, 3).flatten(start_dim=2), None

        # Dividing the dot product by sqrt(head_dim) keeps scores from growing with
        # dimension, which would make softmax saturate and gradients vanish.
        # Splitting it as head_dim**-0.25 on each of q and k is numerically gentler.
        scale = q.shape[-1] ** -0.25
        qk = (q * scale) @ (k * scale).transpose(-1, -2)
        if mask is not None:
            # Causal mask: -inf on future positions -> softmax weight 0, so a
            # token cannot peek at the words it is supposed to predict.
            qk = qk + mask[:n_ctx, :n_ctx]
        w = F.softmax(qk, dim=-1)
        out = (w @ v).permute(0, 2, 1, 3).flatten(start_dim=2)
        return out, qk.detach()


class ResidualAttentionBlock(nn.Module):
    """One transformer layer: attention, optional cross-attention, then an MLP.

    Each sub-layer is "pre-norm" (LayerNorm first, for stable training) and its
    result is ADDED to the input (a residual connection). The residual gives
    gradients a direct path through deep stacks and lets each layer learn only a
    small correction instead of a whole new representation.
    """

    def __init__(self, n_state: int, n_head: int, cross_attention: bool = False):
        super().__init__()
        self.attn = MultiHeadAttention(n_state, n_head)
        self.attn_ln = nn.LayerNorm(n_state)

        self.cross_attn = MultiHeadAttention(n_state, n_head) if cross_attention else None
        self.cross_attn_ln = nn.LayerNorm(n_state) if cross_attention else None

        # Per-position feed-forward network: expand 4x, nonlinearity, project back.
        self.mlp = nn.Sequential(
            nn.Linear(n_state, 4 * n_state), nn.GELU(), nn.Linear(4 * n_state, n_state)
        )
        self.mlp_ln = nn.LayerNorm(n_state)

    def forward(
        self,
        x: Tensor,
        xa: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        kv_cache: Optional[dict] = None,
        rotary: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tensor:
        """Apply self-attention, cross-attention (if present), then the MLP.

        rotary is for self-attention only.
        """
        x = x + self.attn(self.attn_ln(x), mask=mask, kv_cache=kv_cache, rotary=rotary)[0]
        if self.cross_attn is not None:
            x = x + self.cross_attn(self.cross_attn_ln(x), xa, kv_cache=kv_cache)[0]
        x = x + self.mlp(self.mlp_ln(x))
        return x
