"""Conformer encoder: 12 blocks that let the video frames "talk" to each other.

Shapes: [batch, time, 768] in and out (time = video frames, 25 per second).

Each block ("macaron" Conformer, https://arxiv.org/abs/2005.08100) does, with a
layer norm before every part and a shortcut around it:
    x = x + 0.5 * FeedForward_macaron(LN(x))    half a feed-forward
    x = x + RelPosSelfAttention(LN(x))          frames look at each other
    x = x + ConvModule(LN(x))                   frames look at close neighbours
    x = x + 0.5 * FeedForward(LN(x))            the other half feed-forward
    x = LN_final(x)
Attention is good at long-range links (a whole sentence), the convolution at
short local patterns (a lip closing over ~1 second); the Conformer uses both.

Weight names match the checkpoint (prefix "encoder."), e.g.
"encoders.3.self_attn.pos_bias_u", "encoders.3.conv_module.pointwise_cov1.weight"
(the original spells "cov", not "conv"), "after_norm.weight".
"""

from typing import Optional

import torch
from torch import Tensor, nn

from .blocks import FeedForward, LayerNorm, RelPositionalEncoding, RelPositionMultiHeadedAttention


class ConvolutionModule(nn.Module):
    """Conformer convolution module.

      pointwise_cov1  1x1 conv 768 -> 1536, then GLU (half the channels gate the
                      other half through a sigmoid) -> 768
      depthwise_conv  each channel slides its own 31-frame filter over time
                      (~1.2 s of video at 25 fps); padding 15 keeps the length
      norm            BatchNorm over channels, then Swish
      pointwise_cov2  1x1 conv 768 -> 768

    Input and output: [batch, time, 768].
    """

    def __init__(self, channels: int, kernel_size: int = 31):
        super().__init__()
        assert (kernel_size - 1) % 2 == 0
        self.pointwise_cov1 = nn.Conv1d(channels, 2 * channels, 1)
        self.depthwise_conv = nn.Conv1d(channels, channels, kernel_size,
                                        padding=(kernel_size - 1) // 2, groups=channels)
        self.norm = nn.BatchNorm1d(channels)
        self.pointwise_cov2 = nn.Conv1d(channels, channels, 1)
        self.activation = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        x = x.transpose(1, 2)                                   # Conv1d wants [batch, 768, time]
        x = nn.functional.glu(self.pointwise_cov1(x), dim=1)
        x = self.activation(self.norm(self.depthwise_conv(x)))
        x = self.pointwise_cov2(x)
        return x.transpose(1, 2)


class ConformerBlock(nn.Module):
    """One macaron Conformer block (see the file docstring for the 5 steps).

    x [batch, T, 768], pos_emb [1, 2T-1, 768], mask None or [batch, 1, T]
    -> [batch, T, 768]
    """

    def __init__(self, channels: int, n_head: int, hidden: int, kernel_size: int,
                 dropout: float = 0.1):
        super().__init__()
        self.self_attn = RelPositionMultiHeadedAttention(n_head, channels, 0.0)
        self.feed_forward = FeedForward(channels, hidden, dropout)
        self.feed_forward_macaron = FeedForward(channels, hidden, dropout)
        self.conv_module = ConvolutionModule(channels, kernel_size)
        self.norm_ff = LayerNorm(channels)
        self.norm_mha = LayerNorm(channels)
        self.norm_ff_macaron = LayerNorm(channels)
        self.norm_conv = LayerNorm(channels)
        self.norm_final = LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)
        self.ff_scale = 0.5

    def forward(self, x: Tensor, pos_emb: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        x = x + self.ff_scale * self.dropout(self.feed_forward_macaron(self.norm_ff_macaron(x)))
        h = self.norm_mha(x)
        x = x + self.dropout(self.self_attn(h, h, h, pos_emb, mask))
        x = x + self.dropout(self.conv_module(self.norm_conv(x)))
        x = x + self.ff_scale * self.dropout(self.feed_forward(self.norm_ff(x)))
        return self.norm_final(x)


class ConformerEncoder(nn.Module):
    """Relative position codes -> 12 Conformer blocks -> final layer norm.

    x    [batch, T, 768]   (the projected front-end features)
    mask None (one clip, nothing padded) or [batch, 1, T] bool, True = real frame
    out  [batch, T, 768]
    """

    def __init__(self, channels: int = 768, n_head: int = 12, hidden: int = 3072,
                 num_blocks: int = 12, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.pos_enc = RelPositionalEncoding(channels, dropout)
        self.encoders = nn.ModuleList(
            ConformerBlock(channels, n_head, hidden, kernel_size, dropout)
            for _ in range(num_blocks)
        )
        self.after_norm = LayerNorm(channels)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        x, pos_emb = self.pos_enc(x)
        for block in self.encoders:
            x = block(x, pos_emb, mask)
        return self.after_norm(x)
