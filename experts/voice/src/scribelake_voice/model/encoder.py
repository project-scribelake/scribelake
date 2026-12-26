"""Whisper audio encoder: log-mel spectrogram in, one vector per ~20 ms out."""

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from scribelake_voice.model.blocks import ResidualAttentionBlock, sinusoids
from scribelake_voice.model.rotary import rotary_angles


class AudioEncoder(nn.Module):
    """Turn a log-mel spectrogram into a sequence of audio features.

    Two convolutions first turn spectrogram frames into feature vectors (and
    shorten the sequence), then a stack of transformer blocks lets every time
    step look at all others, so each output vector knows its context.
    """

    def __init__(self, n_mels: int, n_ctx: int, n_state: int, n_head: int, n_layer: int):
        super().__init__()
        # Kernel 3 looks at a frame and its two neighbours: local acoustic patterns.
        self.conv1 = nn.Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        # Stride 2 skips every other position, halving the time axis (3000 -> 1500)
        # so attention (cost grows with length squared) is 4x cheaper.
        self.conv2 = nn.Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        # Fixed (not learned) position table. A buffer moves with .to(device) but is
        # not a parameter. Kept persistent (like OpenAI) so state_dict keys match.
        self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state))

        self.blocks = nn.ModuleList([ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)])
        # Final LayerNorm so outputs have a stable scale for whatever consumes them.
        self.ln_post = nn.LayerNorm(n_state)

        # ScribeLake change (off by default, so the baseline stays identical to
        # OpenAI's): accept any input length instead of exactly 30 s. A plain
        # attribute, not a parameter or buffer, so state_dict keys are unchanged.
        self.variable_length = False

        # ScribeLake change (off by default): "rope" replaces the added positions by
        # rotary ones (rotary.py). rope_mix is how far that switch has gone: 0 = still
        # OpenAI's model, 1 = rotary only. Set both with Whisper.set_positions.
        self.positions = "abs"
        self.rope_mix = 0.0
        self.head_dim = n_state // n_head

    def forward(
        self, x: Tensor, return_layers: Optional[Sequence[int]] = None
    ) -> Union[Tensor, Tuple[Tensor, Dict[int, Tensor]]]:
        """Encode x [batch, n_mels, 3000] into [batch, 1500, n_state].

        If return_layers lists block indices, also return a dict mapping each
        index to that block's raw output (before ln_post), for probing/caching.
        """
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)  # [batch, time, channels]: transformer layout

        if self.variable_length:
            # Positions are a fixed formula (sines and cosines of the frame index),
            # not learned numbers, so they exist for any length. Shorter input: use
            # the first n rows of the table. Longer input: compute more rows.
            n = x.shape[1]
            if n <= self.positional_embedding.shape[0]:
                positions = self.positional_embedding[:n]
            else:
                # Same number type as the table, not as x: in 16-bit training x is
                # bfloat16 here, which would round the addresses of long clips only.
                positions = sinusoids(n, x.shape[2]).to(self.positional_embedding)
        else:
            assert x.shape[1:] == self.positional_embedding.shape, "incorrect audio shape"
            positions = self.positional_embedding

        rotary = None
        if self.positions == "rope":
            positions = positions * (1 - self.rope_mix)
            rotary = rotary_angles(torch.arange(x.shape[1], device=x.device), self.head_dim, self.rope_mix)
        # Attention is order-blind, so add each time step's position "address".
        x = x + positions

        wanted = set(return_layers) if return_layers is not None else set()
        hidden: Dict[int, Tensor] = {}
        for i, block in enumerate(self.blocks):
            x = block(x, rotary=rotary)
            if i in wanted:
                hidden[i] = x

        x = self.ln_post(x)
        if return_layers is None:
            return x
        return x, hidden

    def use_fast_attention(self, on: bool = True) -> None:
        """Switch self-attention to PyTorch's built-in version (same output, less memory).

        Safe here because nothing reads the encoder's raw attention scores. The
        decoder has no such switch: word timing reads its cross-attention scores.
        """
        for block in self.blocks:
            block.attn.use_sdpa = on

    def freeze_layers(self, upto: int) -> None:
        """Stop gradients for conv1, conv2 and blocks[:upto]. 0 = freeze nothing.

        Early layers learn generic acoustic features that barely change when
        fine-tuning, so they need no gradient, and (with everything frozen
        below) their outputs can be computed once and cached.
        """
        if upto <= 0:
            return
        for module in (self.conv1, self.conv2, *self.blocks[:upto]):
            for p in module.parameters():
                p.requires_grad = False
