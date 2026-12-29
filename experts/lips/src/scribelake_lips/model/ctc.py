"""CTC head: a per-frame guess of which token is being spoken.

CTC ("connectionist temporal classification") gives every video frame a score for
each of the 5049 tokens, including a special "blank" (id 0) meaning "no new token
here". Reading the best token per frame, merging repeats and dropping blanks gives
text directly. In Auto-AVSR the CTC head mainly HELPS the decoder during beam
search (weight 0.1), because CTC is strict about the time order.

Weight names match the checkpoint: "ctc.ctc_lo.weight", "ctc.ctc_lo.bias".
"""

from typing import List

import torch
from torch import Tensor, nn


class CTCHead(nn.Module):
    """One linear layer 768 -> 5049, then log-softmax.

    Input:  [batch, T, 768] encoder output
    Output: [batch, T, 5049] log-probabilities per frame
    """

    def __init__(self, vocab: int, channels: int = 768):
        super().__init__()
        self.ctc_lo = nn.Linear(channels, vocab)

    def forward(self, x: Tensor) -> Tensor:
        return torch.log_softmax(self.ctc_lo(x), dim=-1)


def ctc_greedy(log_probs: Tensor, blank: int = 0) -> List[int]:
    """Quick decode of ONE clip: best token per frame, merge repeats, drop blanks.

    log_probs [T, vocab] -> list of token ids. (Not what Auto-AVSR uses for its
    results; that is beam_search.py. Handy for fast checks.)
    """
    best = log_probs.argmax(dim=-1).tolist()
    out, previous = [], None
    for token in best:
        if token != previous and token != blank:
            out.append(token)
        previous = token
    return out
