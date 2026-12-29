"""Turning encoder output into text: joint CTC/attention beam search, plus greedy.

Beam search keeps the `beam_size` best partial sentences ("hypotheses") and grows
them one token at a time. The score of a hypothesis is the sum over its tokens of
    (1 - ctc_weight) * decoder log-prob        what the decoder thinks comes next
  +      ctc_weight  * CTC prefix gain          does it fit the frame-by-frame CTC?
  +      penalty                                optional bonus per token (length)
A hypothesis that writes <eos> is finished. The search stops when finished
sentences clearly beat anything shorter ("end detection"), or after T steps.

Auto-AVSR's settings at test time (lightning.py, get_beam_search_decoder):
    beam_size=40, ctc_weight=0.1, penalty=0 (no length bonus), NO language model
    (rnnlm=None, lm_weight=0), maxlenratio=0 (max T tokens + end detection),
    pre-beam: CTC only scores the decoder's 60 (=1.5*40) best next tokens.
We copy that search step by step (ESPnet's BatchBeamSearch) so the text matches.
A language model is not supported (the reference does not use one by default).
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from torch import Tensor

from .ctc_prefix_score import CTCPrefixScorer


@dataclass
class Hypothesis:
    """A finished sentence: token ids (with <sos> first and <eos> last) and its score."""
    yseq: List[int]
    score: float


def end_detect(ended: List[Hypothesis], i: int, m: int = 3,
               d_end: float = float(np.log(1 * np.exp(-10)))) -> bool:
    """Stop when, for each of the last `m` lengths, the best finished sentence of
    that length is far worse (by more than e^-10 in probability) than the best
    finished sentence overall: longer sentences are then very unlikely to win.
    (Eq. 50 of Watanabe et al. 2017, same as ESPnet's end_detect.)"""
    if not ended:
        return False
    best = max(h.score for h in ended)
    count = 0
    for k in range(m):
        same = [h.score for h in ended if len(h.yseq) == i - k]
        if same and max(same) - best < d_end:
            count += 1
    return count == m


@torch.no_grad()
def beam_search(model, enc: Tensor, beam_size: int = 40, ctc_weight: float = 0.1,
                penalty: float = 0.0, maxlenratio: float = 0.0,
                pre_beam_ratio: float = 1.5) -> List[Hypothesis]:
    """Joint CTC/attention beam search for ONE clip.

    model  our VSRModel (uses model.decoder, model.ctc, model.sos/eos/blank/vocab)
    enc    [T, 768] encoder output of one clip
    Returns the finished hypotheses, best first (empty list if none finished).
    """
    T, vocab = enc.shape[0], model.vocab
    sos, eos = model.sos, model.eos
    use_dec, use_ctc = ctc_weight < 1.0, ctc_weight > 0.0
    w_dec, w_ctc = 1.0 - ctc_weight, ctc_weight
    pre_beam = int(pre_beam_ratio * beam_size)
    do_pre_beam = use_dec and use_ctc and pre_beam < vocab
    if maxlenratio == 0:
        maxlen = T
    elif maxlenratio < 0:
        maxlen = -1 * int(maxlenratio)
    else:
        maxlen = max(1, int(maxlenratio * T))

    # Running hypotheses, all of the same length (one new token per step).
    yseq = torch.tensor([[sos]], device=enc.device)           # [N, L]
    score = torch.zeros(1, dtype=enc.dtype, device=enc.device)  # [N]
    dec_cache: Optional[List[Tensor]] = None
    ctc = ctc_state = None
    if use_ctc:
        ctc = CTCPrefixScorer(model.ctc(enc.unsqueeze(0))[0], model.blank, eos)
        ctc_state = ctc.init_state()
    ended: List[Hypothesis] = []

    for i in range(maxlen):
        n = yseq.shape[0]
        weighted = torch.zeros(n, vocab, dtype=enc.dtype, device=enc.device)
        if use_dec:
            dec_logp, new_cache = model.decoder.forward_one_step(
                yseq, enc.expand(n, *enc.shape), cache=dec_cache)
            weighted += w_dec * dec_logp
        if penalty != 0:
            weighted += penalty * torch.ones(n, vocab, dtype=enc.dtype, device=enc.device)
        if use_ctc:
            ids = torch.topk(dec_logp, pre_beam, dim=-1)[1] if do_pre_beam else None
            ctc_scores, ctc_full = ctc.score(yseq, ctc_state, ids)
            weighted += w_ctc * ctc_scores
        weighted += score.unsqueeze(1)

        # Best `beam_size` (hypothesis, next token) pairs over all hypotheses.
        top = weighted.view(-1).topk(beam_size)[1]
        prev = torch.div(top, vocab, rounding_mode="trunc")
        token = top % vocab
        score = weighted[prev, token]
        yseq = torch.cat([yseq[prev], token.unsqueeze(1)], dim=1)
        if use_dec:
            dec_cache = [c[prev] for c in new_cache]
        if use_ctc:
            ctc_state = CTCPrefixScorer.select(ctc_full, prev, token)

        # At the last allowed step, force every hypothesis to end.
        if i == maxlen - 1:
            yseq = torch.cat([yseq, torch.full((yseq.shape[0], 1), eos,
                                               dtype=yseq.dtype, device=yseq.device)], 1)
        finished = yseq[:, -1] == eos
        for b in torch.nonzero(finished).view(-1).tolist():
            ended.append(Hypothesis(yseq[b].tolist(), float(score[b])))
        keep = torch.nonzero(~finished).view(-1)
        yseq, score = yseq[keep], score[keep]
        if use_dec:
            dec_cache = [c[keep] for c in dec_cache]
        if use_ctc:
            ctc_state = (ctc_state[0][:, :, keep], ctc_state[1][keep])

        if maxlenratio == 0.0 and end_detect(ended, i):
            break
        if yseq.shape[0] == 0:
            break
    return sorted(ended, key=lambda h: h.score, reverse=True)


@torch.no_grad()
def greedy_attention(model, enc: Tensor, maxlen: Optional[int] = None) -> List[int]:
    """Quick decode of ONE clip with the decoder alone: always take the best token.

    enc [T, 768] -> token ids (without <sos>/<eos>). Faster but less accurate than
    beam_search; for quick tests.
    """
    maxlen = enc.shape[0] if maxlen is None else maxlen
    yseq = torch.tensor([[model.sos]], device=enc.device)
    cache = None
    for _ in range(maxlen):
        logp, cache = model.decoder.forward_one_step(yseq, enc.unsqueeze(0), cache=cache)
        token = int(logp[0].argmax())
        if token == model.eos:
            break
        yseq = torch.cat([yseq, torch.tensor([[token]], device=enc.device)], dim=1)
    return yseq[0, 1:].tolist()
