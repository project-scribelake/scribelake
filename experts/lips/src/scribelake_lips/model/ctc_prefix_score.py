"""CTC prefix scoring: how well does a PARTIAL sentence fit the CTC frame scores?

During beam search the decoder proposes next tokens. For each candidate prefix
"h + c" (the text so far plus one new token c) we ask CTC: what is the total
probability, summed over every way of placing h + c on the T video frames, that the
spoken text STARTS with h + c? That log-probability is psi(h + c). The beam search
adds   psi(h + c) - psi(h)   (the gain from adding c) to the score, weight 0.1.

To compute it we carry, for every hypothesis h and every frame t, two numbers:
    r_t^n(h)  log-prob that frames 1..t spell h and frame t is h's LAST token
    r_t^b(h)  log-prob that frames 1..t spell h and frame t is a blank
and update them frame by frame (a small dynamic program). This is Algorithm 2 of
Watanabe et al., "Hybrid CTC/Attention Architecture for End-to-End Speech
Recognition" (2017), batched over hypotheses as in Seki et al. (2019).

Written from scratch to give the same numbers as ESPnet's CTCPrefixScoreTH
for one clip (batch 1), which is how Auto-AVSR decodes.

Shapes: T = frames, V = vocab (5049), N = hypotheses on the beam,
S = how many candidate tokens are scored per hypothesis (the "pre-beam", 60).
"""

from typing import Optional, Tuple

import torch
from torch import Tensor

LOG_ZERO = -10000000000.0  # stands in for log(0)


class CTCPrefixScorer:
    """Scores candidate next tokens of all hypotheses with CTC.

    log_probs  [T, V] CTC log-probabilities of ONE clip.
    State of the running hypotheses (see init_state / select):
        r  [T, 2, N]   the r^n and r^b tables above
        s  [N, 1]      psi of each hypothesis itself
    """

    def __init__(self, log_probs: Tensor, blank: int, eos: int):
        self.blank = blank
        self.eos = eos
        self.T, self.V = log_probs.shape
        # x[0] = log-prob of each token per frame, x[1] = log-prob of blank (repeated
        # across V, so both tables index the same way). [2, T, V]
        self.x = torch.stack([log_probs, log_probs[:, blank:blank + 1].expand(-1, self.V)])

    def init_state(self) -> Tuple[Tensor, Tensor]:
        """State of the empty hypothesis (just <sos>): only blanks so far."""
        r = torch.full((self.T, 2, 1), LOG_ZERO, dtype=self.x.dtype, device=self.x.device)
        r[:, 1, 0] = torch.cumsum(self.x[0, :, self.blank], 0)
        s = torch.zeros(1, 1, dtype=self.x.dtype, device=self.x.device)
        return r, s

    def score(self, yseq: Tensor, state: Tuple[Tensor, Tensor],
              scoring_ids: Optional[Tensor] = None):
        """Score every candidate next token.

        yseq         [N, L] the hypotheses (first token is <sos>)
        state        (r_prev [T, 2, N], s_prev [N, 1])
        scoring_ids  [N, S] candidate tokens per hypothesis, or None for all V
        Returns (scores [N, V], full) where scores = psi(h + c) - psi(h) (LOG_ZERO-ish
        for tokens that were not candidates and for blank) and full = (r [T, 2, N, S],
        log_psi [N, V], scoring_ids) is what select() needs.
        """
        r_prev, s_prev = state
        n, output_length = yseq.shape[0], yseq.shape[1] - 1   # don't count <sos>
        last = yseq[:, -1]
        if scoring_ids is None:
            scoring_ids = torch.arange(self.V, device=yseq.device).expand(n, -1)
        snum = scoring_ids.shape[1]
        x_ = self.x[:, :, scoring_ids]                         # [2, T, N, S]

        r = torch.full((self.T, 2, n, snum), LOG_ZERO, dtype=self.x.dtype, device=self.x.device)
        if output_length == 0:
            r[0, 0] = x_[0, 0]
        r_sum = torch.logsumexp(r_prev, 1)                     # [T, N] = log(r^n + r^b)
        # phi = probability mass from which the new token c may start. If c equals
        # h's last token, CTC needs a blank in between, so only r^b counts.
        same_as_last = (scoring_ids == last.unsqueeze(1)).unsqueeze(0)     # [1, N, S]
        log_phi = torch.where(same_as_last, r_prev[:, 1].unsqueeze(2),
                              r_sum.unsqueeze(2).expand(-1, -1, snum)).contiguous()

        start, end = max(output_length, 1), self.T
        for t in range(start, end):
            prev = r[t - 1]
            # r^n_t = logadd(r^n_{t-1}, phi_{t-1}) + x_t(c);  r^b_t = logadd(r^n, r^b) + x_t(blank)
            pairs = torch.stack([prev[0], log_phi[t - 1], prev[0], prev[1]]).view(2, 2, n, snum)
            r[t] = torch.logsumexp(pairs, 1) + x_[:, t]

        # psi = sum over the frame where c first appears.
        log_phi_x = torch.cat((log_phi[0].unsqueeze(0), log_phi[:-1]), dim=0) + x_[0]
        psi_candidates = torch.logsumexp(
            torch.cat((log_phi_x[start:end], r[start - 1, 0].unsqueeze(0)), dim=0), dim=0)
        log_psi = torch.full((n, self.V), LOG_ZERO, dtype=self.x.dtype, device=self.x.device)
        log_psi.scatter_(1, scoring_ids, psi_candidates)
        # Ending the sentence: all of h must be spelled by the last frame.
        log_psi[:, self.eos] = r_sum[self.T - 1]
        log_psi[:, self.blank] = LOG_ZERO                     # blank is never "written"
        return log_psi - s_prev, (r, log_psi, scoring_ids)

    @staticmethod
    def select(full, hyp_ids: Tensor, tokens: Tensor) -> Tuple[Tensor, Tensor]:
        """State of the new hypotheses h + c chosen by the beam.

        hyp_ids [K] which old hypothesis, tokens [K] which new token c.
        Returns (r [T, 2, K], s [K, 1]).
        """
        r, log_psi, scoring_ids = full
        match = scoring_ids[hyp_ids] == tokens.unsqueeze(1)              # [K, S]
        # Position of c among the candidates. If c was not a candidate (can only be
        # <eos>, whose hypothesis then stops) the original falls back to the last
        # column; we do the same so the numbers stay identical.
        pos = torch.where(match.any(1), match.int().argmax(1),
                          torch.full_like(tokens, scoring_ids.shape[1] - 1))
        r_new = r[:, :, hyp_ids, pos]                                  # [T, 2, K]
        s_new = log_psi[hyp_ids, tokens].unsqueeze(1)                  # [K, 1]
        return r_new, s_new
