"""Losses for self-distillation (student on DAMAGED crops, teacher on CLEAN crops).

    enc_mse   mean squared error to the teacher's encoder output        (per real frame)
    enc_cos   1 - cosine similarity to the teacher's encoder output     (per real frame)
    ctc_kl    KL(teacher || student) over the CTC distribution, using the teacher's
              top-K tokens plus one "everything else" bucket (the teacher file stores
              only the top K, see precompute_teacher.py)
    vis_bce   binary cross-entropy of the visibility score q vs the true visible share
              (robust mode only; dropped frames count as visible 0)
    ctc_sup   optional ordinary CTC loss against the transcript (only when every chunk
              in the batch has one; weight 0 by default)

total = sum(weight[name] * part[name]).  All parts are averaged over real (unpadded) frames.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

DEFAULT_WEIGHTS = {"enc_mse": 1.0, "enc_cos": 1.0, "ctc_kl": 1.0, "vis_bce": 0.5, "ctc_sup": 0.0}


def _frames(mask: Tensor) -> Tensor:
    """[B, 1, T] -> [B, T] float."""
    return mask[:, 0].float()


def enc_mse(student: Tensor, teacher: Tensor, mask: Tensor) -> Tensor:
    m = _frames(mask)
    per = ((student.float() - teacher.float()) ** 2).mean(-1)
    return (per * m).sum() / m.sum().clamp_min(1.0)


def enc_cos(student: Tensor, teacher: Tensor, mask: Tensor) -> Tensor:
    m = _frames(mask)
    per = 1.0 - F.cosine_similarity(student.float(), teacher.float(), dim=-1, eps=1e-6)
    return (per * m).sum() / m.sum().clamp_min(1.0)


def topk_kl(student_logp: Tensor, t_idx: Tensor, t_logp: Tensor, mask: Tensor) -> Tensor:
    """student_logp [B, T, V] (log-softmax), t_idx/t_logp [B, T, K] teacher top-K."""
    m = _frames(mask)
    t_lp = t_logp.float()
    s_lp = student_logp.float().gather(-1, t_idx)                    # [B, T, K]
    t_rest = torch.log1p(-t_lp.exp().sum(-1).clamp(max=1 - 1e-6))   # [B, T]
    s_rest = torch.log1p(-s_lp.exp().sum(-1).clamp(max=1 - 1e-6))
    t_all = torch.cat([t_lp, t_rest.unsqueeze(-1)], -1)
    s_all = torch.cat([s_lp, s_rest.unsqueeze(-1)], -1)
    per = (t_all.exp() * (t_all - s_all)).sum(-1)
    return (per * m).sum() / m.sum().clamp_min(1.0)


def vis_bce(q: Tensor, visible: Tensor, mask: Tensor) -> Tensor:
    m = _frames(mask)
    per = F.binary_cross_entropy(q.float().clamp(1e-6, 1 - 1e-6), visible.float().clamp(0, 1), reduction="none")
    return (per * m).sum() / m.sum().clamp_min(1.0)


def ctc_sup(student_logp: Tensor, lengths: Tensor, tokens: Tensor, token_lengths: Tensor, blank: int = 0) -> Tensor:
    return F.ctc_loss(student_logp.float().transpose(0, 1), tokens, lengths, token_lengths, blank=blank,
                      reduction="mean", zero_infinity=True)


def total_loss(out: dict, batch: dict, weights: dict | None = None) -> tuple[Tensor, dict]:
    """out = {enc [B,T,768], logp [B,T,V], q [B,T] or None}; batch from data.collate (on device)."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    mask = batch["mask"]
    parts = {
        "enc_mse": enc_mse(out["enc"], batch["t_enc"], mask),
        "enc_cos": enc_cos(out["enc"], batch["t_enc"], mask),
        "ctc_kl": topk_kl(out["logp"], batch["t_idx"], batch["t_logp"], mask),
    }
    if out.get("q") is not None and w["vis_bce"] > 0:
        parts["vis_bce"] = vis_bce(out["q"], batch["visible"], mask)
    if w["ctc_sup"] > 0 and "tokens" in batch:
        parts["ctc_sup"] = ctc_sup(out["logp"], batch["lengths"], batch["tokens"], batch["token_lengths"])
    total = sum(w[k] * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}
