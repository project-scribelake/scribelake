"""RobustVSRModel: the original lips model plus opt-in, switched-off new layers.

    mouth crops [B, T, 1, 88, 88]   (+ per-frame face_px, yaw, missing: optional)
      A1-A3  3D stem                          (original)
      A4-A7  ResNet layer1..4                 (original) + FiLM after each stage  [use_film]
      A8     pool                             average (original) or AttentionPool2d [use_attn_pool]
             -> front-end features [B, T, 512]
             -> VisibilityHead q [B, T]                                         [use_visibility]
      B      proj 512 -> 768                  (original)
      C      12 Conformer blocks              (original) + key bias gate_i*log(q) in C2;
                                              missing frames masked out of C2 keys (optional)
      D, E   CTC head, decoder                (original, untouched)
      F      beam search                      (original code)

All original weights keep their names, so the original checkpoint loads into the
"base" part strictly; the new weights live under "ext_*" names.
At init, with every module switched on, the outputs equal the original model's.
The forward code below repeats the original order of operations exactly (and the
tests compare against the original model), so scribelake_lips.model stays untouched.
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor, nn

from ..model.beam_search import beam_search, greedy_attention
from ..model.ctc import ctc_greedy
from ..model.model import VSRModel
from ..model.tokenizer import Tokenizer, default_tokenizer
from .attn_pool import AttentionPool2d
from .film import FiLMConditioner, size_condition
from .visibility import VisibilityHead

EXT_PREFIX = "ext_"


class RobustVSRModel(VSRModel):
    """VSRModel + optional FiLM (distance), attention pooling and visibility head."""

    def __init__(self, use_film: bool = False, use_attn_pool: bool = False,
                 use_visibility: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.use_film, self.use_attn_pool, self.use_visibility = use_film, use_attn_pool, use_visibility
        if use_film:
            self.ext_film = FiLMConditioner()
        if use_attn_pool:
            self.ext_pool = AttentionPool2d(512)
        if use_visibility:
            self.ext_vis = VisibilityHead(512, num_blocks=len(self.encoder.encoders))

    # ---- A: front end -------------------------------------------------------
    def _frontend(self, video: Tensor, cond: Optional[Tensor]) -> Tensor:
        fe = self.frontend
        batch = video.shape[0]
        x = fe.frontend3D(video.transpose(1, 2))           # [B, 64, T, 22, 22]
        time = x.shape[2]
        x = x.transpose(1, 2).reshape(batch * time, x.shape[1], x.shape[3], x.shape[4])
        cond_flat = None if cond is None else cond.reshape(batch * time, cond.shape[-1])
        trunk = fe.trunk
        for i, layer in enumerate((trunk.layer1, trunk.layer2, trunk.layer3, trunk.layer4)):
            x = layer(x)
            if self.use_film and cond_flat is not None:
                x = self.ext_film(i, x, cond_flat)
        x = self.ext_pool(x) if self.use_attn_pool else trunk.avgpool(x).flatten(1)
        return x.view(batch, time, x.shape[1])             # [B, T, 512]

    # ---- C: encoder with an optional key bias --------------------------------
    @staticmethod
    def _rel_attention(attn, h: Tensor, pos_emb: Tensor, mask: Optional[Tensor],
                       key_bias: Optional[Tensor]) -> Tensor:
        q, k, v = attn.split_heads(h, h, h)
        q = q.transpose(1, 2)
        p = attn.linear_pos(pos_emb).view(pos_emb.shape[0], -1, attn.h, attn.d_k).transpose(1, 2)
        q_u = (q + attn.pos_bias_u).transpose(1, 2)
        q_v = (q + attn.pos_bias_v).transpose(1, 2)
        content = torch.matmul(q_u, k.transpose(-2, -1))
        distance = attn.rel_shift(torch.matmul(q_v, p.transpose(-2, -1)))
        scores = (content + distance) / math.sqrt(attn.d_k)
        if key_bias is not None:
            scores = scores + key_bias                     # exactly +0 at init
        return attn.attend(v, scores, mask)

    def _block(self, blk, x: Tensor, pos_emb: Tensor, mask: Optional[Tensor],
               key_bias: Optional[Tensor]) -> Tensor:
        x = x + blk.ff_scale * blk.dropout(blk.feed_forward_macaron(blk.norm_ff_macaron(x)))
        h = blk.norm_mha(x)
        x = x + blk.dropout(self._rel_attention(blk.self_attn, h, pos_emb, mask, key_bias))
        x = x + blk.dropout(blk.conv_module(blk.norm_conv(x)))
        x = x + blk.ff_scale * blk.dropout(blk.feed_forward(blk.norm_ff(x)))
        return blk.norm_final(x)

    def encode_robust(self, video: Tensor, mask: Optional[Tensor] = None,
                      face_px: Optional[Tensor] = None, yaw: Optional[Tensor] = None,
                      missing: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
        """[B, T, 1, 88, 88] -> (encoder out [B, T, 768], q [B, T] or None).

        face_px  [B, T] face scale in raw pixels (FiLM input; None = no FiLM effect)
        yaw      [B, T] head yaw in degrees, optional
        missing  [B, T] bool, True = frame has no usable face: masked out of the
                 attention keys (None = original behaviour). Note the Conformer
                 convolution still mixes neighbouring frames, as in the original.
        mask     [B, 1, T] bool padding mask, True = real frame (as in VSRModel)
        """
        cond = None if face_px is None else size_condition(face_px, yaw)
        front = self._frontend(video, cond)
        q = self.ext_vis(front) if self.use_visibility else None
        x = self.proj_encoder(front)
        if missing is not None:
            keep = (~missing.bool()).unsqueeze(1)          # [B, 1, T]
            mask = keep if mask is None else (mask & keep)
        enc = self.encoder
        x, pos_emb = enc.pos_enc(x)
        for i, blk in enumerate(enc.encoders):
            bias = self.ext_vis.key_bias(q, i) if q is not None else None
            x = self._block(blk, x, pos_emb, mask, bias)
        return enc.after_norm(x), q

    def encode(self, video: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        return self.encode_robust(video, mask)[0]

    @torch.no_grad()
    def transcribe(self, video: Tensor, method: str = "beam", beam_size: int = 40,
                   ctc_weight: float = 0.1, penalty: float = 0.0,
                   tokenizer: Optional[Tokenizer] = None, face_px: Optional[Tensor] = None,
                   yaw: Optional[Tensor] = None, missing: Optional[Tensor] = None) -> str:
        """Same as VSRModel.transcribe, plus the optional per-frame inputs ([T] each)."""
        tokenizer = tokenizer or default_tokenizer()
        if video.dim() == 4:
            video = video.unsqueeze(0)
        add = lambda t: None if t is None else t.unsqueeze(0)  # noqa: E731
        enc = self.encode_robust(video, None, add(face_px), add(yaw), add(missing))[0][0]
        if method == "beam":
            hyps = beam_search(self, enc, beam_size=beam_size, ctc_weight=ctc_weight,
                               penalty=penalty)
            ids: List[int] = hyps[0].yseq[1:] if hyps else []
        elif method == "greedy":
            ids = greedy_attention(self, enc)
        elif method == "ctc":
            ids = ctc_greedy(self.ctc(enc.unsqueeze(0))[0], self.blank)
        else:
            raise ValueError(f"method must be 'beam', 'greedy' or 'ctc', got {method!r}")
        return tokenizer.decode(ids)


def _is_new(name: str) -> bool:
    return name.startswith(EXT_PREFIX)


def new_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for n, p in model.named_parameters() if _is_new(n))


def freeze_base(model: nn.Module) -> List[str]:
    """Freeze every original weight; leave only ext_* trainable. Returns trainable names.

    For fine-tuning also call model.train() then set_base_eval(model), so the
    frozen base keeps BatchNorm statistics and has no dropout.
    """
    for n, p in model.named_parameters():
        p.requires_grad_(_is_new(n))
    return [n for n, p in model.named_parameters() if p.requires_grad]


def set_base_eval(model: nn.Module) -> None:
    """Put the original parts in eval mode (BatchNorm frozen, no dropout); new parts keep their mode."""
    for name, child in model.named_children():
        if not _is_new(name):
            child.eval()


def load_robust(path: Union[str, Path], device: str = "cpu", **flags) -> Tuple[RobustVSRModel, Dict]:
    """Original checkpoint -> RobustVSRModel(**flags), eval mode.

    Strict for the original keys: every checkpoint key must be used and every
    non-ext model key must be filled; only ext_* keys may stay at their init.
    Returns (model, report) with report = {"loaded": n, "new_keys": [...]}.
    """
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    if all(k.startswith("model.") for k in state):
        state = {k[len("model."):]: v for k, v in state.items()}
    model = RobustVSRModel(**flags)
    result = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in result.missing_keys if not _is_new(k)]
    if bad_missing or result.unexpected_keys:
        raise RuntimeError(f"checkpoint mismatch: missing {bad_missing[:5]}, "
                           f"unexpected {list(result.unexpected_keys)[:5]}")
    report = {"loaded": len(state), "new_keys": list(result.missing_keys)}
    return model.to(device).eval(), report
