"""The whole Auto-AVSR visual speech recognition (lip reading) model.

    mouth crops [B, T, 1, 88, 88]
      -> frontend      3D conv + ResNet-18        [B, T, 512]
      -> proj_encoder  linear 512 -> 768          [B, T, 768]
      -> encoder       12 Conformer blocks        [B, T, 768]
      -> ctc           per-frame token scores     [B, T, 5049]   (helps the search)
      -> decoder       6 Transformer blocks that write the text token by token
      -> beam search (CTC weight 0.1, beam 40) -> text

Matches the original E2E(odim=5049, modality="video") from
github.com/mpc001/auto_avsr, checkpoint vsr_trlrs2lrs3vox2avsp_base.pth.
The top-level weight names are the same: frontend., proj_encoder., encoder.,
decoder., ctc.

Input (prepared by scribelake_lips.preprocess): 25 fps grey mouth crops, 88x88
(centre crop), pixel/255, then normalised with mean 0.421 and std 0.165.
"""

from typing import List, Optional

import torch
from torch import Tensor, nn

from .beam_search import beam_search, greedy_attention
from .conformer import ConformerEncoder
from .ctc import CTCHead, ctc_greedy
from .decoder import TransformerDecoder
from .frontend import VisualFrontend
from .tokenizer import Tokenizer, default_tokenizer

VOCAB = 5049  # <blank> + 5047 SentencePiece pieces + <eos>


class VSRModel(nn.Module):
    """Auto-AVSR visual-only model (~250M parameters)."""

    def __init__(self, vocab: int = VOCAB, channels: int = 768, n_head: int = 12,
                 hidden: int = 3072, encoder_blocks: int = 12, decoder_blocks: int = 6,
                 kernel_size: int = 31):
        super().__init__()
        self.frontend = VisualFrontend()
        self.proj_encoder = nn.Linear(512, channels)
        self.encoder = ConformerEncoder(channels, n_head, hidden, encoder_blocks, kernel_size)
        self.decoder = TransformerDecoder(vocab, channels, n_head, hidden, decoder_blocks)
        self.ctc = CTCHead(vocab, channels)
        self.vocab = vocab
        self.blank = 0
        self.sos = self.eos = vocab - 1

    def encode(self, video: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """[B, T, 1, 88, 88] mouth crops -> [B, T, 768] encoder output.

        mask: None for single clips (what the reference uses at test time), or
        [B, 1, T] bool with True on real frames when clips of different lengths
        are padded into one batch.
        """
        x = self.proj_encoder(self.frontend(video))
        return self.encoder(x, mask)

    def forward(self, video: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Same as encode()."""
        return self.encode(video, mask)

    @torch.no_grad()
    def transcribe(self, video: Tensor, method: str = "beam", beam_size: int = 40,
                   ctc_weight: float = 0.1, penalty: float = 0.0,
                   tokenizer: Optional[Tokenizer] = None) -> str:
        """Read the lips of ONE clip and return the text (upper case, no punctuation).

        video  [T, 1, 88, 88] or [1, T, 1, 88, 88]
        method "beam" (the reference's search, default settings), "greedy" (decoder
               alone, best token each step) or "ctc" (CTC alone, best per frame).
        """
        tokenizer = tokenizer or default_tokenizer()
        if video.dim() == 4:
            video = video.unsqueeze(0)
        enc = self.encode(video)[0]                            # [T, 768]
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
