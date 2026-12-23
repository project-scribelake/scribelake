"""The full Whisper model: encoder + decoder, and loading of OpenAI's weights."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import Tensor, nn

from .decoder import TextDecoder
from .encoder import AudioEncoder


@dataclass
class ModelDimensions:
    """The sizes that define one Whisper model (stored inside the checkpoint)."""

    n_mels: int
    n_audio_ctx: int
    n_audio_state: int
    n_audio_head: int
    n_audio_layer: int
    n_vocab: int
    n_text_ctx: int
    n_text_state: int
    n_text_head: int
    n_text_layer: int


class Whisper(nn.Module):
    """Encoder listens to the audio, decoder writes the text."""

    def __init__(self, dims: ModelDimensions):
        super().__init__()
        self.dims = dims
        self.encoder = AudioEncoder(
            dims.n_mels,
            dims.n_audio_ctx,
            dims.n_audio_state,
            dims.n_audio_head,
            dims.n_audio_layer,
        )
        self.decoder = TextDecoder(
            dims.n_vocab,
            dims.n_text_ctx,
            dims.n_text_state,
            dims.n_text_head,
            dims.n_text_layer,
        )

    def embed_audio(self, mel: Tensor) -> Tensor:
        """Log-mel [batch, n_mels, 3000] -> encoder features [batch, 1500, d]."""
        return self.encoder(mel)

    def logits(self, tokens: Tensor, audio_features: Tensor) -> Tensor:
        """Token ids + encoder features -> scores for the next token."""
        return self.decoder(tokens, audio_features)

    def forward(self, mel: Tensor, tokens: Tensor) -> Tensor:
        return self.decoder(tokens, self.encoder(mel))


def load_whisper(checkpoint_path: str | Path, device: str = "cpu") -> Whisper:
    """Build a Whisper and fill it with OpenAI's pretrained weights.

    `strict=True` makes loading fail on any missing, extra or wrongly shaped
    tensor, so a successful load proves our architecture matches OpenAI's.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    known = {f.name for f in fields(ModelDimensions)}
    dims = ModelDimensions(**{k: v for k, v in checkpoint["dims"].items() if k in known})
    model = Whisper(dims)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()
