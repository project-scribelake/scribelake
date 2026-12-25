"""The full Whisper model: encoder + decoder, and loading of OpenAI's weights."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Optional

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


@dataclass
class ArchOptions:
    """ScribeLake's additions to the model. All off = exactly OpenAI's Whisper.

    Saved in our checkpoints under meta["arch"], so load_whisper can rebuild the
    same model. An option that adds a layer is named after that layer.
    """

    ctc_head: bool = False  # 29 character scores per 20 ms frame, for word times
    tag_head: bool = False  # speech / music / noise scores per 20 ms frame
    positions: str = "abs"  # how the encoder knows time: "abs" (added) or "rope" (rotary)
    rope_mix: float = 0.0  # with "rope": 0 = still the added positions, 1 = rotary only

    def __post_init__(self):
        if self.positions not in ("abs", "rope") or not 0 <= self.rope_mix <= 1:
            raise ValueError(f"unknown positions: {self.positions!r} with rope_mix {self.rope_mix}")

    @classmethod
    def from_dict(cls, saved: Optional[dict]) -> "ArchOptions":
        """Read meta["arch"]. An option this code does not know is an error."""
        saved = dict(saved or {})
        unknown = sorted(set(saved) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"checkpoint uses model options this code does not know: {unknown}")
        return cls(**saved)

    def added_layers(self) -> set:
        """Names of the extra layers that are switched on."""
        return {name for name in ADDED_LAYERS if getattr(self, name)}


# Extra layer -> number of outputs. Each is one linear layer on the encoder output.
ADDED_LAYERS = {"ctc_head": 29, "tag_head": 3}


class Whisper(nn.Module):
    """Encoder listens to the audio, decoder writes the text."""

    def __init__(self, dims: ModelDimensions, arch: Optional[ArchOptions] = None):
        super().__init__()
        self.dims = dims
        self.arch = arch or ArchOptions()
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
        # None when off, so the layer list stays identical to OpenAI's.
        for name, n_out in ADDED_LAYERS.items():
            on = getattr(self.arch, name)
            setattr(self, name, nn.Linear(dims.n_audio_state, n_out) if on else None)
        self.set_positions(self.arch.positions, self.arch.rope_mix)

    def set_positions(self, positions: str, rope_mix: float) -> None:
        """Switch the audio encoder's positions, and note it in the options that get saved."""
        self.arch = replace(self.arch, positions=positions, rope_mix=rope_mix)
        self.encoder.positions, self.encoder.rope_mix = positions, rope_mix

    def add_layer(self, name: str, seed: int) -> None:
        """Switch on one more of ADDED_LAYERS, to train it from scratch.

        Its random start depends only on `seed` and the layer itself, not on what else
        is switched on. So a run with several new layers starts from the same numbers as
        the runs that add them one at a time, and the runs can be compared.
        """
        if getattr(self, name) is not None:
            raise ValueError(f"the model already has a {name}")
        device = self.decoder.token_embedding.weight.device
        with torch.random.fork_rng(devices=[]):  # leaves the training's own random numbers alone
            torch.default_generator.manual_seed(1000 * (1 + list(ADDED_LAYERS).index(name)) + seed)
            layer = nn.Linear(self.dims.n_audio_state, ADDED_LAYERS[name])
        setattr(self, name, layer.to(device))
        self.arch = replace(self.arch, **{name: True})

    def embed_audio(self, mel: Tensor) -> Tensor:
        """Log-mel [batch, n_mels, 3000] -> encoder features [batch, 1500, d]."""
        return self.encoder(mel)

    def logits(self, tokens: Tensor, audio_features: Tensor) -> Tensor:
        """Token ids + encoder features -> scores for the next token."""
        return self.decoder(tokens, audio_features)

    def forward(self, mel: Tensor, tokens: Tensor) -> Tensor:
        return self.decoder(tokens, self.encoder(mel))


def load_whisper(
    checkpoint_path: str | Path, device: str = "cpu", arch: Optional[ArchOptions] = None
) -> Whisper:
    """Build a Whisper from a checkpoint: OpenAI's, or one of ours.

    The model is rebuilt from the options saved in meta["arch"] (none in OpenAI's
    file). Loading fails on any missing, extra or wrongly shaped tensor, so a
    successful load proves our architecture matches the file.

    Pass `arch` to start training with new layers. Only layers that `arch` adds
    and the file does not have may then be missing. They keep their random start.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    known = {f.name for f in fields(ModelDimensions)}
    dims = ModelDimensions(**{k: v for k, v in checkpoint["dims"].items() if k in known})
    saved = ArchOptions.from_dict((checkpoint.get("meta") or {}).get("arch"))
    arch = saved if arch is None else arch
    # No tensor shows which positions the weights were trained with, so check it here.
    if saved.positions == "rope" and (arch.positions, arch.rope_mix) != (saved.positions, saved.rope_mix):
        raise ValueError(f"checkpoint was trained with positions=rope, rope_mix={saved.rope_mix}: keep both in arch")
    model = Whisper(dims, arch)

    state = checkpoint["model_state_dict"]
    new_layers = tuple(f"{name}." for name in arch.added_layers() - saved.added_layers())
    if new_layers:
        # Fill in the new layers' own starting values, then load strictly as usual.
        fresh = {k: v for k, v in model.state_dict().items() if k.startswith(new_layers)}
        state = {**fresh, **state}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
