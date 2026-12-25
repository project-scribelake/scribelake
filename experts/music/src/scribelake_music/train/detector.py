"""The detector we fine-tune: PANNs CNN14 with two outputs, music and speech.

Column order everywhere: 0 = music, 1 = speech.

The head starts as a copy of the PANNs rows for "Music" (137) and "Speech" (0),
so before any training it gives exactly the scores of the original model.

    model = MusicSpeechDetector.from_panns("data/weights/Cnn14_DecisionLevelMax_mAP=0.385.pth")
    logits = model.step_logits(audio)              # training:   [B, 31, 2]
    detector = load_detector(any_checkpoint, "cuda")
    scores = detector.scores(audio)                # evaluation: [B, 1001, 2], 0..1

Nothing in model/ changes: this file only overrides what training needs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn

from ..model.blocks import SpecAugmentation
from ..model.cnn14 import N_CLASSES, Cnn14DecisionLevelMax

PANNS_ROWS = [137, 0]  # AudioSet rows "Music" and "Speech", in our column order
# Marks a file as ours. Raise the number if the model or the layout changes.
FORMAT = "scribelake-music-detector-1"
# Training iteration stored in the original frame-level file. The clip-level PANNs
# file (iteration 660000) has the same weight names and shapes, so nothing else
# tells the two apart, and its scores per frame would be meaningless.
PANNS_ITERATION = 400000


class _Float32Frontend(Cnn14DecisionLevelMax):
    """CNN14 whose log-mel frontend ignores autocast.

    The frontend floor is 1e-10. In fp16 that is 0, and log10(0) = -inf, so very
    quiet audio, the case we want to improve, would break the model.
    """

    def log_mel(self, audio: Tensor) -> Tensor:
        with torch.autocast(audio.device.type, enabled=False):
            return super().log_mel(audio.float())

    def _framewise(self, audio: Tensor) -> Tensor:
        """Scores [B, frames, classes] in float32. Eval mode only."""
        if self.training:
            raise RuntimeError("scores() needs eval mode: dropout would make the scores random")
        with torch.autocast(audio.device.type, enabled=False):
            return self(audio.float())["framewise_output"]


class MusicSpeechDetector(_Float32Frontend):
    """CNN14 frame tagger with 2 outputs. Starts in training mode, like any module."""

    def __init__(self):
        super().__init__(n_classes=2)
        # PANNs cuts time stripes up to 64 frames wide. A label step is only 32
        # frames, so such a stripe could hide everything the label is about.
        self.spec_augmenter = SpecAugmentation(time_drop_width=16, time_stripes_num=2,
                                               freq_drop_width=8, freq_stripes_num=2)
        self.train()  # puts BatchNorm in eval mode, see below

    def train(self, mode: bool = True) -> "MusicSpeechDetector":
        """Like the normal train(), but BatchNorm always stays in eval mode.

        So it keeps using the statistics of PANNs' 2 million clips and never
        updates them. Its scale and shift are weights and still learn.
        """
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self

    @classmethod
    def from_panns(cls, path: Union[str, Path]) -> "MusicSpeechDetector":
        """Original PANNs weights, with only the music and speech rows of the head."""
        kind, state, _ = _read(path)
        if kind != "panns":
            raise ValueError(f"{path} is not the original PANNs file; training starts from the original")
        state = dict(state)
        for name in ("fc_audioset.weight", "fc_audioset.bias"):
            state[name] = state[name][PANNS_ROWS].clone()
        model = cls()
        model.load_state_dict(state, strict=True)
        return model

    def step_logits(self, audio: Tensor) -> Tensor:
        """[B, samples] -> [B, steps, 2] before the sigmoid (31 steps for 10 s).

        The parent's forward applies the sigmoid itself. Rather than copy its
        code, we let it run and pick up what its last layer puts out.
        """
        caught = []
        hook = self.fc_audioset.register_forward_hook(lambda module, args, output: caught.append(output))
        try:
            self(audio)
        finally:
            hook.remove()
        return caught[0]

    def scores(self, audio: Tensor) -> Tensor:
        """[B, 320000] -> probabilities [B, 1001, 2], float32."""
        return self._framewise(audio)


class PannsBaseline(_Float32Frontend):
    """The untouched original with all 527 outputs. scores() picks our two columns."""

    def scores(self, audio: Tensor) -> Tensor:
        """[B, 320000] -> probabilities [B, 1001, 2], float32."""
        return self._framewise(audio)[..., PANNS_ROWS]


def _read(path: Union[str, Path]) -> Tuple[str, dict, Optional[str]]:
    """("ours" or "panns", weights, hash of the splits file it was trained on). Decided by what is in the file, not its name."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        # weights_only=True reads tensors and plain values; it never runs code from the file.
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as e:
        raise ValueError(f"{path} cannot be read as a checkpoint: {e}") from e
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("model"), dict):
        state = checkpoint["model"]
        if checkpoint.get("format") == FORMAT:
            # best.pt keeps the run information under "meta", last.pt under "fixed".
            run = checkpoint.get("meta") or checkpoint.get("fixed") or {}
            return "ours", state, run.get("split_hash")
        head = state.get("fc_audioset.weight")
        if "format" not in checkpoint and head is not None and tuple(head.shape) == (N_CLASSES, 2048):
            if checkpoint.get("iteration") == PANNS_ITERATION:
                return "panns", state, None
            raise ValueError(f"{path} is a PANNs file, but not Cnn14_DecisionLevelMax_mAP=0.385.pth "
                             f"(iteration {checkpoint.get('iteration')}, expected {PANNS_ITERATION})")
    raise ValueError(f"{path} is neither the original PANNs Cnn14_DecisionLevelMax file nor one of ours ({FORMAT})")


def load_detector(path: Union[str, Path], device: str = "cpu") -> nn.Module:
    """Load the original PANNs file, or a best.pt / last.pt of ours, ready to score.

    The original keeps its full 527-output head, so the "before" numbers really
    come from the original model. Returned in eval mode, with .scores(audio),
    .kind ("panns" or "ours") and .split_hash (None for the original).
    """
    kind, state, split_hash = _read(path)
    model = PannsBaseline() if kind == "panns" else MusicSpeechDetector()
    model.load_state_dict(state, strict=True)
    model.kind, model.split_hash = kind, split_hash  # evaluate.py checks these
    return model.to(device).eval()
