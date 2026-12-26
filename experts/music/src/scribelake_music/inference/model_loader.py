"""Load the fine-tuned music/speech detector for inference.

The checkpoint is best.pt, written by train/finetune.py. It holds everything
that is needed, so nothing about the model is repeated here:

    format   "scribelake-music-detector-1"
    model    84 tensors for our CNN14 with two outputs, log-mel filters included
    meta     how it was trained, and the thresholds chosen on validation

Only model/ (the network itself) is used from the rest of the package, nothing
from train/.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import torch
from torch import nn

from ..model.cnn14 import Cnn14DecisionLevelMax

# Written into the file by training (train/detector.py). It also fixes the order
# of the two outputs, which the file itself does not mention.
CHECKPOINT_FORMAT = "scribelake-music-detector-1"
OUTPUTS = ("music", "speech")
# Where to look when no checkpoint is given.
CHECKPOINT_VARIABLE = "SCRIBELAKE_MUSIC_CHECKPOINT"


class CheckpointError(ValueError):
    """The file is not a checkpoint this module can use. The message says why."""


@dataclass(frozen=True)
class LoadedModel:
    model: nn.Module
    device: torch.device
    thresholds: Tuple[float, float]  # music, speech: chosen on validation during training


def find_checkpoint(checkpoint: Union[str, Path, None] = None) -> Path:
    """The given path, or else the one in the environment variable."""
    chosen = checkpoint or os.environ.get(CHECKPOINT_VARIABLE)
    if not chosen:
        raise CheckpointError(f"no checkpoint given: pass its path, or set {CHECKPOINT_VARIABLE}")
    path = Path(chosen).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def pick_device(name: str = "auto") -> torch.device:
    """ "auto" takes the GPU if there is one. Anything else is used as given, or refused."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device {name!r} was asked for, but PyTorch sees no NVIDIA GPU")
    return device


def load_model(checkpoint: Union[str, Path, None] = None, device: str = "auto") -> LoadedModel:
    """Rebuild the network, fill it with the trained weights, and get it ready to score."""
    path = find_checkpoint(checkpoint)
    where = pick_device(device)
    try:
        # weights_only=True reads tensors and plain values; it never runs code from the file.
        content = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as e:
        raise CheckpointError(f"{path} cannot be read as a checkpoint: {e}") from e

    found = content.get("format") if isinstance(content, dict) else None
    if found != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{path} is not a fine-tuned music/speech detector: "
                              f"expected format {CHECKPOINT_FORMAT!r}, found {found!r}")
    thresholds = _thresholds(content, path)
    model = Cnn14DecisionLevelMax(n_classes=len(OUTPUTS))
    try:
        model.load_state_dict(content["model"], strict=True)  # every tensor must fit and none may be missing
    except (KeyError, RuntimeError) as e:
        raise CheckpointError(f"the weights in {path} do not fit our CNN14: {e}") from e
    return LoadedModel(model.to(where).eval().requires_grad_(False), where, thresholds)


def _thresholds(content: dict, path: Path) -> Tuple[float, float]:
    try:
        validation = content["meta"]["val"]
        music, speech = float(validation["threshold"]), float(validation["speech_threshold"])
    except (KeyError, TypeError) as e:
        raise CheckpointError(f"{path} holds no validated thresholds. Use best.pt; last.pt is only "
                              "for resuming training") from e
    if not (0 < music < 1 and 0 < speech < 1):
        raise CheckpointError(f"{path} holds impossible thresholds: music {music}, speech {speech}")
    return music, speech
