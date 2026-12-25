"""Load the original PANNs CNN14 weights into our own model."""

from pathlib import Path
from typing import Union

import torch

from .cnn14 import Cnn14, Cnn14DecisionLevelMax


def load_cnn14(path: Union[str, Path], device: str = "cpu", framewise: bool = False):
    """Build our CNN14 and fill it with a PANNs checkpoint file.

    path       a .pth file from https://zenodo.org/record/3987831, e.g.
               "Cnn14_mAP=0.431.pth" (framewise=False) or
               "Cnn14_DecisionLevelMax_mAP=0.385.pth" (framewise=True).
    framewise  False -> Cnn14 (one score per clip),
               True  -> Cnn14DecisionLevelMax (a score for every 10 ms frame).

    weights_only=True loads plain tensors only, never runs code from the file.
    (The 2019 Zenodo files are in PyTorch's old format, which weights_only
    refuses; scripts/download_weights.py converts them once to the new format.)
    The PANNs files keep the weights under the "model" key (next to training
    info such as the iteration number); a bare state dict also works.
    strict=True means every weight name must match exactly, with nothing
    missing and nothing extra, so a silent mismatch is impossible.
    The model is returned in eval mode (no dropout, no SpecAugment).
    """
    checkpoint = torch.load(str(path), map_location=device, weights_only=True)
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
    model = Cnn14DecisionLevelMax() if framewise else Cnn14()
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()
