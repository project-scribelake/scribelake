"""Load the original Auto-AVSR lip-reading weights into our own model."""

from pathlib import Path
from typing import Union

import torch

from .model import VSRModel


def load_vsr(path: Union[str, Path], device: str = "cpu") -> VSRModel:
    """Build our VSRModel and fill it with an Auto-AVSR checkpoint.

    path  e.g. data/weights/vsr_trlrs2lrs3vox2avsp_base.pth (from the auto_avsr
          README model zoo). The file is a plain dict "weight name -> tensor"
          with the same names as our model (frontend., proj_encoder., encoder.,
          decoder., ctc.). A PyTorch Lightning file (weights under "state_dict"
          with a "model." prefix) is also accepted.

    weights_only=True loads plain tensors only and never runs code from the file.
    strict=True means every weight name must match exactly, with nothing missing
    and nothing extra, so a silent mismatch is impossible.
    The model is returned in eval mode (no dropout, BatchNorm uses its saved
    running statistics).
    """
    checkpoint = torch.load(str(path), map_location=device, weights_only=True)
    state_dict = checkpoint.get("state_dict", checkpoint)
    if all(k.startswith("model.") for k in state_dict):
        state_dict = {k[len("model."):]: v for k, v in state_dict.items()}
    model = VSRModel()
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()
