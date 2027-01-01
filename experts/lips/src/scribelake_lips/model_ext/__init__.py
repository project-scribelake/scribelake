"""Candidate new layers for the lips model (PLANNED, not trained).

Every module here starts "switched off": with freshly built new layers, the
model gives exactly the same numbers as the original Auto-AVSR rebuild.
Training (frozen original weights, synthetic damage) switches them on.

    film.py        distance: FiLM scale/shift per ResNet stage from face size (+ head yaw)
    attn_pool.py   visibility: attention pooling in place of the 3x3 average pool (A8)
    visibility.py  visibility: per-frame score q in [0, 1] + attention bias log(q)
    robust_model.py RobustVSRModel: original model + opt-in modules, loader, freezing

None of this changes scribelake_lips.model; the original keys load unchanged.
"""

from .attn_pool import AttentionPool2d
from .film import FiLMConditioner, StageFiLM, size_condition
from .robust_model import RobustVSRModel, freeze_base, load_robust, new_parameter_count, set_base_eval
from .visibility import VisibilityHead

__all__ = [
    "AttentionPool2d", "FiLMConditioner", "StageFiLM", "size_condition",
    "VisibilityHead", "RobustVSRModel", "load_robust", "freeze_base", "new_parameter_count",
    "set_base_eval",
]
