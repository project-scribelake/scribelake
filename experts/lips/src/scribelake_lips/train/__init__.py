"""Lips phase 2 training kit (self-distillation with synthetic damage, 4 GB GPU).

    data.py           clips -> cached clean mouth chunks -> teacher targets -> damaged samples
    damage_online.py  fast crop-level damage with known labels (distance, occlusion, blur,
                      JPEG, frame drops)
    losses.py         encoder MSE + cosine, CTC top-K KL, visibility BCE, optional CTC
    loop.py           student (robust or plain), forward with checkpointing, train loop

Scripts: scripts/precompute_teacher.py, scripts/gpu_fit_test.py, scripts/train_robust.py,
scripts/eval_student.py.  Guide for the GPU machine: TRAIN_ON_GPU.md.
"""

from .damage_online import DamageConfig, damage_clip
from .losses import total_loss
from .loop import DEFAULT_CONFIG, build_student, load_config, load_student_for_eval, student_forward, train

__all__ = ["DamageConfig", "damage_clip", "total_loss", "DEFAULT_CONFIG", "build_student", "load_config",
           "load_student_for_eval", "student_forward", "train"]
