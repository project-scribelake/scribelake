"""Stress test for the lips expert: damage videos in measured steps, see where reading breaks.

Two boundaries for YouTube / live video (Hrithik, 2026-12-29):
  distance    = how big the mouth is in the ORIGINAL video, in pixels (mouth width)
  visibility  = how much of the mouth can be seen (0..100 %)

  damage.py   the damage operations (distance, occlusion, blur, compression, frame drops)
              and the "true" mouth geometry they are measured against
  metrics.py  frames -> mouth pictures -> model, plus the scores we compare
              (WER, self-agreement with the clean output, face found, confidence,
              feature similarity)

Nothing here changes the model or the default preprocessing. The damage is applied to
the RAW frames, before face detection, so the face detector is stressed as well.
"""

from .damage import CONDITIONS, Condition, MouthGeometry, apply_condition, clean_geometry
from .metrics import frames_to_track, oracle_track, run_model

__all__ = ["CONDITIONS", "Condition", "MouthGeometry", "apply_condition", "clean_geometry",
           "frames_to_track", "oracle_track", "run_model"]
