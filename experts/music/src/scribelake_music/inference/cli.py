"""Find when music and when speech is playing in an audio or video file.

    python -m scribelake_music.inference.cli clip.wav --checkpoint runs/ft1/best.pt
    python -m scribelake_music.inference.cli clip.wav --checkpoint runs/ft1/best.pt --out clip.json

Prints JSON. It says WHEN music plays, not which song it is or who owns it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .model_loader import CHECKPOINT_VARIABLE
from .postprocessor import MIN_DURATION
from .predictor import MusicSpeechPredictor


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", type=Path, help="WAV, FLAC, AIFF, ...; with ffmpeg installed also MP3, OGG, M4A, videos, ...")
    p.add_argument("--checkpoint", type=Path, help=f"best.pt of a training run; default: ${CHECKPOINT_VARIABLE}")
    p.add_argument("--out", type=Path, help="write the JSON to this file instead of the screen")
    p.add_argument("--device", default="auto", help="auto (default), cpu or cuda")
    p.add_argument("--batch-size", type=int, default=8, help="10 s windows at a time; lower it if memory is short")
    p.add_argument("--music-threshold", type=float, help="default: the one stored in the checkpoint")
    p.add_argument("--speech-threshold", type=float, help="default: the one stored in the checkpoint")
    p.add_argument("--min-duration", type=float, default=MIN_DURATION,
                   help=f"ignore changes shorter than this many seconds (default {MIN_DURATION}); 0 = keep all")
    p.add_argument("--steps", action="store_true", help="also list the probabilities for every 320 ms")
    a = p.parse_args(argv)
    try:
        predictor = MusicSpeechPredictor(a.checkpoint, a.device, a.batch_size, a.music_threshold,
                                         a.speech_threshold, a.min_duration)
        text = json.dumps(predictor.predict(a.audio, include_steps=a.steps), indent=2)
        if a.out:
            a.out.write_text(text + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as e:  # a wrong file, setting or device, not a bug: no traceback
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(1) from e
    if a.out:
        print(f"wrote {a.out}", file=sys.stderr)  # stdout is for JSON, and cannot print every file name
    else:
        print(text)


if __name__ == "__main__":
    main()
