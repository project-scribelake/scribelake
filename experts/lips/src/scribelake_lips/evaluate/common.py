"""Pieces shared by the GRID and LRS-VoxMM evaluations.

  - `Decoder`: video file -> mouth pictures -> text, with timings.
  - `provenance()`: which code, weights and library versions made a result,
    so every results file can be traced back (needed for the paper).
"""

from __future__ import annotations

import platform
import subprocess
import time
from pathlib import Path

import torch

LIPS = Path(__file__).resolve().parents[3]          # experts/lips
WEIGHTS = LIPS / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth"
RESULTS = LIPS / "data" / "results"

# Reference decoding settings (Auto-AVSR get_beam_search_decoder defaults).
BEAM_SIZE = 40
CTC_WEIGHT = 0.1
PENALTY = 0.0


class Decoder:
    """Loads our model once and reads the lips of one video file at a time.

    method: "beam" (reference joint CTC/attention search, beam 40, ctc 0.1)
            or "greedy" (decoder alone, best token each step; much faster).
    """

    def __init__(self, weights: str | Path = WEIGHTS, method: str = "beam"):
        if method not in ("beam", "greedy"):
            raise ValueError(f"method must be 'beam' or 'greedy', got {method!r}")
        from scribelake_lips.model import default_tokenizer, load_vsr

        self.method = method
        t = time.perf_counter()
        self.model = load_vsr(weights).eval()
        self.load_s = time.perf_counter() - t
        self.tokenizer = default_tokenizer()

    def settings(self) -> dict:
        if self.method == "beam":
            return {"method": "beam", "beam_size": BEAM_SIZE, "ctc_weight": CTC_WEIGHT,
                    "length_bonus": PENALTY, "lm": "off", "maxlen": "T (number of frames)"}
        return {"method": "greedy", "uses": "attention decoder only, argmax each step",
                "lm": "off", "maxlen": "T (number of frames)"}

    @torch.no_grad()
    def __call__(self, video_path: str | Path) -> dict:
        """Video -> {"hyp", "n_frames", "frames_with_face", "timings_s"}.

        A video where no face is found gives hyp "" (counted as all deletions).
        """
        from scribelake_lips.model import beam_search, greedy_attention
        from scribelake_lips.preprocess.pipeline import video_to_mouths

        times = {}
        t = time.perf_counter()
        track = video_to_mouths(video_path)
        times["preprocess_s"] = time.perf_counter() - t
        out = {"n_frames": int(track.n_frames), "frames_with_face": int(track.face_present.sum())}
        if track.mouths.shape[0] == 0:
            return {"hyp": "", "no_face": True, **out, "timings_s": times}

        t = time.perf_counter()
        enc = self.model.encode(track.mouths.unsqueeze(0))[0]
        times["network_s"] = time.perf_counter() - t

        t = time.perf_counter()
        if self.method == "beam":
            hyps = beam_search(self.model, enc, beam_size=BEAM_SIZE, ctc_weight=CTC_WEIGHT,
                               penalty=PENALTY)
            ids = hyps[0].yseq[1:] if hyps else []
        else:
            ids = greedy_attention(self.model, enc)
        times["decode_s"] = time.perf_counter() - t
        times["total_s"] = sum(times.values())
        return {"hyp": self.tokenizer.decode(ids), "no_face": False, **out, "timings_s": times}


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=LIPS, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def checkpoint_md5(weights: str | Path = WEIGHTS) -> str | None:
    """MD5 written in data/weights/KEYS.txt (computed once at download; not re-hashed here)."""
    keys = Path(weights).parent / "KEYS.txt"
    if not keys.exists():
        return None
    for line in keys.read_text(encoding="utf-8").splitlines()[:5]:
        if line.startswith("MD5:"):
            return line.split(":", 1)[1].strip()
    return None


def provenance(weights: str | Path = WEIGHTS) -> dict:
    """Code commit (+ whether experts/lips has uncommitted changes), weights, versions, CPU."""
    import cv2
    import numpy as np

    try:
        import mediapipe
        mp_version = mediapipe.__version__
    except ImportError:
        mp_version = None
    return {
        "code_commit": _git("rev-parse", "HEAD") or None,
        "code_dirty": bool(_git("status", "--porcelain", "--", ".")),
        "code_branch": _git("rev-parse", "--abbrev-ref", "HEAD") or None,
        "checkpoint": Path(weights).name,
        "checkpoint_md5": checkpoint_md5(weights),
        "checkpoint_md5_source": "data/weights/KEYS.txt",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "mediapipe": mp_version,
        "cpu": platform.processor(),
        "torch_threads": torch.get_num_threads(),
        "device": "cpu",
    }
