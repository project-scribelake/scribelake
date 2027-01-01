"""Run the (unchanged) lip model on in-memory frames and score the result.

frames_to_track(frames)
    The pipeline's default road (preprocess/pipeline.py, track="reference",
    scene_cuts=False) on frames that are already in memory: detect (full range,
    short range if nothing), fill gaps, smooth, straighten, cut, normalise. Same
    building blocks, same order; tests/test_stress_damage.py checks it gives exactly
    the same mouths as video_to_mouths() on a clean clip.

oracle_track(frames, raw)
    Same, but with GIVEN face points instead of running the detector (the clean
    clip's points, moved with the damage). Comparing the two separates
    "the detector lost the face" from "the model cannot read the crop".

run_model(model, tokenizer, track, method)
    Encoder + greedy / beam text, plus the CTC confidence of what was written.

Scores (all computed per clip, summed per condition in scripts/stress_test.py):
    wer vs truth            word errors / true words (evaluate/wer.py normalisers)
    self-agreement          WER of the damaged text against the model's OWN clean text
                            (needs no transcript; 0 = it says the same as on the clean clip)
    face found              share of frames where the detector saw a face
    confidence              mean CTC probability of the written tokens (NOT calibrated)
    feature cosine          mean over frames of cos(encoder feature damaged, clean)
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import torch

from ..expert import ctc_force_align, token_confidence
from ..preprocess.mouth import CROP_SIZE, crop_mouth, interpolate_landmarks, load_stable_reference, to_model_input
from ..preprocess.pipeline import MouthTrack
from .damage import detect_reference


def _crops_from_raw(frames: Sequence[np.ndarray], raw: list) -> tuple[np.ndarray, np.ndarray] | None:
    filled = interpolate_landmarks(raw)
    if filled is None:
        return None
    stable = load_stable_reference()
    n = len(frames)
    crops = np.zeros((n, CROP_SIZE, CROP_SIZE, 3), np.uint8)
    present = np.array([lm is not None for lm in raw], dtype=bool)
    for i, frame in enumerate(frames):
        try:
            crop = crop_mouth(frame, filled, i, stable)
        except OverflowError:
            crop, present[i] = None, False
        if crop is not None and crop.shape == crops.shape[1:]:
            crops[i] = crop
        else:
            present[i] = False
    return crops, present


def _track(frames, raw, sel, fps) -> MouthTrack:
    n = len(frames)
    got = _crops_from_raw(frames, raw)
    if got is None:
        return MouthTrack(mouths=torch.zeros((0, 1, 88, 88)), times=np.zeros(0), face_present=np.zeros(0, bool),
                          fps=fps, duration_s=n / fps, n_frames=n, model_selection=None, raw_landmarks=raw)
    crops, present = got
    return MouthTrack(mouths=to_model_input(crops), times=np.arange(n) / fps, face_present=present,
                      fps=fps, duration_s=n / fps, n_frames=n, model_selection=sel, raw_landmarks=raw)


def frames_to_track(frames: Sequence[np.ndarray], fps: float = 25.0) -> MouthTrack:
    """Default pipeline on in-memory frames (detector included)."""
    raw, sel = detect_reference(frames)
    return _track(frames, raw, sel, fps)


def oracle_track(frames: Sequence[np.ndarray], raw: list, fps: float = 25.0) -> MouthTrack:
    """Pipeline with given points (no detector). `raw`: per frame [4, 2] points or None."""
    raw = [None if r is None else np.asarray(r, dtype=np.float64) for r in raw]
    return _track(frames, raw, -1, fps)


@torch.no_grad()
def run_model(model, tokenizer, track: MouthTrack, method: str = "greedy", beam_size: int = 40,
              ctc_weight: float = 0.1) -> dict:
    """Read one track. Returns hyp, token ids, encoder features [T, 768] (numpy) and confidence."""
    from ..model import beam_search, greedy_attention

    out = {"n_frames": int(track.n_frames),
           "face_found": float(track.face_present.mean()) if track.face_present.size else 0.0}
    if track.mouths.shape[0] == 0:
        return {**out, "hyp": "", "ids": [], "enc": None, "confidence": None, "seconds": 0.0}
    t = time.perf_counter()
    enc = model.encode(track.mouths.unsqueeze(0))[0]
    if method == "beam":
        hyps = beam_search(model, enc, beam_size=beam_size, ctc_weight=ctc_weight, penalty=0.0)
        ids = list(hyps[0].yseq[1:]) if hyps else []
    elif method == "greedy":
        ids = list(greedy_attention(model, enc))
    else:
        raise ValueError(method)
    ids = [int(i) for i in ids if int(i) != model.eos]
    lp = model.ctc(enc.unsqueeze(0))[0].numpy()
    conf = None
    if ids:
        try:
            spans = ctc_force_align(lp, ids)
            conf = float(np.mean(token_confidence(lp, ids, spans)))
        except ValueError:
            conf = None
    return {**out, "hyp": tokenizer.decode(ids), "ids": ids, "enc": enc.numpy(), "confidence": conf,
            "seconds": time.perf_counter() - t}


def feature_cosine(enc: np.ndarray | None, clean: np.ndarray | None) -> float | None:
    """Mean over frames of the cosine between damaged and clean encoder features."""
    if enc is None or clean is None or enc.shape != clean.shape:
        return None
    a = enc / (np.linalg.norm(enc, axis=1, keepdims=True) + 1e-9)
    b = clean / (np.linalg.norm(clean, axis=1, keepdims=True) + 1e-9)
    return float((a * b).sum(axis=1).mean())


# --------------------------------------------------------------------------- clips to test

LIPS_DIR = __import__("pathlib").Path(__file__).resolve().parents[3]


class Clip:
    """One test clip: an id, a video file (whole file is read), the true text or ''."""

    def __init__(self, clip_id: str, path, transcript: str, dataset: str, group: str):
        self.clip_id, self.path, self.transcript = clip_id, path, transcript
        self.dataset, self.group = dataset, group

    def __repr__(self) -> str:
        return f"Clip({self.clip_id!r}, {self.dataset})"


def grid_transcripts(grid_dir) -> dict:
    """{clip id: true sentence} from sentences.txt, else from the .align files (sil/sp dropped)."""
    from pathlib import Path
    grid_dir = Path(grid_dir)
    s = grid_dir / "sentences.txt"
    if s.exists():
        return dict(line.split(" ", 1) for line in s.read_text(encoding="utf-8").splitlines() if line.strip())
    out = {}
    for a in sorted(grid_dir.glob("*.align")):
        words = [ln.split()[2] for ln in a.read_text(encoding="utf-8").splitlines() if len(ln.split()) == 3]
        out[a.stem] = " ".join(w for w in words if w not in ("sil", "sp"))
    return out


def grid_clips(grid_dir) -> list:
    from pathlib import Path
    grid_dir = Path(grid_dir)
    clips = []
    for cid, text in sorted(grid_transcripts(grid_dir).items()):
        for ext in (".mpg", ".mp4", ".avi"):
            p = grid_dir / f"{cid}{ext}"
            if p.exists():
                clips.append(Clip(f"grid/{grid_dir.name}/{cid}", p, text, "grid", grid_dir.name))
                break
    return clips


def nasa_clips() -> list:
    """The public-domain NASA segments of docs/REAL_VIDEO_CHECK.md (S7 = voice-over, left out;
    S5 has no trusted caption, so it counts for self-agreement only)."""
    import json
    res = LIPS_DIR / "data" / "real" / "results.json"
    if not res.exists():
        return []
    seen, clips = set(), []
    for row in json.loads(res.read_text(encoding="utf-8")):
        seg = row["segment"]
        if seg in seen or seg == "S7":
            continue
        seen.add(seg)
        p = LIPS_DIR / "data" / "real" / "segments" / f"{seg}.mp4"
        if p.exists():
            clips.append(Clip(f"nasa/{seg}", p, row.get("caption") or "", "nasa", row["video"]))
    return clips


def manifest_clips(manifest, work_dir) -> list:
    """jsonl {utterance_id, video_path, transcript, start?, end?, video?} (evaluate/voxmm.py format).
    An empty transcript is allowed (self-agreement only)."""
    from ..evaluate.voxmm import clip_for, load_manifest
    from pathlib import Path
    manifest = Path(manifest)
    out = []
    for u in load_manifest(manifest):
        out.append(Clip(f"{manifest.parent.name}/{u.utterance_id}", clip_for(u, work_dir), u.transcript or "",
                        manifest.parent.name, u.video or u.utterance_id))
    return out


def default_clips(work_dir) -> list:
    """GRID speakers found under data/grid/*, the NASA segments, and data/real2/manifest.jsonl if present."""
    clips = []
    grid_root = LIPS_DIR / "data" / "grid"
    for d in sorted(p for p in grid_root.glob("s*") if p.is_dir()):
        clips += grid_clips(d)
    clips += nasa_clips()
    m = LIPS_DIR / "data" / "real2" / "manifest.jsonl"
    if m.exists():
        clips += manifest_clips(m, work_dir)
    return clips
