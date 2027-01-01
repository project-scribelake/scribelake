"""Training data: clean clips -> cached mouth chunks -> teacher targets -> damaged samples.

Step 1, cache (CPU, once):   video -> MediaPipe -> 96x96 RGB crops, cut into chunks of at
                              most `chunk_seconds`; one compressed .npz per chunk:
                              crops [T,96,96,3] uint8, eye_px [T] float32, face_present [T].
                              Chunks with too few real face frames are skipped.
Step 2, teacher (once):       the frozen ORIGINAL model reads each clean chunk; saved per
                              chunk: encoder output [T,768] fp16, CTC top-k log-probs
                              (indices [T,K] int16, values [T,K] fp16).
Step 3, training samples:     load a chunk + its teacher targets, damage the crops online
                              (damage_online.py) with a seed fixed by (seed, epoch, index),
                              so the robust and plain runs see exactly the same damage.

Clips come from a manifest jsonl ({utterance_id, video_path, transcript?, start?, end?,
video?}, the evaluate/voxmm.py format) or a GRID speaker folder (.mpg + .align).
Manifest lines with "split" other than "train" (e.g. "heldout") are skipped.
The train/validation split is by SPEAKER (manifest "speaker", else source video; GRID:
speaker folder), never by chunk, so no speaker is in both.
"""

from __future__ import annotations

import json
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from ..preprocess.mouth import to_model_input
from .damage_online import DamageConfig, damage_clip

FPS = 25


@dataclass
class SourceClip:
    utterance_id: str
    video_path: Path
    transcript: str = ""
    start: float | None = None
    end: float | None = None
    group: str = ""          # source video / speaker, used for the split


def load_sources(sources: Iterable[str | Path]) -> list[SourceClip]:
    """Manifest .jsonl files and/or GRID speaker folders -> clips."""
    from ..evaluate.voxmm import load_manifest
    from ..stress.metrics import grid_transcripts

    out: list[SourceClip] = []
    for src in sources:
        src = Path(src)
        if src.is_dir():
            for cid, text in sorted(grid_transcripts(src).items()):
                for ext in (".mpg", ".mp4", ".avi"):
                    p = src / f"{cid}{ext}"
                    if p.exists():
                        out.append(SourceClip(f"grid/{src.name}/{cid}", p, text, group=f"grid/{src.name}"))
                        break
        elif src.suffix == ".jsonl":
            raw = {}
            for line in src.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    raw[str(r["utterance_id"])] = r
            for u in load_manifest(src):
                r = raw.get(u.utterance_id, {})
                if r.get("split", "train") != "train":      # never train on held-out lines
                    continue
                group = r.get("speaker") or u.video or u.utterance_id
                out.append(SourceClip(f"{src.parent.name}/{u.utterance_id}", u.video_path, u.transcript or "",
                                      u.start, u.end, group=f"{src.parent.name}/{group}"))
        else:
            raise ValueError(f"unknown source {src} (want a .jsonl manifest or a GRID folder)")
    return out


def safe_name(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


def is_val(group: str, val_fraction: float, seed: int = 0) -> bool:
    """Deterministic split by source group."""
    if val_fraction <= 0:
        return False
    h = zlib.crc32(f"{seed}|{group}".encode()) % 10_000
    return h < val_fraction * 10_000


def to_grey_u8(crops: np.ndarray) -> np.ndarray:
    """[T,96,96,3] RGB -> [T,96,96] uint8 grey with the model's grey weights (rounded)."""
    from ..preprocess.mouth import GRAY_WEIGHTS
    g = crops[..., 0] * GRAY_WEIGHTS[0] + crops[..., 1] * GRAY_WEIGHTS[1] + crops[..., 2] * GRAY_WEIGHTS[2]
    return np.clip(np.round(g), 0, 255).astype(np.uint8)


def cache_clip(clip: SourceClip, cache_dir: Path, chunk_seconds: float = 4.0, min_face: float = 0.9,
               detector: str = "reference", store: str = "rgb") -> list[dict]:
    """Preprocess one clip into chunk .npz files. Returns index rows (one per kept chunk).

    store="grey" keeps one channel (about 3x smaller on disk); load_chunk turns it back
    into 3 equal channels. The teacher is computed from the same loaded crops, so the
    teacher and student inputs always match (grey storage is not bit-identical to the
    original RGB pipeline: the grey weights sum to 0.9999 and values are rounded)."""
    from ..evaluate.voxmm import Utterance, clip_for
    from ..preprocess.pipeline import video_to_mouths
    from ..preprocess.video import probe_video

    cache_dir = Path(cache_dir)
    (cache_dir / "chunks").mkdir(parents=True, exist_ok=True)
    # Frame rate: video_to_mouths always delivers 25 fps (ffmpeg fps=25 filter for 30/50/60 fps
    # or variable-rate files, see preprocess/video.py), and clip_for re-encodes cut pieces at
    # 25 fps; the original rate is recorded in the index as source_fps.
    source_fps = float(probe_video(Path(clip.video_path)).source_fps)
    with tempfile.TemporaryDirectory() as tmp:
        path = clip.video_path
        if clip.start is not None and clip.end is not None:      # else the whole file (e.g. GRID: end None)
            path = clip_for(Utterance(clip.utterance_id, clip.video_path, clip.transcript, clip.start, clip.end),
                            Path(tmp))
        track = video_to_mouths(path, keep_crops=True, detector=detector)
    if abs(float(track.fps) - FPS) > 1e-6:
        raise RuntimeError(f"{clip.utterance_id}: track is {track.fps} fps, expected {FPS}")
    t = int(track.mouths.shape[0])
    if t == 0 or track.crops is None:
        return []
    eye = track.eye_dist_px if track.eye_dist_px is not None else \
        np.linalg.norm(track.landmarks[:, 1] - track.landmarks[:, 0], axis=1)
    n = max(1, int(round(chunk_seconds * FPS)))
    rows = []
    starts = list(range(0, t, n))
    for ci, a in enumerate(starts):
        b = min(t, a + n)
        if b - a < max(8, n // 4):            # tiny tail: skip
            continue
        present = track.face_present[a:b]
        if present.mean() < min_face:
            continue
        name = f"{safe_name(clip.utterance_id)}__{ci:03d}"
        crops = track.crops[a:b] if store == "rgb" else to_grey_u8(track.crops[a:b])
        np.savez_compressed(cache_dir / "chunks" / f"{name}.npz", crops=crops,
                            eye_px=np.asarray(eye[a:b], np.float32), face_present=present)
        rows.append({"chunk": name, "utterance_id": clip.utterance_id, "group": clip.group,
                     "start_frame": a, "frames": b - a, "fps": FPS, "source_fps": source_fps,
                     # a transcript only makes sense for a chunk that is the whole clip
                     "transcript": clip.transcript if (a == 0 and b == t) else ""})
    return rows


def read_index(cache_dir: Path) -> list[dict]:
    p = Path(cache_dir) / "index.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_cache(clips: list[SourceClip], cache_dir: Path, chunk_seconds: float = 4.0, min_face: float = 0.9,
                detector: str = "reference", log=print, store: str = "rgb") -> list[dict]:
    """Cache every clip (resumable: clips already in index.jsonl or done.txt are skipped)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    done_path = cache_dir / "done.txt"
    done = set(done_path.read_text(encoding="utf-8").splitlines()) if done_path.exists() else set()
    failed = 0
    with open(cache_dir / "index.jsonl", "a", encoding="utf-8") as idx, open(done_path, "a", encoding="utf-8") as dn:
        for k, clip in enumerate(clips):
            if clip.utterance_id in done:
                continue
            try:
                rows = cache_clip(clip, cache_dir, chunk_seconds, min_face, detector, store)
            except Exception as e:  # noqa: BLE001 - one bad video must not stop a long run
                # Not marked done: a fixed path or a rerun retries it. Logged to failed.txt.
                log(f"[{k + 1}/{len(clips)}] {clip.utterance_id}: FAILED {type(e).__name__}: {e}")
                with open(cache_dir / "failed.txt", "a", encoding="utf-8") as fl:
                    fl.write(f"{clip.utterance_id}\t{clip.video_path}\t{type(e).__name__}: {e}\n")
                failed += 1
                continue
            for r in rows:
                idx.write(json.dumps(r) + "\n")
            idx.flush()
            dn.write(clip.utterance_id + "\n")
            dn.flush()
            log(f"[{k + 1}/{len(clips)}] {clip.utterance_id}: {len(rows)} chunks")
    if failed:
        log(f"WARNING: {failed} of {len(clips)} clips FAILED (see {cache_dir / 'failed.txt'}); "
            "they are not marked done, so fixing the cause and rerunning retries them.")
        if failed == len(clips):
            raise RuntimeError(f"every clip failed (first causes in {cache_dir / 'failed.txt'}); "
                               "check the video paths in the manifest")
    return read_index(cache_dir)


def load_chunk(cache_dir: Path, name: str) -> dict:
    with np.load(Path(cache_dir) / "chunks" / f"{name}.npz") as z:
        out = {k: z[k] for k in z.files}
    if out["crops"].ndim == 3:                                  # stored grey -> 3 equal channels
        out["crops"] = np.repeat(out["crops"][..., None], 3, axis=-1)
    return out


def teacher_path(teacher_dir: Path, name: str) -> Path:
    return Path(teacher_dir) / f"{name}.npz"


@torch.no_grad()
def teacher_targets(model, crops: np.ndarray, topk: int = 32, device: str = "cpu") -> dict:
    """The original model on a CLEAN chunk: encoder out fp16 + CTC top-k log-probs."""
    video = to_model_input(crops).unsqueeze(0).to(device)
    enc = model.encode(video)                                  # [1, T, 768]
    logp = model.ctc(enc)[0]                                   # [T, V]
    vals, idx = logp.topk(topk, dim=-1)
    return {"enc": enc[0].cpu().numpy().astype(np.float16),
            "topk_idx": idx.cpu().numpy().astype(np.int16),
            "topk_logp": vals.cpu().numpy().astype(np.float16)}


class DamagedChunks(Dataset):
    """Cached clean chunks -> (damaged input, labels, teacher targets) samples."""

    def __init__(self, cache_dir: Path, teacher_dir: Path, rows: list[dict], damage: DamageConfig,
                 seed: int = 0, tokenizer=None, damage_on: bool = True):
        self.cache_dir, self.teacher_dir = Path(cache_dir), Path(teacher_dir)
        self.rows, self.damage, self.seed = rows, damage, seed
        self.tokenizer, self.damage_on = tokenizer, damage_on
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def sample_seed(self, i: int) -> int:
        return (self.seed * 1_000_003 + self.epoch * 10_007 + i) % (2 ** 32)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        ch = load_chunk(self.cache_dir, row["chunk"])
        with np.load(teacher_path(self.teacher_dir, row["chunk"])) as z:
            tea = {k: z[k] for k in z.files}
        if self.damage_on:
            rng = np.random.default_rng(self.sample_seed(i))
            crops, lab = damage_clip(ch["crops"], ch["eye_px"], rng, self.damage)
        else:
            t = ch["crops"].shape[0]
            crops = ch["crops"]
            lab = {"face_px": ch["eye_px"].astype(np.float32), "visible": np.ones(t, np.float32),
                   "missing": np.zeros(t, bool), "params": {"clean": True}}
        item = {
            "video": to_model_input(crops),                                   # [T, 1, 88, 88]
            "face_px": torch.from_numpy(np.nan_to_num(lab["face_px"], nan=0.0)),
            "visible": torch.from_numpy(lab["visible"]),
            "missing": torch.from_numpy(lab["missing"]),
            "t_enc": torch.from_numpy(tea["enc"]),
            "t_idx": torch.from_numpy(tea["topk_idx"].astype(np.int64)),
            "t_logp": torch.from_numpy(tea["topk_logp"]),
            "chunk": row["chunk"],
            "params": lab["params"],
        }
        text = row.get("transcript") or ""
        if self.tokenizer is not None and text:
            item["tokens"] = torch.tensor(self.tokenizer.encode(text.upper()), dtype=torch.long)
        return item


def collate(batch: list[dict]) -> dict:
    """Pad to the longest chunk; mask [B, 1, T] True on real frames."""
    b = len(batch)
    t = max(x["video"].shape[0] for x in batch)
    k = batch[0]["t_idx"].shape[1]
    out = {
        "video": torch.zeros(b, t, 1, 88, 88),
        "face_px": torch.zeros(b, t),
        "visible": torch.zeros(b, t),
        "missing": torch.zeros(b, t, dtype=torch.bool),
        "t_enc": torch.zeros(b, t, batch[0]["t_enc"].shape[1], dtype=torch.float16),
        "t_idx": torch.zeros(b, t, k, dtype=torch.long),
        "t_logp": torch.zeros(b, t, k, dtype=torch.float16),
        "mask": torch.zeros(b, 1, t, dtype=torch.bool),
        "lengths": torch.zeros(b, dtype=torch.long),
        "chunks": [x["chunk"] for x in batch],
        "params": [x["params"] for x in batch],
    }
    toks = []
    for j, x in enumerate(batch):
        n = x["video"].shape[0]
        for key in ("video", "face_px", "visible", "missing", "t_enc", "t_idx", "t_logp"):
            out[key][j, :n] = x[key]
        out["mask"][j, 0, :n] = True
        out["lengths"][j] = n
        toks.append(x.get("tokens"))
    if all(tk is not None for tk in toks):
        out["tokens"] = torch.cat(toks)
        out["token_lengths"] = torch.tensor([len(tk) for tk in toks], dtype=torch.long)
    return out
