"""Read the lips in a whole video: words, word times, word confidence, and where there is no face.

    from scribelake_lips.expert import LipsExpert

    expert = LipsExpert.load("data/weights/vsr_trlrs2lrs3vox2avsp_base.pth")
    reading = expert.read("my_video.mp4")       # any length
    reading.text                                # "bin blue at ..." (lower case)
    reading.words[0]                            # Word(text, start, end, confidence)
    reading.no_face                             # [(start, end), ...] seconds without a face
    reading.records("my_video")                 # the shared output format (issue #1)
    reading.save_features("my_video.npz")       # encoder output for the cross-modal core

or, from a terminal:

    python -m scribelake_lips read my_video.mp4 --out my_video.json --features my_video.npz

How it reads, step by step:
  1. preprocess.video_to_mouths finds the face and cuts out one 88 x 88 mouth picture
     per frame (25 frames per second, 40 ms each).
  2. The mouth track is cut into PIECES (cut_pieces):
       - at every stretch of at least 0.4 s without a face (NO_FACE_GAP_S);
       - and so that no piece is longer than 16 s (MAX_PIECE_S). The model was trained
         on clips of at most 16 s, so we never show it more. A long piece is cut at the
         moment the mouth moves least (lowest change between neighbouring mouth pictures)
         in its last 6 s, most often a pause, like the voice expert cuts at the quietest moment.
  3. Each piece goes through the network once (encoder), then the text is written with the
     reference's beam search (beam 40, CTC weight 0.1), or with the faster greedy decoder.
  4. Word times: Auto-AVSR gives no times, so we line up the written tokens with the CTC
     scores of the frames (ctc_force_align). This is an ESTIMATE (see that function).
  5. Word confidence: the average CTC probability of the word's tokens on the frames the
     alignment gave them. NOT calibrated: it is a score that ranks words, not a true probability.
  6. Every stretch of >= 0.4 s without a face becomes a "no_face" record. A video with no
     face at all gives one "no_face" record over the whole video, never an error.

Limits: GRID and other videos far from the training data (LRS2/LRS3/VoxCeleb2/AVSpeech,
TED and YouTube talks) are read badly. The model writes upper case without punctuation;
we write lower case, like the voice expert, so the core can compare words directly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .model.beam_search import beam_search, greedy_attention
from .model.ctc import ctc_greedy
from .model.load import load_vsr
from .model.tokenizer import Tokenizer, default_tokenizer
from .preprocess.pipeline import MouthTrack, segments_without_face, video_to_mouths
from .record import Record, lips_records

ROOT = Path(__file__).resolve().parents[2]  # experts/lips
DEFAULT_CHECKPOINT = ROOT / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth"
MODEL_FAMILY = "auto-avsr-vsr-base"  # the records say e.g. "auto-avsr-vsr-base@49f77..."

# Where the numbers come from:
# MAX_PIECE_S: Auto-AVSR cuts its training videos into segments of at most 16 s
#   (data/reference/auto_avsr/preparation/README.md, "--seg-duration ... Default: 16";
#   the test list is lrs3_test_transcript_lengths_seg16s.csv). The model never saw longer clips.
#   Small check (greedy, GRID clips glued together, read as ONE piece, 2026-12-29):
#   WER 0.83 (3 s), 0.87 (6 s), 0.71 (12 s), 0.72 (18 s), 0.83 (24 s), 0.85 (30 s);
#   the 30 s track cut by this rule (pieces 14.2 s + 15.8 s) gave 0.63. Few words, so only a hint.
MAX_PIECE_S = 16.0
# SEARCH_S: look for the stillest mouth in the last 6 s of a full piece, so pieces stay >= 10 s.
SEARCH_S = 6.0
# STILL_FRAMES: the mouth movement is averaged over 5 frames (0.2 s) before picking the
#   stillest moment, so one lucky frame inside a word does not win.
STILL_FRAMES = 5
# NO_FACE_GAP_S: a stretch without a face this long (10 frames) splits the video and becomes
#   a no_face record. Shorter drop-outs (a blink of the detector) stay inside the piece; the
#   preprocessing already fills their mouth pictures in from the neighbouring frames.
NO_FACE_GAP_S = 0.4
# MIN_PIECE_FRAMES: a piece shorter than 0.2 s cannot hold a spoken word; it is not read.
MIN_PIECE_FRAMES = 5

Span = Tuple[float, float]


# --------------------------------------------------------------------------
# What comes out
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Word:
    text: str  # lower case
    start: float  # seconds from the start of the video
    end: float
    confidence: float  # 0 to 1, NOT calibrated (see module docstring, step 5)


@dataclass
class LipsReading:
    """Everything the lips expert says about one video. All times are in seconds."""

    seconds: float  # length of the video
    model: str  # e.g. "auto-avsr-vsr-base@49f77ab1"
    method: str  # "beam", "greedy" or "ctc"
    words: List[Word] = field(default_factory=list)
    no_face: List[Span] = field(default_factory=list)  # stretches without a face
    pieces: List[Span] = field(default_factory=list)  # what was read, one model pass each
    unaligned: List[Span] = field(default_factory=list)  # pieces whose words got evenly spread times
    # For the core (save_features). Rows are the frames inside `pieces`, in order.
    encoder: Optional[np.ndarray] = field(default=None, repr=False)  # [N, 768] float16
    frame_index: Optional[np.ndarray] = field(default=None, repr=False)  # [N] int64, frame of the video
    face_present: Optional[np.ndarray] = field(default=None, repr=False)  # [n_frames] bool, whole video
    fps: float = 25.0

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    def records(self, video_id: str) -> List[Record]:
        """One checked record per word and per no-face stretch, in the shared format."""
        return lips_records(video_id, self.words, self.no_face, self.model)

    def to_dict(self) -> dict:
        """For JSON (the encoder features are left out, they are large: see save_features)."""
        return {"seconds": self.seconds, "model": self.model, "method": self.method,
                "text": self.text, "words": [asdict(w) for w in self.words],
                "no_face": self.no_face, "pieces": self.pieces, "unaligned": self.unaligned}

    def save_features(self, path: Union[str, Path]) -> None:
        """Save the model's inner numbers for the cross-modal core, as a .npz file:

        encoder       [N, 768] float16  encoder output (after the 12 Conformer blocks, before
                                        the CTC head / decoder), one row per frame that was read
        times         [N] float64       seconds: row i shows the video at frame_index[i] / fps,
                                        on the timeline of the WHOLE video (not of the piece)
        frame_index   [N] int64         frame number in the whole video (25 fps)
        face_present  [N] bool          True where MediaPipe really saw a face in that frame
                                        (False rows were filled in from neighbouring frames)
        video_face_present [n_frames] bool   the same for every frame of the video
        pieces        [P, 2] float64    (start, end) seconds of each piece; the encoder saw
                                        each piece on its own, so rows do not "see" across pieces
        fps, duration_s                  scalars (25.0, video length in seconds)
        N = 0 (arrays of shape [0, 768] etc.) when there was no face anywhere.
        """
        if self.encoder is None:
            raise ValueError("this reading kept no features (read(..., keep_features=False))")
        idx = self.frame_index
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            encoder=self.encoder,
            times=idx.astype(np.float64) / self.fps,
            frame_index=idx,
            face_present=self.face_present[idx] if len(idx) else np.zeros(0, bool),
            video_face_present=self.face_present,
            pieces=np.asarray(self.pieces, dtype=np.float64).reshape(-1, 2),
            fps=np.float64(self.fps),
            duration_s=np.float64(self.seconds),
        )


# --------------------------------------------------------------------------
# Step 2: cutting the mouth track into pieces
# --------------------------------------------------------------------------
def mouth_motion(mouths: torch.Tensor) -> np.ndarray:
    """[T, 1, 88, 88] mouth pictures -> [T] how much the mouth changes at each frame.

    Value t = mean absolute difference between picture t and picture t-1 (frame 0 copies
    frame 1). Low = the mouth is still, a good place to cut.
    """
    T = mouths.shape[0]
    if T < 2:
        return np.zeros(T)
    diff = (mouths[1:] - mouths[:-1]).abs().flatten(1).mean(1).double().numpy()
    return np.concatenate([diff[:1], diff])


def cut_pieces(face_present: np.ndarray, motion: np.ndarray, fps: float = 25.0,
               max_piece_s: float = MAX_PIECE_S, search_s: float = SEARCH_S,
               gap_s: float = NO_FACE_GAP_S, min_frames: int = MIN_PIECE_FRAMES) -> List[Tuple[int, int]]:
    """Frames -> pieces [(first, end), ...] (end not included), each read on its own.

    1. Frames inside a stretch of >= gap_s without a face belong to no piece.
    2. What is left is cut so that no piece is longer than max_piece_s: each cut falls on
       the stillest moment (lowest `motion`, averaged over STILL_FRAMES) in the last
       search_s of the allowed length.
    3. Pieces shorter than min_frames are dropped.
    """
    missing = ~np.asarray(face_present, dtype=bool)
    T = len(missing)
    gap = round(gap_s * fps)
    longest = int(max_piece_s * fps)
    search = int(search_s * fps)

    # 1. Runs of frames between long no-face stretches.
    runs, i = [], 0
    while i < T:
        j = i
        while j < T and missing[j] == missing[i]:
            j += 1
        if not (missing[i] and j - i >= gap):
            if runs and runs[-1][1] == i:  # glue a short gap to the run before it
                runs[-1] = (runs[-1][0], j)
            else:
                runs.append((i, j))
        i = j

    # 2. Cap every run at `longest` frames, cutting where the mouth is stillest.
    smooth = np.convolve(np.asarray(motion, dtype=np.float64), np.ones(STILL_FRAMES) / STILL_FRAMES, "same")
    pieces = []
    for a, b in runs:
        while b - a > longest:
            first = a + max(1, longest - search)  # earliest allowed cut
            last = a + longest  # latest allowed cut (the piece then has `longest` frames)
            cut = first + int(np.argmin(smooth[first:last + 1]))
            pieces.append((a, cut))
            a = cut
        pieces.append((a, b))
    # 3. Too short to hold a word.
    return [(a, b) for a, b in pieces if b - a >= min_frames]


# --------------------------------------------------------------------------
# Step 4: word times by CTC forced alignment
# --------------------------------------------------------------------------
def ctc_force_align(log_probs: Union[np.ndarray, torch.Tensor], tokens: Sequence[int],
                    blank: int = 0) -> List[Tuple[int, int]]:
    """Which frames each token covers, on the best CTC path that spells exactly `tokens`.

    log_probs [T, V] per-frame CTC log-probabilities. Returns one (first_frame, last_frame)
    per token (both included). Raises ValueError when the tokens cannot fit into T frames
    (CTC needs one frame per token, plus a blank between two equal tokens).

    How (the Viterbi algorithm): write the tokens with a blank before, between and after
    them: [blank, t1, blank, t2, ..., tN, blank]. A path walks through this list from left
    to right, one step per frame; at each frame it may stay, move one place, or jump over a
    blank to the next token (not allowed between two equal tokens). We keep, for every
    frame and place, the best score so far and where it came from, then walk back from the
    end. The frames where the path sits on token k are that token's frames.

    HONEST NOTE: this is an estimate. CTC tends to put a token on one or a few "spike"
    frames, often near the start of the sound, so a word's end is especially uncertain.
    Measured against the true word times of GRID (data/grid/s14/*.align), on the 12 words
    that beam search read correctly in the 10 clips (2026-12-29): starts are on average
    0.107 s LATE (mean |error| 0.108 s, worst 0.17 s); ends are on average 0.181 s EARLY
    (mean |error| 0.181 s, worst 0.40 s), because a word ends one frame after its last spike.
    12 words of one speaker is a very small test; no correction is applied.
    """
    lp = log_probs.detach().cpu().double().numpy() if isinstance(log_probs, torch.Tensor) \
        else np.asarray(log_probs, dtype=np.float64)
    tokens = [int(t) for t in tokens]
    if not tokens:
        return []
    T = lp.shape[0]
    ext = [blank]
    for t in tokens:
        ext += [t, blank]
    S = len(ext)
    ext_arr = np.array(ext)
    # A jump of 2 (skipping the blank) is allowed into a token that differs from the token before it.
    can_skip = np.zeros(S, dtype=bool)
    can_skip[3::2] = ext_arr[3::2] != ext_arr[1:-2:2]

    neg = -np.inf
    score = np.full(S, neg)
    score[0] = lp[0, ext[0]]
    score[1] = lp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)  # 0 = stayed, 1 = moved one place, 2 = skipped a blank
    for t in range(1, T):
        stay = score
        move = np.concatenate([[neg], score[:-1]])
        skip = np.where(can_skip, np.concatenate([[neg, neg], score[:-2]]), neg)
        options = np.stack([stay, move, skip])
        choice = options.argmax(0)
        score = options[choice, np.arange(S)] + lp[t, ext_arr]
        back[t] = choice
    # The path must end on the last token or on the blank after it.
    end = S - 1 if score[S - 1] >= score[S - 2] else S - 2
    if not np.isfinite(score[end]):
        raise ValueError(f"{len(tokens)} tokens do not fit into {T} frames")

    spans = [[-1, -1] for _ in tokens]
    s = end
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:  # sitting on token (s - 1) // 2
            k = (s - 1) // 2
            spans[k][0] = t
            if spans[k][1] < 0:
                spans[k][1] = t
        s -= int(back[t, s])
    return [(a, b) for a, b in spans]


def group_words(tokens: Sequence[int], spans: Sequence[Tuple[int, int]], token_probs: Sequence[float],
                tokenizer: Tokenizer) -> List[Tuple[str, int, int, float]]:
    """Tokens -> words (text, first_frame, end_frame, confidence).

    A SentencePiece token that begins with "▁" starts a new word (e.g. "▁HE" "LLO" -> HELLO).
    A word runs from the first frame of its first token to the last frame of its last token,
    + 1 (end not included). Its confidence is the mean of its tokens' `token_probs`.
    """
    words: List[List[int]] = []
    for k, tok in enumerate(tokens):
        if not words or tokenizer.token_list[tok].startswith("\u2581"):
            words.append([])
        words[-1].append(k)
    out = []
    for ks in words:
        text = tokenizer.decode([tokens[k] for k in ks]).lower()
        if not text:  # e.g. a lone "▁" piece
            continue
        out.append((text, spans[ks[0]][0], spans[ks[-1]][1] + 1, float(np.mean([token_probs[k] for k in ks]))))
    return out


def token_confidence(log_probs: np.ndarray, tokens: Sequence[int], spans: Sequence[Tuple[int, int]]) -> List[float]:
    """Per token: the mean CTC probability of that token over the frames the alignment gave it.

    Between 0 and 1. NOT calibrated: 0.8 does not mean "right 80 % of the time".
    """
    return [float(np.exp(log_probs[a:b + 1, tok]).mean()) for tok, (a, b) in zip(tokens, spans)]


# --------------------------------------------------------------------------
# The expert
# --------------------------------------------------------------------------
def checkpoint_id(path: Union[str, Path]) -> str:
    """First 8 hex digits of the checkpoint's MD5 (the auto_avsr model zoo lists MD5s too:
    49f77 for vsr_trlrs2lrs3vox2avsp_base.pth). Reads the whole file once (~1 GB, a few s)."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()[:8]


class LipsExpert:
    """A loaded Auto-AVSR lip-reading model that reads whole videos."""

    def __init__(self, model, tokenizer: Optional[Tokenizer] = None, name: str = MODEL_FAMILY):
        self.model = model
        self.tokenizer = tokenizer or default_tokenizer()
        self.name = name

    @classmethod
    def load(cls, checkpoint: Union[str, Path] = DEFAULT_CHECKPOINT, device: str = "cpu",
             name: Optional[str] = None) -> "LipsExpert":
        """name: how the model is called in the records (default: auto-avsr-vsr-base@<md5[:8]>,
        hashed once here, not on every read)."""
        model = load_vsr(checkpoint, device=device)
        return cls(model, default_tokenizer(), name or f"{MODEL_FAMILY}@{checkpoint_id(checkpoint)}")

    @torch.no_grad()
    def read(self, video: Union[str, Path, MouthTrack], method: str = "beam", beam_size: int = 40,
             ctc_weight: float = 0.1, keep_features: bool = True, track: str = "reference",
             scene_cuts: bool = False, detector: str = "reference") -> LipsReading:
        """A video file (or a MouthTrack from video_to_mouths) -> LipsReading.

        method: "beam" (the reference's search; defaults beam 40, CTC weight 0.1 as in
        auto_avsr lightning.py), "greedy" (decoder alone, much faster) or "ctc" (CTC alone).
        track / scene_cuts: passed to video_to_mouths. Defaults = exactly the original recipe.
        For YouTube-style videos (several people, shot changes) use track="main", scene_cuts=True.
        detector="small_faces": opt-in far-face detector (docs/FAR_FACES.md).
        Raises FileNotFoundError / RuntimeError if the file cannot be read. No face is NOT an error.
        """
        if method not in ("beam", "greedy", "ctc"):
            raise ValueError(f"method must be 'beam', 'greedy' or 'ctc', got {method!r}")
        if isinstance(video, MouthTrack):
            mouth_track = video
        else:
            mouth_track = video_to_mouths(video, track=track, scene_cuts=scene_cuts, detector=detector)
        track = mouth_track
        fps = track.fps
        reading = LipsReading(round(track.duration_s, 3), self.name, method, fps=fps)

        # Where there is no face. No face at all: one stretch over the whole video, whatever its length.
        if track.mouths.shape[0] == 0:
            reading.no_face = [(0.0, round(track.duration_s, 3))]
            face_present = np.zeros(track.n_frames, dtype=bool)
        else:
            reading.no_face = [(round(s, 3), round(e, 3)) for s, e in segments_without_face(track, NO_FACE_GAP_S)]
            face_present = np.asarray(track.face_present, dtype=bool)
        reading.face_present = face_present

        pieces = cut_pieces(face_present, mouth_motion(track.mouths), fps) if track.mouths.shape[0] else []
        features, rows = [], []
        for a, b in pieces:
            device = next(self.model.parameters()).device
            enc = self.model.encode(track.mouths[a:b].unsqueeze(0).to(device))[0]  # [b - a, 768]
            log_probs = self.model.ctc(enc.unsqueeze(0))[0]  # [b - a, 5049]
            tokens = self._write(enc, log_probs, method, beam_size, ctc_weight)
            self._add_words(tokens, log_probs.cpu().double().numpy(), a, b, reading)
            reading.pieces.append((round(a / fps, 3), round(b / fps, 3)))
            if keep_features:
                features.append(enc.cpu().to(torch.float16).numpy())
                rows.append(np.arange(a, b, dtype=np.int64))
        if keep_features:
            reading.encoder = np.concatenate(features) if features else np.zeros((0, 768), np.float16)
            reading.frame_index = np.concatenate(rows) if rows else np.zeros(0, np.int64)
        return reading

    def _write(self, enc, log_probs, method: str, beam_size: int, ctc_weight: float) -> List[int]:
        """One piece -> its token ids (without <sos>/<eos>)."""
        if method == "beam":
            hyps = beam_search(self.model, enc, beam_size=beam_size, ctc_weight=ctc_weight)
            ids = hyps[0].yseq[1:] if hyps else []
        elif method == "greedy":
            ids = greedy_attention(self.model, enc)
        else:
            ids = ctc_greedy(log_probs, self.model.blank)
        # Keep text tokens only (drop <eos> and anything outside the word pieces).
        return [int(i) for i in ids if 0 < int(i) < self.model.eos]

    def _add_words(self, tokens: List[int], log_probs: np.ndarray, a: int, b: int, reading: LipsReading) -> None:
        """Time the tokens of one piece (frames a..b of the video) and add its words."""
        if not tokens:
            return
        fps = reading.fps
        try:
            spans = ctc_force_align(log_probs, tokens, self.model.blank)
            probs = token_confidence(log_probs, tokens, spans)
        except ValueError:
            # More tokens than CTC can place in this piece (very rare): spread them evenly
            # over the piece and give them confidence 0, so nobody trusts these times.
            edges = np.linspace(0, b - a, len(tokens) + 1)
            spans = [(int(edges[k]), max(int(edges[k]), int(edges[k + 1]) - 1)) for k in range(len(tokens))]
            probs = [0.0] * len(tokens)
            reading.unaligned.append((round(a / fps, 3), round(b / fps, 3)))
        for text, first, end, conf in group_words(tokens, spans, probs, self.tokenizer):
            start = min((a + first) / fps, reading.seconds)
            stop = min((a + end) / fps, reading.seconds)
            reading.words.append(Word(text, round(start, 3), round(max(stop, start), 3),
                                      round(min(max(conf, 0.0), 1.0), 4)))


# --------------------------------------------------------------------------
# Terminal
# --------------------------------------------------------------------------
def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m scribelake_lips",
                                description="Read the lips in a video with Auto-AVSR (no sound needed).")
    todo = p.add_subparsers(dest="todo", required=True)
    r = todo.add_parser("read", help="read one video")
    r.add_argument("video", help="video file")
    r.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    r.add_argument("--out", default=None, help="save words, no-face stretches and records as JSON")
    r.add_argument("--features", default=None, help="save encoder output for the core as .npz")
    r.add_argument("--method", default="beam", choices=["beam", "greedy", "ctc"])
    r.add_argument("--video-id", default=None, help="id in the records (default: file name without extension)")
    r.add_argument("--threads", type=int, default=None, help="CPU threads for torch")
    r.add_argument("--track", default="reference", choices=["reference", "main"],
                   help="reference = original recipe; main = follow one person (YouTube-style videos)")
    r.add_argument("--scene-cuts", action="store_true", help="never fill face gaps across a shot change")
    r.add_argument("--detector", default="reference", choices=["reference", "small_faces"],
                   help="reference = original MediaPipe rule; small_faces = also find far (small) faces")
    a = p.parse_args(argv)

    if a.threads:
        torch.set_num_threads(a.threads)
    reading = LipsExpert.load(a.checkpoint).read(a.video, method=a.method, keep_features=bool(a.features),
                                                 track=a.track, scene_cuts=a.scene_cuts,
                                                 detector=a.detector)
    video_id = a.video_id or Path(a.video).stem
    if a.out:
        out = {**reading.to_dict(), "records": [x.to_dict() for x in reading.records(video_id)]}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.features:
        reading.save_features(a.features)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print(reading.text)
    for s, e in reading.no_face:
        print(f"no face from {s:.2f} to {e:.2f} s")
    for path in (a.out, a.features):
        if path:
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
