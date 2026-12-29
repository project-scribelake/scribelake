"""Small real-video smoke test of the lips pipeline (see docs/REAL_VIDEO_CHECK.md).

For each hand-picked segment of a public-domain NASA video:
  1. cut the segment out with ffmpeg (data/real/segments/S?.mp4),
  2. run our face/mouth pipeline twice:
       "reference" = defaults (exactly Auto-AVSR's recipe),
       "main+cuts" = track="main", scene_cuts=True (our opt-in options),
  3. read the lips with the model (beam search, like the reference),
  4. print face-present %, cuts, text, caption and a simple word error rate,
  5. save a 4 x 4 picture of mouth crops per segment and mode
     (data/real/S?_<mode>_crops.png; red frame = "no face" in that frame).

Run from experts/lips:  ./.venv/Scripts/python scripts/real_video_check.py
Needs data/real/V1.webm .. V3.webm (download links in the doc) and the weights.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.model.beam_search import beam_search  # noqa: E402
from scribelake_lips.model.load import load_vsr  # noqa: E402
from scribelake_lips.model.tokenizer import default_tokenizer  # noqa: E402
from scribelake_lips.preprocess.pipeline import segments_without_face, video_to_mouths  # noqa: E402

REAL = LIPS / "data" / "real"
CKPT = LIPS / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth"

# (name, video, start s, end s, caption text or None if not scored).  Chosen
# BEFORE any model output; see section 2 of docs/REAL_VIDEO_CHECK.md.
SEGMENTS = [
    ("S1", "V1", 0.03, 11.22, "Hello, as NASA Administrator I wanted to talk to the entire workforce about the "
     "status of one of our flagship missions, the James Webb Space Telescope."),
    ("S2", "V1", 11.22, 25.11, "As you know there have been delays in the mission's integration and testing, and "
     "NASA called an independent review board for the telescope. That review board's assessment has been "
     "completed. We have evaluated the board's findings and we"),
    ("S3", "V1", 101.42, 111.78, "ultimately we succeed. We will get there with Webb and I thank you all for your "
     "patience and flexibility as we carry out all the great missions of this agency."),
    ("S4", "V3", 32.71, 41.84, "The importance of landing humans back on the Moon is we're going back in a way "
     "that is totally different."),
    # S5: NOT scored.  When choosing it we misread the caption time 00:01:52 as 52 s; the caption
    # below belongs to 112.65-119.72 s.  What is really said at 52.65-59.72 s is the end of caption 7
    # and the start of caption 8, whose exact split is unknown.  See docs/REAL_VIDEO_CHECK.md.
    ("S5", "V3", 52.65, 59.72, None),
    ("S6", "V3", 224.27, 232.33, "I'd like to thank the companies for the great work this past year. "
     "We've all learned a lot."),
    ("S7", "V2", 15.64, 25.65, None),  # voice-over: face/cut statistics only
]
MODES = {"reference": dict(), "main+cuts": dict(track="main", scene_cuts=True)}


def cut_segment(video: Path, start: float, end: float, out: Path) -> Path:
    """Re-encode [start, end) of `video` to `out` (frame-accurate, original frame rate)."""
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video), "-ss", f"{start:.3f}",
                        "-t", f"{end - start:.3f}", "-an", "-c:v", "libx264", "-crf", "16",
                        "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def words(text: str) -> list[str]:
    """Lower-case words without punctuation (apostrophes kept: "we're" stays one word)."""
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("-", " ")).split()


def wer(ref: str, hyp: str) -> tuple[float, int]:
    """Word error rate = (substitutions + deletions + insertions) / words in ref.  Returns (wer, n_ref)."""
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))  # edit distance, one row at a time
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(len(r), 1), len(r)


def crop_grid(track, out: Path, n: int = 16) -> None:
    """Save n evenly spaced 96 x 96 colour crops as a 4 x 4 picture; red frame = no face."""
    tiles = []
    total = track.crops.shape[0]
    for i in np.linspace(0, max(total - 1, 0), n).round().astype(int):
        tile = cv2.cvtColor(track.crops[i], cv2.COLOR_RGB2BGR) if total else np.zeros((96, 96, 3), np.uint8)
        color = (0, 200, 0) if total and track.face_present[i] else (0, 0, 255)
        tile = cv2.copyMakeBorder(tile, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=color)
        cv2.putText(tile, f"{i / track.fps:.1f}s", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
        tiles.append(tile)
    rows = [np.hstack(tiles[k:k + 4]) for k in range(0, n, 4)]
    cv2.imwrite(str(out), np.vstack(rows))


def main() -> None:
    torch.set_num_threads(4)  # the CPU is shared with other jobs
    torch.manual_seed(0)
    model = load_vsr(CKPT).eval()
    tok = default_tokenizer()
    results = []
    for name, vid, start, end, caption in SEGMENTS:
        clip = cut_segment(REAL / f"{vid}.webm", start, end, REAL / "segments" / f"{name}.mp4")
        for mode, options in MODES.items():
            t0 = time.time()
            track = video_to_mouths(clip, keep_crops=True, **options)
            n = track.n_frames
            row = dict(segment=name, video=vid, start=start, end=end, mode=mode, n_frames=n,
                       face_pct=round(100.0 * float(track.face_present.sum()) / max(n, 1), 1),
                       cuts=[round(c, 2) for c in track.cut_times],
                       n_tracks_used=(len(set(track.track_ids[track.track_ids >= 0].tolist()))
                                      if track.track_ids is not None else None),
                       no_face_spans=[(round(a, 2), round(b, 2)) for a, b in segments_without_face(track, 0.2)],
                       caption=caption)
            if track.mouths.shape[0] > 0:
                with torch.no_grad():
                    enc = model.encode(track.mouths.unsqueeze(0))
                    hyps = beam_search(model, enc[0], beam_size=40, ctc_weight=0.1)
                row["text"] = tok.decode(hyps[0].yseq[1:])
            else:
                row["text"] = ""
            if caption is not None:
                row["wer"], row["n_ref_words"] = wer(caption, row["text"])
                row["wer"] = round(row["wer"], 3)
            row["seconds"] = round(time.time() - t0, 1)
            crop_grid(track, REAL / f"{name}_{mode.replace('+', '_')}_crops.png")
            results.append(row)
            print(json.dumps(row), flush=True)
    (REAL / "results.json").write_text(json.dumps(results, indent=1))

    print("\n| Seg | Mode | Frames | Face % | Cuts (s) | Tracks | WER | Model text |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        w = f"{r['wer']:.2f}" if "wer" in r else "-"
        print(f"| {r['segment']} | {r['mode']} | {r['n_frames']} | {r['face_pct']} | {r['cuts'] or '-'} | "
              f"{r['n_tracks_used'] if r['n_tracks_used'] is not None else '-'} | {w} | {r['text']} |")


if __name__ == "__main__":
    main()
