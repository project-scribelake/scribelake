"""Make the damaged test set: per-frame labels, preview sheets and (optionally) the videos.

Run:  .venv/Scripts/python scripts/make_damaged_set.py [--save-video] [--clips N]
          [--conditions a,b,...] [--grid-dir ...] [--manifest ...]

The damage is deterministic (fixed seed per clip and condition, stress/damage.py), so
scripts/stress_test.py rebuilds exactly the same damaged frames in memory and does not
need these files. They are for looking at and for re-use by other tools:

  data/stress/labels/<clip>/<condition>.json   per frame: eye distance px, mouth width px,
                                               visible share, frozen, clean face present,
                                               plus the damage settings and seed
  data/stress/previews/<clip>.png              one middle frame per condition, cut around
                                               the mouth (to check the damage looks right)
  data/stress/videos/<clip>/<condition>.mkv    only with --save-video: lossless
                                               (libx264rgb -qp 0, 25 fps). Big: about
                                               5-60 MB per clip and condition.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

LIPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIPS / "src"))

from scribelake_lips.preprocess.video import read_video  # noqa: E402
from scribelake_lips.stress.damage import BY_NAME, CONDITIONS, apply_condition, clean_geometry, write_video  # noqa: E402
from scribelake_lips.stress.metrics import default_clips, grid_clips, manifest_clips  # noqa: E402

OUT = LIPS / "data" / "stress"


def preview_tile(frame: np.ndarray, box: np.ndarray, label: str, size: int = 128) -> np.ndarray:
    """A square cut around the mouth box (3x the mouth width), resized to `size`."""
    h, w = frame.shape[:2]
    if not np.all(np.isfinite(box)):
        tile = np.zeros((size, size, 3), np.uint8)
    else:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        half = max(8.0, 1.5 * (box[2] - box[0]))
        x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
        y0, y1 = int(max(0, cy - half)), int(min(h, cy + half))
        tile = cv2.resize(frame[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_NEAREST)
    tile = tile.copy()
    cv2.putText(tile, label[:18], (2, size - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 0), 1, cv2.LINE_AA)
    return tile


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--conditions", default="")
    ap.add_argument("--grid-dir", type=Path, action="append", default=[])
    ap.add_argument("--manifest", type=Path, action="append", default=[])
    ap.add_argument("--clips", type=int, default=0, help="only the first N clips (0 = all)")
    ap.add_argument("--datasets", default="", help="keep only these datasets (comma list, e.g. nasa)")
    ap.add_argument("--save-video", action="store_true")
    args = ap.parse_args()

    conds = [BY_NAME[n] for n in args.conditions.split(",")] if args.conditions else list(CONDITIONS)
    if args.grid_dir or args.manifest:
        clips = [c for d in args.grid_dir for c in grid_clips(d)]
        clips += [c for m in args.manifest for c in manifest_clips(m, OUT / "work")]
    else:
        clips = default_clips(OUT / "work")
    if args.datasets:
        clips = [c for c in clips if c.dataset in set(args.datasets.split(","))]
    if args.clips:
        clips = clips[:args.clips]

    for clip in clips:
        frames = list(read_video(clip.path).frames)
        geom = clean_geometry(frames)
        mid = len(frames) // 2
        tiles = []
        for cond in conds:
            got = apply_condition(frames, geom, cond, clip.clip_id)
            if got is None:
                tiles.append(preview_tile(np.zeros_like(frames[0]), np.full(4, np.nan), cond.name + " (skip)"))
                continue
            out, g, labels = got
            p = OUT / "labels" / clip.clip_id / f"{cond.name}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(labels), encoding="utf-8")
            # Show the middle of the occlusion window for the window conditions.
            k = mid
            tiles.append(preview_tile(out[k], g.box[k], cond.name))
            if args.save_video:
                v = OUT / "videos" / clip.clip_id / f"{cond.name}.mkv"
                v.parent.mkdir(parents=True, exist_ok=True)
                write_video(out, v)
        cols = 8
        rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
        rows[-1] += [np.zeros_like(tiles[0])] * (cols - len(rows[-1]))
        sheet = np.vstack([np.hstack(r) for r in rows])
        sp = OUT / "previews" / f"{clip.clip_id.replace('/', '__')}.png"
        sp.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sp), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print(f"{clip.clip_id}: clean eye {geom.median_eye:.1f} px, mouth {geom.median_width:.1f} px -> {sp}")


if __name__ == "__main__":
    main()
