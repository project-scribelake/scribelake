"""Score our lip reader on the local GRID clips (speaker s14).

GRID sentences are short commands with a fixed grammar ("bin blue at e two
again"). Our model was never trained on GRID, so the WER is high; GRID is here
as a quick sanity check that the whole road (video -> text -> score) works and
that our rebuild says exactly what the original code said.

    result = evaluate_grid(Decoder())        # see scripts/eval_grid.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .common import LIPS, Decoder, provenance
from .wer import Normaliser, score_pair, summarise

GRID_DIR = LIPS / "data" / "grid" / "s14"
REFERENCE_DIR = LIPS / "data" / "reference_outputs"

# Fixed before looking at any result: the main score uses the plain normaliser
# (lower case, no punctuation, digits kept). The digits->words variant is
# reported next to it, never instead of it.
MAIN_NORMALISER = Normaliser(digits_to_words=False)
ALT_NORMALISER = Normaliser(digits_to_words=True)


def read_sentences(grid_dir: Path = GRID_DIR) -> dict[str, str]:
    """sentences.txt lines "<clip id> <true sentence>" -> {id: sentence}."""
    lines = (grid_dir / "sentences.txt").read_text(encoding="utf-8").splitlines()
    return dict(line.split(" ", 1) for line in lines if line.strip())


def reference_texts(ref_dir: Path = REFERENCE_DIR) -> dict[str, str]:
    """What the ORIGINAL Auto-AVSR code said for each clip it was run on."""
    if not ref_dir.exists():
        return {}
    out = {}
    for p in sorted(ref_dir.glob("*.json")):
        if p.name == "summary.json":
            continue
        info = json.loads(p.read_text(encoding="utf-8"))
        out[info["video_id"]] = info["text"]
    return out


def evaluate_grid(decoder: Decoder, grid_dir: Path = GRID_DIR, ref_dir: Path = REFERENCE_DIR,
                  log=print) -> dict:
    """Run the decoder on every clip in grid_dir and score it. Returns the results dict."""
    truth = read_sentences(grid_dir)
    reference = reference_texts(ref_dir)
    clips = []
    t_all = time.perf_counter()
    for vid in sorted(truth):
        out = decoder(grid_dir / f"{vid}.mpg")
        main = score_pair(truth[vid], out["hyp"], MAIN_NORMALISER)
        alt = score_pair(truth[vid], out["hyp"], ALT_NORMALISER)
        clip = {"id": vid, "ref": truth[vid], "hyp": out["hyp"], **main,
                "digits_to_words": {k: alt[k] for k in ("hyp_norm", "errors", "sub", "del", "ins", "wer")},
                "n_frames": out["n_frames"], "frames_with_face": out["frames_with_face"],
                "cpu_s": out["timings_s"]}
        if vid in reference:
            clip["reference_text"] = reference[vid]
            clip["matches_reference"] = out["hyp"] == reference[vid]
        clips.append(clip)
        log(f"{vid}: {out['hyp']!r}  ({main['errors']}/{main['ref_words']} errors, "
            f"{out['timings_s'].get('total_s', 0):.1f} s)"
            + ("" if vid not in reference else ("  = reference" if clip["matches_reference"]
                                                 else f"  != reference {reference[vid]!r}")))
    alt_summary = summarise([{**c, **c["digits_to_words"]} for c in clips])
    checked = [c for c in clips if "matches_reference" in c]
    total_s = [c["cpu_s"].get("total_s", 0.0) for c in clips]
    return {
        "dataset": "GRID speaker s14, local clips (data/grid/s14)",
        "clips": len(clips),
        **summarise(clips),
        "normaliser": MAIN_NORMALISER.describe(),
        "with_digits_to_words": {**{k: alt_summary[k] for k in ("errors", "sub", "del", "ins", "wer", "wer_95")},
                                 "normaliser": ALT_NORMALISER.describe()},
        "reference_check": {"clips_checked": len(checked),
                            "clips_matching": sum(c["matches_reference"] for c in checked),
                            "rule": "our hyp text == text of the original Auto-AVSR code "
                                    "(data/reference_outputs/<id>.json)"},
        "decoding": decoder.settings(),
        "cpu_time_s": {"model_load": decoder.load_s, "all_clips": time.perf_counter() - t_all,
                       "per_clip_mean": sum(total_s) / len(total_s) if total_s else None,
                       "per_clip_min": min(total_s, default=None),
                       "per_clip_max": max(total_s, default=None)},
        "provenance": provenance(),
        "per_clip": clips,
    }
