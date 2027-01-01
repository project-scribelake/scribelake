"""Download a few Seamless Interaction shards (Meta) for lips TRAINING.

Source: https://huggingface.co/datasets/facebook/seamless-interaction  (licence CC-BY-NC 4.0,
non-commercial only; not gated on 2026-12-30). Whole dataset ~25.6 TB: only take a few shards.
Each shard is a WebDataset .tar with, per participant file: .mp4 (one person, 1080x1920
portrait, 30 fps), .wav, .json (key 'metadata:transcript' = utterances with word times and
scores) and .npz (other features, not needed).

Layout on the Hub: <label>/<split>/<batch:04d>/<archive:04d>.tar, label = improvised |
naturalistic, split = train | dev | test.  TRAIN ONLY ON split=train; dev/test stay held out.

Run:
  .venv/Scripts/python scripts/download_seamless.py --label naturalistic --split train --max-gb 20
  .venv/Scripts/python scripts/download_seamless.py --list --label improvised --split train
Then extract:  tar -xf <shard>.tar -C data/seamless/<shard_name>/   (or use --extract)
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _dl import USER_AGENT, download  # noqa: E402

REPO = "facebook/seamless-interaction"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
KEEP = (".mp4", ".json")   # video + transcript; .wav/.npz are not needed for lips


def _get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return json.load(urllib.request.urlopen(req, timeout=60))


def shards(label: str, split: str, batches: int) -> list[dict]:
    out = []
    for b in _get(f"{API}/{label}/{split}"):
        if b["type"] != "directory":
            continue
        out += [f for f in _get(f"{API}/{b['path']}") if f["path"].endswith(".tar")]
        if batches and len({f["path"].rsplit("/", 2)[-2] for f in out}) >= batches:
            break
    return out


def extract(tar_path: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            if m.isfile() and m.name.endswith(KEEP) and "/" not in m.name.strip("/"):
                (out / m.name).write_bytes(t.extractfile(m).read())
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=["improvised", "naturalistic"], default="naturalistic")
    ap.add_argument("--split", choices=["train", "dev", "test"], default="train")
    ap.add_argument("--max-gb", type=float, default=10.0, help="stop after about this many GB")
    ap.add_argument("--batches", type=int, default=1, help="how many batch folders to list")
    ap.add_argument("--root", type=Path, default=Path("data/seamless"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--extract", action="store_true", help="extract .mp4/.json and delete the tar")
    a = ap.parse_args()
    files = shards(a.label, a.split, a.batches)
    if a.list:
        for f in files:
            print(f["path"], f.get("size"))
        print(len(files), "shards,", round(sum(f.get("size", 0) for f in files) / 1e9, 1), "GB")
        return
    total = 0
    for f in files:
        if total / 1e9 >= a.max_gb:
            break
        dest = a.root / "_tars" / f["path"].replace("/", "_")
        download(f"{RESOLVE}/{f['path']}", dest, size=f.get("size"))
        total += f.get("size", 0)
        if a.extract:
            n = extract(dest, a.root / a.label / a.split / dest.stem)
            print(f"  extracted {n} files")
            dest.unlink()
    (a.root / "SOURCE.txt").write_text(
        f"Seamless Interaction (Meta), https://huggingface.co/datasets/{REPO}, CC-BY-NC 4.0 "
        "(non-commercial research only). Video copyright/consent per Meta's terms.\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
