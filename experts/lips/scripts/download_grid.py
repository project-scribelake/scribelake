"""Download a FEW GRID corpus videos and their word timings into data/grid/.

Run:  .venv/Scripts/python scripts/download_grid.py [--speaker s14] [--count 10]

GRID (Cooke, Barker, Cunningham, Shao, 2006) is a small, clean lab dataset:
34 speakers, each says 1000 short fixed-grammar sentences like
"bin blue at f two now", filmed face-on at 25 frames per second.
We use it only as a quick pipeline check (does the whole chain run and give
sensible words?), not as the real score.

Official record: https://zenodo.org/records/3625687   licence CC BY 4.0.
The videos come only as one big zip per speaker (about 350-490 MB, and
Zenodo does not allow downloading just part of a file). So we:
  1. download ONE speaker's zip (default s14, the smallest, 355 MB) to a .part file,
  2. check its MD5 against the record,
  3. copy out the first `count` videos (sorted by name),
  4. delete the zip.
We also download alignments.zip (20 MB, the word timings for every video),
keep only the .align files of the videos we kept, and delete the zip.

Output:
  data/grid/<speaker>/<id>.mpg      the videos
  data/grid/<speaker>/<id>.align    word timings: "start end word" per line,
                                    times in 1/1000 of a GRID "frame unit"
                                    (25 fps video -> 1000 units per frame);
                                    "sil" / "sp" mean silence / short pause
  data/grid/<speaker>/sentences.txt "<id> <true sentence>" (align words without sil/sp)
  data/grid/READY                   empty marker when all is done
A speaker folder that already has its sentences.txt is skipped.
"""

import argparse
import hashlib
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RECORD_API = "https://zenodo.org/api/records/3625687"
OUT = Path(__file__).resolve().parents[1] / "data" / "grid"


def record_files() -> dict:
    """name -> (download url, md5) for every file in the Zenodo record."""
    with urllib.request.urlopen(RECORD_API) as resp:
        record = json.load(resp)
    return {f["key"]: (f["links"]["self"], f["checksum"].split(":", 1)[1]) for f in record["files"]}


def download(url: str, md5: str, dest: Path, tries: int = 4) -> Path:
    """Stream url to dest (via a .part file) and check the MD5.

    Zenodo sometimes answers "504 Gateway Time-out" for big files; then we
    wait a little and try again (up to `tries` times).
    """
    # A zip fetched earlier (e.g. by hand with `curl -C -`, which can resume
    # a dropped connection) is reused if its MD5 matches the record.
    if dest.exists() and _md5(dest) == md5:
        print(f"reuse {dest.name} (already here, MD5 ok)")
        return dest
    for attempt in range(1, tries + 1):
        try:
            return _download_once(url, md5, dest)
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.IncompleteRead) as exc:
            if attempt == tries:
                raise
            print(f"  attempt {attempt} failed ({exc}); retrying in {20 * attempt} s")
            time.sleep(20 * attempt)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _download_once(url: str, md5: str, dest: Path) -> Path:
    part = dest.with_name(dest.name + ".part")
    print(f"downloading {dest.name} ...")
    h = hashlib.md5()
    with urllib.request.urlopen(url, timeout=120) as resp, open(part, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    if h.hexdigest() != md5:
        part.unlink()
        sys.exit(f"checksum mismatch for {dest.name}: got {h.hexdigest()}, expected {md5}")
    part.replace(dest)
    return dest


def sentence(align_text: str) -> str:
    """The spoken words of a .align file, without the silence markers."""
    words = [line.split()[2] for line in align_text.splitlines() if len(line.split()) == 3]
    return " ".join(w for w in words if w not in ("sil", "sp"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", default="s14")
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()

    out = OUT / args.speaker
    if (out / "sentences.txt").exists():
        print(f"skip {args.speaker} (already here)")
        (OUT / "READY").touch()
        return
    out.mkdir(parents=True, exist_ok=True)
    files = record_files()

    # 1-4: videos
    zip_path = download(*files[f"{args.speaker}.zip"], OUT / f"{args.speaker}.zip")
    with zipfile.ZipFile(zip_path) as z:
        videos = sorted(n for n in z.namelist() if n.lower().endswith(".mpg"))[: args.count]
        for name in videos:
            (out / Path(name).name).write_bytes(z.read(name))
    zip_path.unlink()
    ids = [Path(n).stem for n in videos]
    print(f"kept {len(ids)} videos: {' '.join(ids)}")

    # word timings
    zip_path = download(*files["alignments.zip"], OUT / "alignments.zip")
    lines = []
    with zipfile.ZipFile(zip_path) as z:
        aligns = {Path(n).stem: n for n in z.namelist() if f"/{args.speaker}/" in f"/{n}" and n.endswith(".align")}
        for vid in ids:
            text = z.read(aligns[vid]).decode("utf-8")
            (out / f"{vid}.align").write_text(text, encoding="utf-8")
            lines.append(f"{vid} {sentence(text)}")
    zip_path.unlink()
    (out / "sentences.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    (OUT / "READY").touch()
    print("grid ready")


if __name__ == "__main__":
    main()
