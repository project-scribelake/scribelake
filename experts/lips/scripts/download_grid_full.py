"""Download GRID (and optionally Lombard GRID) for lips TRAINING.

GRID: 34 talkers x 1000 sentences, CC BY 4.0
  https://spandh.dcs.shef.ac.uk/gridcorpus/   (same corpus as Zenodo record 3625687)
  Quality "high" = Sheffield mpg_6000 (720x576, part1 + part2 tars, ~2.24 GB per talker,
  the same quality as our test clips). Quality "normal" = mpg_vcd (360x288, ~0.42 GB
  per talker; the Zenodo zips are this size).
  Talker s21 has no video (stated on the Sheffield page).

TEST TALKERS ARE NEVER DOWNLOADED FOR TRAINING: s1 s2 s3 s4 s5 s14 s20 s22 s23 are used
in our stress test (data/grid/). The script refuses them.

Lombard GRID (--lombard): 54 talkers, 5,400 utterances, front + side view, CC BY 4.0,
  Zenodo record 3736464 (front 837 MB, side 993 MB, alignment 2.5 MB; MD5 checked).
  Its sentences are not used by GRID; its talkers are different people.

Output layout (same as data/grid/s14): data/grid_train/s<N>/<id>.mpg + <id>.align
Run:
  .venv/Scripts/python scripts/download_grid_full.py --talkers all --quality high --max-kbps 4000
  .venv/Scripts/python scripts/download_grid_full.py --talkers s6,s7 --quality normal
  .venv/Scripts/python scripts/download_grid_full.py --lombard
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _dl import USER_AGENT, download  # noqa: E402

SHEFFIELD = "https://spandh.dcs.shef.ac.uk/gridcorpus"
LOMBARD_API = "https://zenodo.org/api/records/3736464"
TEST_TALKERS = {"s1", "s2", "s3", "s4", "s5", "s14", "s20", "s22", "s23"}
NO_VIDEO = {"s21"}
ALL = [f"s{i}" for i in range(1, 35)]
TRAIN_TALKERS = [t for t in ALL if t not in TEST_TALKERS | NO_VIDEO]   # 24 talkers


def _extract(archive: Path, out: Path, suffixes: tuple[str, ...]) -> int:
    """Extract members with the given suffixes, flattened into out/ (safe: names only)."""
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.endswith(suffixes):
                    (out / Path(name).name).write_bytes(z.read(name))
                    n += 1
    else:
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                if m.isfile() and m.name.endswith(suffixes):
                    f = t.extractfile(m)
                    (out / Path(m.name).name).write_bytes(f.read())
                    n += 1
    return n


def grid_talker(talker: str, root: Path, quality: str, max_kbps: float, keep: bool) -> None:
    if talker in TEST_TALKERS:
        raise SystemExit(f"{talker} is a TEST talker (stress test); refusing to use it for training")
    if talker in NO_VIDEO:
        print(f"{talker}: no video exists, skipped")
        return
    dl = root / "_downloads" / talker
    out = root / talker
    files = ([f"{talker}.mpg_6000.part1.tar", f"{talker}.mpg_6000.part2.tar"] if quality == "high"
             else [f"{talker}.mpg_vcd.zip"])
    for name in files:
        arc = download(f"{SHEFFIELD}/{talker}/video/{name}", dl / name, max_kbps=max_kbps)
        print(f"  {talker}: {_extract(arc, out, ('.mpg',))} videos from {name}")
        if not keep:
            arc.unlink()
    arc = download(f"{SHEFFIELD}/{talker}/align/{talker}.tar", dl / f"{talker}_align.tar")
    print(f"  {talker}: {_extract(arc, out, ('.align',))} align files")
    (out / "SOURCE.txt").write_text(
        f"GRID talker {talker}, quality {quality}, from {SHEFFIELD}/{talker}/ "
        f"(CC BY 4.0; Zenodo record 3625687). TRAINING talker (not in the stress test).\n",
        encoding="utf-8")


def lombard(root: Path, max_kbps: float, keep: bool, views: list[str]) -> None:
    req = urllib.request.Request(LOMBARD_API, headers={"User-Agent": USER_AGENT})
    rec = json.load(urllib.request.urlopen(req, timeout=60))
    files = {f["key"]: f for f in rec["files"]}
    out = root / "lombard"
    for key in ["lombardgrid_alignment.zip"] + [f"lombardgrid_{v}.zip" for v in views]:
        f = files[key]
        arc = download(f["links"]["self"], out / "_downloads" / key, size=f["size"],
                       md5=f["checksum"].split(":", 1)[1], max_kbps=max_kbps)
        with zipfile.ZipFile(arc) as z:   # keep the zip's own folders (front/side share names)
            for name in z.namelist():
                target = (out / name).resolve()
                if out.resolve() not in target.parents:
                    raise SystemExit(f"unsafe path in zip: {name}")
            z.extractall(out)
        if not keep:
            arc.unlink()
    (out / "SOURCE.txt").write_text(
        "Lombard GRID (Alghamdi et al. 2018), Zenodo record 3736464, CC BY 4.0. "
        "54 talkers, front + side view. Training/pose source.\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--talkers", default="", help="'all' (the 24 training talkers) or a comma list")
    ap.add_argument("--quality", choices=["high", "normal"], default="high")
    ap.add_argument("--root", type=Path, default=Path("data/grid_train"))
    ap.add_argument("--max-kbps", type=float, default=0.0, help="bandwidth cap in KB/s (0 = none)")
    ap.add_argument("--keep-archives", action="store_true")
    ap.add_argument("--lombard", action="store_true")
    ap.add_argument("--lombard-views", default="front,side")
    a = ap.parse_args()
    talkers = TRAIN_TALKERS if a.talkers == "all" else [t for t in a.talkers.split(",") if t]
    for t in talkers:
        grid_talker(t, a.root, a.quality, a.max_kbps, a.keep_archives)
    if a.lombard:
        lombard(a.root, a.max_kbps, a.keep_archives, a.lombard_views.split(","))
    if not talkers and not a.lombard:
        ap.print_help()


if __name__ == "__main__":
    main()
