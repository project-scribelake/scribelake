"""Download and extract LibriSpeech subsets into data/librispeech.

    .venv/Scripts/python scripts/download_librispeech.py                 # the three we need
    .venv/Scripts/python scripts/download_librispeech.py dev-clean       # only one

Files come from https://www.openslr.org/resources/12/<subset>.tar.gz.
Result: data/librispeech/LibriSpeech/<subset>/<speaker>/<chapter>/*.flac and
data/librispeech/LibriSpeech/SPEAKERS.TXT.

How a broken run is kept from looking finished:
  * bytes go to "<archive>.part", which is renamed only at the exact size the
    server announced. Running again continues the .part file;
  * the archive is unpacked into a separate ".extracting" folder and moved to
    its final place only after the gzip checksum was checked. So a folder at the
    final place is always complete, and is skipped next time.

The functions here are also used by download_musan.py.
"""

import argparse
import gzip
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

BASE = "https://www.openslr.org/resources/12/"
KNOWN = ["train-clean-100", "dev-clean", "test-clean"]
DEST = Path(__file__).resolve().parents[1] / "data" / "librispeech"


def remote_size(url: str, tries: int = 8) -> int:
    """Ask the server for the file size. It is sometimes busy (503), so retry."""
    for i in range(tries):
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as r:
                return int(r.headers["Content-Length"])
        except Exception as e:
            print(f"  HEAD failed ({e}); retry {i + 1}/{tries}", flush=True)
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"could not get size of {url}")


def check_not_growing(part: Path, seconds: float = 5.0) -> None:
    """Stop if another program is still writing the .part file.

    Two writers on one file would mix their bytes and ruin hours of download.
    """
    if not part.exists():
        return
    before = part.stat().st_size
    time.sleep(seconds)
    if part.stat().st_size != before:
        sys.exit(f"{part} is still growing: another download is running, not touching it")


def download(url: str, path: Path, size: int, tries: int = 50) -> None:
    """Fetch `url` to `path`, continuing `path`.part if it is there."""
    if path.exists():
        if path.stat().st_size == size:
            return
        sys.exit(f"{path} has {path.stat().st_size} bytes, expected {size}; remove it and run again")
    part = path.with_name(path.name + ".part")
    check_not_growing(part)
    failures = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            sys.exit(f"{part} is larger than the remote file ({have} > {size}); remove it and run again")
        if have == size:
            break
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                # Without 206 the server sends the file from byte 0. Appending that
                # would corrupt the file, and restarting would throw work away.
                if have and r.status != 206:
                    raise OSError(f"server ignored the resume request (status {r.status})")
                last = time.time()
                with open(part, "ab") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        if time.time() - last > 5:
                            print(f"  {have / 1e6:.0f} / {size / 1e6:.0f} MB ({100 * have / size:.0f}%)", flush=True)
                            last = time.time()
        except OSError as e:
            failures += 1
            if failures >= tries:
                raise
            print(f"  download interrupted ({e}); retrying in 10 s", flush=True)
            time.sleep(10)
    part.replace(path)


def extract(archive: Path, staging: Path) -> None:
    """Unpack a .tar.gz into the empty folder `staging`.

    filter="data" refuses paths outside the folder, links to the outside and
    device files. Reading the gzip stream to its very end makes Python compare
    the checksum stored there, which also covers a .part file that some other
    program downloaded.
    """
    if staging.exists():
        shutil.rmtree(staging)  # left over from an interrupted run
    staging.mkdir(parents=True)
    with gzip.open(archive, "rb") as gz:
        with tarfile.open(fileobj=gz, mode="r|") as tar:
            tar.extractall(staging, filter="data")
        while gz.read(1 << 20):
            pass


def move(src: Path, dst: Path) -> None:
    """Rename, retrying: on Windows a virus scanner can hold a new folder briefly."""
    for i in range(10):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if i == 9:
                raise
            time.sleep(2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subsets", nargs="*", help=f"any of {KNOWN} (default: all)")
    ap.add_argument("--dest", type=Path, default=DEST)
    ap.add_argument("--keep-archive", action="store_true")
    a = ap.parse_args()
    if unknown := set(a.subsets) - set(KNOWN):
        ap.error(f"unknown subsets {sorted(unknown)}; choose from {KNOWN}")
    root = a.dest / "LibriSpeech"
    root.mkdir(parents=True, exist_ok=True)
    for name in a.subsets or KNOWN:
        if (root / name).is_dir():
            print(f"{name}: already extracted, skipping")
            continue
        url = f"{BASE}{name}.tar.gz"
        size = remote_size(url)
        print(f"{name}: {size / 1e6:.0f} MB at {url}", flush=True)
        archive = a.dest / f"{name}.tar.gz"
        download(url, archive, size)
        print(f"{name}: size OK, extracting ...", flush=True)
        staging = a.dest / f".extracting-{name}"
        extract(archive, staging)
        # Every archive repeats the text files (SPEAKERS.TXT and so on).
        for text in (staging / "LibriSpeech").glob("*.TXT"):
            text.replace(root / text.name)
        move(staging / "LibriSpeech" / name, root / name)
        shutil.rmtree(staging, ignore_errors=True)
        if not a.keep_archive:
            archive.unlink()
        print(f"{name}: done -> {root / name}", flush=True)


if __name__ == "__main__":
    main()
