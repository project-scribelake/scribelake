"""Download and extract MUSAN (music, speech and noise, 11.1 GB) into data/musan.

    .venv/Scripts/python scripts/download_musan.py

Result: data/musan/musan/{music,speech,noise}/<source>/*.wav plus ANNOTATIONS
and LICENSE files.

If data/musan/musan.tar.gz.part is already there (for example from curl), this
script continues it from its last byte. If some other program is still writing
to it, the script stops without touching it. See download_librispeech.py for how
half-finished downloads and half-unpacked archives are kept from looking done.
Unpacking needs about 12 GB on top of the archive.
"""

import argparse
import shutil
import sys
from pathlib import Path

from download_librispeech import download, extract, move, remote_size

URL = "https://www.openslr.org/resources/17/musan.tar.gz"
SIZE = 11_086_114_085  # checked against the server, so a replaced file is noticed
DEST = Path(__file__).resolve().parents[1] / "data" / "musan"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=DEST)
    ap.add_argument("--keep-archive", action="store_true")
    a = ap.parse_args()
    final = a.dest / "musan"
    if final.is_dir():
        print(f"already extracted, skipping: {final}")
        return
    a.dest.mkdir(parents=True, exist_ok=True)
    archive = a.dest / "musan.tar.gz"
    if not (archive.exists() and archive.stat().st_size == SIZE):
        size = remote_size(URL)
        if size != SIZE:
            sys.exit(f"the server now offers {size} bytes, expected {SIZE}: the file changed, check it first")
        download(URL, archive, SIZE)
    print("size OK, extracting ...", flush=True)
    staging = a.dest / ".extracting"
    extract(archive, staging)
    move(staging / "musan", final)
    shutil.rmtree(staging, ignore_errors=True)
    if not a.keep_archive:
        archive.unlink()
    print(f"done -> {final}")


if __name__ == "__main__":
    main()
