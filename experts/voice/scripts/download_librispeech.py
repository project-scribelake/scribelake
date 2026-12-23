"""Download and extract LibriSpeech subsets into data/librispeech.

    python scripts/download_librispeech.py dev-clean
    python scripts/download_librispeech.py train-clean-100 train-clean-360

Files come from https://www.openslr.org/resources/12/<subset>.tar.gz. Before
downloading we ask the server for the size (HEAD request) and afterwards check
the file has exactly that size, so a cut-off download is caught. The server is
sometimes busy (HTTP 503), so we retry a few times. Partial downloads resume.
Result: data/librispeech/LibriSpeech/<subset>/<speaker>/<chapter>/...
"""

import argparse
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

BASE = "https://www.openslr.org/resources/12/"
KNOWN = ["dev-clean", "dev-other", "test-clean", "test-other",
         "train-clean-100", "train-clean-360", "train-other-500"]
DEST = Path(__file__).resolve().parents[1] / "data" / "librispeech"


def remote_size(url: str, tries: int = 8) -> int:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as r:
                return int(r.headers["Content-Length"])
        except Exception as e:  # 503 etc.
            print(f"  HEAD failed ({e}); retry {i + 1}/{tries}")
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"could not get size of {url}")


def download(url: str, path: Path, size: int) -> None:
    part = path.with_suffix(path.suffix + ".part")
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                got, last = have if r.status == 206 else 0, time.time()
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    got += len(chunk)
                    if time.time() - last > 5:
                        print(f"  {got / 1e6:.0f} / {size / 1e6:.0f} MB ({100 * got / size:.0f}%)", flush=True)
                        last = time.time()
        except Exception as e:
            print(f"  download interrupted ({e}); retrying in 10 s")
            time.sleep(10)
    part.rename(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subsets", nargs="+", choices=KNOWN)
    ap.add_argument("--keep-archive", action="store_true")
    a = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    for name in a.subsets:
        if (DEST / "LibriSpeech" / name).is_dir():
            print(f"{name}: already extracted, skipping")
            continue
        url = f"{BASE}{name}.tar.gz"
        size = remote_size(url)
        print(f"{name}: {size / 1e6:.0f} MB at {url}")
        archive = DEST / f"{name}.tar.gz"
        if not (archive.exists() and archive.stat().st_size == size):
            download(url, archive, size)
        if archive.stat().st_size != size:
            sys.exit(f"size check failed for {archive}")
        print(f"{name}: size OK, extracting ...")
        with tarfile.open(archive) as tar:
            tar.extractall(DEST, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        if not a.keep_archive:
            archive.unlink()
        print(f"{name}: done -> {DEST / 'LibriSpeech' / name}")


if __name__ == "__main__":
    main()
