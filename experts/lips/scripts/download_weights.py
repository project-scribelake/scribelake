"""Download the original Auto-AVSR lip-reading weights into data/weights/.

Run:  .venv/Scripts/python scripts/download_weights.py
(needs the "reference" extra for gdown:  pip install -e .[dev,reference])

File (Auto-AVSR model zoo, https://github.com/mpc001/auto_avsr#model-zoo):
  vsr_trlrs2lrs3vox2avsp_base.pth   visual-only, trained on LRS2 + LRS3 +
                                    VoxCeleb2 + AVSpeech (3291 h),
                                    WER 20.3 % on LRS3, about 250 M weights.

The authors host it on Google Drive, so we use `gdown` to fetch it.
The README gives only the first 5 letters of the MD5 checksum ("49f77"),
so we check that the full MD5 we compute starts with them.

The tokenizer (SentencePiece "unigram5000") and the mean face file are not
downloaded here: they are small and live inside the reference code
(data/reference/auto_avsr), and our package keeps its own copies.

A file that is already there is skipped. The download goes to a ".part" file
first and is renamed only when it is complete and the checksum matches, so a
broken download never looks finished. At the end we write:
  data/weights/KEYS.txt   every weight name with its shape, and the total count
  data/weights/READY      empty marker: "the weights are here and checked"
"""

import hashlib
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "weights"
NAME = "vsr_trlrs2lrs3vox2avsp_base.pth"
DRIVE_ID = "1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_"
MD5_PREFIX = "49f77"


def md5(path: Path) -> str:
    """The MD5 checksum of a file, read in 1 MB pieces."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download() -> Path:
    dest = OUT / NAME
    if dest.exists():
        print(f"skip {NAME} ({dest.stat().st_size / 1e6:.1f} MB, already here)")
        return dest
    import gdown

    part = dest.with_name(dest.name + ".part")
    print(f"downloading {NAME} from Google Drive ...")
    got = gdown.download(id=DRIVE_ID, output=str(part), quiet=False)
    if got is None or not part.exists():
        sys.exit(
            "Google Drive refused the download (often a daily quota limit).\n"
            f"Try again later, or open https://drive.google.com/file/d/{DRIVE_ID}/view\n"
            f"in a browser and save the file as {dest}"
        )
    digest = md5(part)
    if not digest.startswith(MD5_PREFIX):
        sys.exit(f"checksum mismatch: MD5 {digest} does not start with {MD5_PREFIX}")
    part.replace(dest)
    print(f"saved {dest} ({dest.stat().st_size / 1e6:.1f} MB, MD5 {digest})")
    return dest


def write_keys(path: Path) -> None:
    """List every weight name and shape, so our rebuild can match them one by one."""
    import torch

    # weights_only=True: load plain tensors only, never run code from the file.
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    total = 0
    lines = []
    for name, tensor in state.items():
        total += tensor.numel()
        lines.append(f"{name}\t{tuple(tensor.shape)}\t{tensor.dtype}")
    header = [
        f"file: {path.name}",
        f"MD5: {md5(path)}",
        f"size: {path.stat().st_size} bytes",
        f"tensors: {len(state)}",
        f"total numbers (params + buffers): {total}",
        "",
    ]
    (OUT / "KEYS.txt").write_text("\n".join(header + lines) + "\n", encoding="utf-8")
    print(f"wrote KEYS.txt: {len(state)} tensors, {total:,} numbers")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = download()
    write_keys(path)
    (OUT / "READY").touch()
    print("weights ready")


if __name__ == "__main__":
    main()
