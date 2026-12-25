"""Download the original PANNs CNN14 weights from Zenodo into data/weights/.

Run:  .venv/Scripts/python scripts/download_weights.py

Files (record 3987831, by the PANNs authors):
  Cnn14_mAP=0.431.pth                    clip-level tagger (main model, ~312 MB)
  Cnn14_DecisionLevelMax_mAP=0.385.pth   frame-level tagger (gives start/end times)

A file that is already there is skipped. Each download is written to a
".part" file first and renamed only when complete, so a broken download never
looks finished.

The files were saved in 2019 in PyTorch's OLD file format, which the safe
loader `torch.load(..., weights_only=True)` refuses to open. So after
downloading we convert each file once to the new format (same tensors, same
names). The conversion reads the old file with a strict reader that only
allows tensors, numbers and dicts, so no code hidden in the file can run.
When both files are converted, an empty READY marker file is written.
"""

import collections
import pickle
import sys
import types
import zipfile
import urllib.parse
import urllib.request
from pathlib import Path

RECORD = "https://zenodo.org/record/3987831/files/{}?download=1"
NAMES = ["Cnn14_mAP=0.431.pth", "Cnn14_DecisionLevelMax_mAP=0.385.pth"]
OUT = Path(__file__).resolve().parents[1] / "data" / "weights"


def download(name: str) -> Path:
    dest = OUT / name
    if dest.exists():
        print(f"skip {name} ({dest.stat().st_size / 1e6:.1f} MB, already here)")
        return dest
    url = RECORD.format(urllib.parse.quote(name))
    part = dest.with_name(dest.name + ".part")
    print(f"downloading {name} ...")
    with urllib.request.urlopen(url) as resp, open(part, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    if total and done != total:
        sys.exit(f"incomplete download of {name}: {done} of {total} bytes")
    part.replace(dest)
    print(f"saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


# The only things the old file is allowed to contain.
_ALLOWED = {
    ("collections", "OrderedDict"): collections.OrderedDict,
}


class _SafeUnpickler(pickle.Unpickler):
    """A pickle reader that refuses anything except tensors and plain containers."""

    def find_class(self, module, name):
        import torch
        import torch._utils

        if (module, name) in _ALLOWED:
            return _ALLOWED[(module, name)]
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_parameter"):
            return getattr(torch._utils, name)
        if module == "torch" and name.endswith("Storage"):
            return getattr(torch, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name} in checkpoint")


def _safe_load_old(path: Path):
    import torch

    safe = types.ModuleType("safe_pickle")
    safe.Unpickler = _SafeUnpickler
    safe.load = lambda f, **kw: _SafeUnpickler(f, **kw).load()
    safe.__name__ = "safe_pickle"
    return torch.load(str(path), map_location="cpu", weights_only=False, pickle_module=safe)


def convert(path: Path) -> None:
    """Re-save an old-format checkpoint in the new format, in place."""
    import torch

    if zipfile.is_zipfile(path):
        return
    ckpt = _safe_load_old(path)
    tmp = path.with_name(path.name + ".new")
    torch.save(ckpt, tmp)
    torch.load(str(tmp), map_location="cpu", weights_only=True)  # check it opens safely
    tmp.replace(path)
    print(f"converted {path.name} to the new safe format ({path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        convert(download(name))
    (OUT / "READY").touch()
    print("all weights ready")


if __name__ == "__main__":
    main()
