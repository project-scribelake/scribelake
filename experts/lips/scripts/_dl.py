"""Small shared download helper for the training-data scripts (no third-party packages).

- resumes with HTTP Range when the server supports it (Sheffield, AMI, Hugging Face do;
  Zenodo ignores Range, so those files restart from zero on a retry)
- optional bandwidth cap (AMI asks downloaders to "limit your bandwidth")
- optional size and MD5 checks
- generic User-Agent, no personal details are ever sent
"""
from __future__ import annotations

import hashlib
import http.client
import time
import urllib.error
import urllib.request
from pathlib import Path

USER_AGENT = "Mozilla/5.0 (research-downloader)"
CHUNK = 1 << 20


def head(url: str, timeout: int = 60) -> tuple[int, int | None]:
    """(status, content-length or None). 404 -> (404, None)."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            n = r.headers.get("Content-Length")
            return r.status, int(n) if n else None
    except urllib.error.HTTPError as e:
        return e.code, None


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, size: int | None = None, md5: str | None = None,
             max_kbps: float = 0.0, tries: int = 5, timeout: int = 120) -> Path:
    """Download url to dest (resumable). Skips if dest already complete and checks pass."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if size is None:
        _, size = head(url)
    if dest.exists() and size is not None and dest.stat().st_size == size:
        if md5 is None or md5sum(dest) == md5:
            print(f"ok (already complete) {dest}")
            return dest
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            _once(url, part, size, max_kbps, timeout)
            if size is not None and part.stat().st_size != size:
                raise IOError(f"size {part.stat().st_size} != {size}")
            if md5 is not None and md5sum(part) != md5:
                part.unlink()
                raise IOError("md5 mismatch (file removed, will restart)")
            part.replace(dest)
            print(f"done {dest} ({dest.stat().st_size} bytes)")
            return dest
        except (urllib.error.URLError, ConnectionError, TimeoutError, IOError,
                http.client.IncompleteRead) as exc:
            print(f"  try {attempt}/{tries} failed: {exc}")
            time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"giving up on {url}")


def _once(url: str, part: Path, size: int | None, max_kbps: float, timeout: int) -> None:
    have = part.stat().st_size if part.exists() else 0
    if size is not None and have >= size:
        return
    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        mode = "ab" if (have and r.status == 206) else "wb"   # server ignored Range -> restart
        if mode == "wb":
            have = 0
        t0, got = time.time(), 0
        with open(part, mode) as f:
            while True:
                block = r.read(CHUNK)
                if not block:
                    break
                f.write(block)
                got += len(block)
                if max_kbps > 0:   # simple bandwidth cap
                    wait = got / (max_kbps * 1024) - (time.time() - t0)
                    if wait > 0:
                        time.sleep(wait)
