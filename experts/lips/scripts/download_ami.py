"""Download AMI Meeting Corpus video + manual annotations for lips TRAINING.

Licence: CC BY 4.0 ("The AMI corpus and its annotations are released under the Creative
Commons Attribution 4.0 license", groups.inf.ed.ac.uk/ami/corpus/license.shtml).
The AMI site asks: "please be considerate and limit your bandwidth. Otherwise, you risk
crashing the server and getting blacklisted."  So this script caps bandwidth by default
(--max-kbps 2000) and downloads one file at a time.

Files (AMI naming "<meeting id>.<media type>.<extension>"):
  video  https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/<m>/video/<m>.<cam>.avi
         low-size DivX 350x280 (~400 MB per meeting for all cameras, per the AMI page);
         --hires adds "_orig" ("full-resolution videos ... with _orig at the end of the
         filename", 720x576).
  annotations  https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip
         (22 MB; words/<m>.<agent>.words.xml with start/end times per word;
         corpusResources/meetings.xml maps agent A-D -> close-up camera per meeting).
Cameras: Closeup1-4 = one participant each (the face cameras we want). Room views are
probed with --room (names tried: see ROOM_CAMS; unknown names are skipped on 404).

Meeting split = AMI's official "scenario-only" partition (datasets.shtml):
  train (SA) ES2002 ES2005 ES2006 ES2007 ES2008 ES2009 ES2010 ES2012 ES2013 ES2015 ES2016
             IS1000 IS1001 IS1002(no a) IS1003 IS1004 IS1005(no d) IS1006 IS1007
             TS3005 TS3008 TS3009 TS3010 TS3011 TS3012
  dev   (SB) ES2003 ES2011 IS1008 TS3004 TS3006
  test  (SC) ES2004 ES2014 IS1009 TS3003 TS3007
Each scenario session has its own 4 participants, so the split is by people too.

Run:
  .venv/Scripts/python scripts/download_ami.py --annotations
  .venv/Scripts/python scripts/download_ami.py --split train --limit 8      # 8 meetings
  .venv/Scripts/python scripts/download_ami.py --meetings ES2002a --room --hires
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _dl import download, head  # noqa: E402

BASE = "https://groups.inf.ed.ac.uk/ami"
VIDEO = BASE + "/AMICorpusMirror/amicorpus/{m}/video/{m}.{cam}.avi"
ANNOT = BASE + "/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
CLOSEUPS = ["Closeup1", "Closeup2", "Closeup3", "Closeup4"]
ROOM_CAMS = ["Corner", "L", "R", "Overhead", "C"]   # unverified names: probed, 404 = skipped

SA = "ES2002 ES2005 ES2006 ES2007 ES2008 ES2009 ES2010 ES2012 ES2013 ES2015 ES2016 " \
     "IS1000 IS1001 IS1002 IS1003 IS1004 IS1005 IS1006 IS1007 " \
     "TS3005 TS3008 TS3009 TS3010 TS3011 TS3012"
SB = "ES2003 ES2011 IS1008 TS3004 TS3006"
SC = "ES2004 ES2014 IS1009 TS3003 TS3007"
MISSING = {"IS1002a", "IS1005d"}


def meetings_of(sessions: str) -> list[str]:
    return [s + p for s in sessions.split() for p in "abcd" if s + p not in MISSING]


SPLITS = {"train": meetings_of(SA), "dev": meetings_of(SB), "test": meetings_of(SC)}


def split_of(meeting: str) -> str:
    for k, v in SPLITS.items():
        if meeting in v:
            return k
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/ami"))
    ap.add_argument("--annotations", action="store_true")
    ap.add_argument("--split", choices=["train", "dev", "test"], default=None)
    ap.add_argument("--meetings", default="", help="comma list of meeting ids, e.g. ES2002a")
    ap.add_argument("--limit", type=int, default=0, help="at most this many meetings")
    ap.add_argument("--room", action="store_true", help="also try room-view cameras")
    ap.add_argument("--hires", action="store_true", help="720x576 '_orig' files (much larger)")
    ap.add_argument("--max-kbps", type=float, default=2000.0, help="bandwidth cap KB/s (AMI asks)")
    a = ap.parse_args()

    if a.annotations:
        z = download(ANNOT, a.root / "ami_public_manual_1.6.2.zip", max_kbps=a.max_kbps)
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if ".." in Path(name).parts or Path(name).is_absolute():
                    raise SystemExit(f"unsafe path in zip: {name}")
            zf.extractall(a.root / "annotations")
        print("annotations in", a.root / "annotations")

    meetings = [m for m in a.meetings.split(",") if m] or (SPLITS[a.split] if a.split else [])
    if a.limit:
        meetings = meetings[: a.limit]
    cams = CLOSEUPS + (ROOM_CAMS if a.room else [])
    for m in meetings:
        for cam in cams:
            name = cam + ("_orig" if a.hires else "")
            url = VIDEO.format(m=m, cam=name)
            status, size = head(url)
            if status != 200:
                print(f"skip {m}.{name}.avi (HTTP {status})")
                continue
            download(url, a.root / "amicorpus" / m / "video" / f"{m}.{name}.avi",
                     size=size, max_kbps=a.max_kbps)
    (a.root / "SOURCE.txt").parent.mkdir(parents=True, exist_ok=True)
    (a.root / "SOURCE.txt").write_text(
        "AMI Meeting Corpus, https://groups.inf.ed.ac.uk/ami/ , CC BY 4.0. "
        "Attribution: Carletta et al., The AMI Meeting Corpus, 2005. Split: official "
        "scenario-only partition (train SA / dev SB / test SC).\n", encoding="utf-8")


if __name__ == "__main__":
    main()
