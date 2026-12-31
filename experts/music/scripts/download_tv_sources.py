"""Download the recordings for the TV-like validation set into data/tv_sources (4.5 GB).

    .venv/Scripts/python scripts/download_tv_sources.py

What they are, who made them and what we use them for: src/scribelake_music/train/tvlike.py.

  notsofar   100 meetings of the test part, one microphone of each
  ami        the 18 official validation meetings: headsets and room microphone
  dipco      10 dinner parties
  voxpopuli  up to 8 speakers in each of 16 languages

Everybody gets the same files, because we ask for fixed versions. A file gets its final
name only when it is complete, and files that are there are skipped. So after an
interruption, just run it again.
"""

import argparse
import csv
import http.client
import io
import json
import shutil
import ssl
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from scribelake_music.train.tvlike import AMI_MEETINGS, DIPCO, choose_notsofar

HF = "https://huggingface.co/{api}datasets/{name}/{kind}/{version}/{path}"
NOTSOFAR = {"name": "microsoft/NOTSOFAR", "version": "ba8fd0f034ce185fe4d24f47e53b4b8194795f07"}
NOTSOFAR_PATH = "benchmark-datasets/eval_set/240825.1_eval_full_with_GT/MTG"
DIPCO_COPY = {"name": "huckiyang/DiPCo", "version": "e2b29d3d0d88692c744feb15e290f7316b68014e"}
DIPCO_DEV = ("S02", "S04", "S05", "S09", "S10")
# The last version with plain archives. Later ones are parquet files, which need another package.
VOXPOPULI = {"name": "facebook/voxpopuli", "version": "719aaef8225945c0d80b277de6c79aa42ab053d5"}
LANGUAGES = "cs de en es et fi fr hr hu it lt nl pl ro sk sl".split()
AMI = "https://groups.inf.ed.ac.uk/ami/"
DEST = Path(__file__).resolve().parents[1] / "data" / "tv_sources"
# Only trouble with the network is worth another try. A full disk or a bad file name is not.
NETWORK = (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, ssl.SSLError,
           EOFError, tarfile.TarError)


def link(where: dict, path: str) -> str:
    return HF.format(api="", kind="resolve", path=path, **where)


def ask(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=60)


def again(work, *args, tries: int = 15):
    """Call work(*args); after a network error wait a little and try again."""
    for i in range(tries):
        try:
            return work(*args)
        except NETWORK as e:
            if i == tries - 1 or getattr(e, "code", 0) in (401, 403, 404):  # asking again would not help
                raise
            print(f"  {e}; trying again ({i + 1}/{tries})", flush=True)
            time.sleep(min(30, 5 * (i + 1)))


def _get(url: str, path: Path) -> None:
    part = path.with_name(path.name + ".part")
    with ask(url) as r, open(part, "wb") as f:
        size = int(r.headers["Content-Length"])
        shutil.copyfileobj(r, f, 1 << 20)
    if part.stat().st_size != size:
        raise ConnectionError(f"{path.name}: the connection broke off")
    part.replace(path)


def get(url: str, path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        again(_get, url, path)
        if path.suffix == ".wav":
            print(f"{'/'.join(path.parts[-3:])}: {path.stat().st_size / 1e6:.0f} MB", flush=True)


def get_ami(folder: Path) -> None:
    """One file after the other: this server refuses to send several at once."""
    archive = folder / "ami_public_manual_1.6.2.zip"
    get(f"{AMI}AMICorpusAnnotations/{archive.name}", archive)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name == "corpusResources/meetings.xml" or name.startswith(tuple(f"words/{m}." for m in AMI_MEETINGS)):
                z.extract(name, folder)
    for meeting in AMI_MEETINGS:
        for mic in ("Mix-Headset", "Array1-01"):
            get(f"{AMI}AMICorpusMirror/amicorpus/{meeting}/audio/{meeting}.{mic}.wav", folder / f"{meeting}.{mic}.wav")


def _get_speeches(language: str, folder: Path, wanted: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with ask(link(VOXPOPULI, f"data/{language}/asr_dev.tsv")) as r:
        table = r.read()
    rows = csv.DictReader(io.StringIO(table.decode("utf-8"), newline=""), delimiter="\t", quoting=csv.QUOTE_NONE)
    who, heard = {row["id"]: row["speaker_id"] for row in rows}, set()
    with ask(link(VOXPOPULI, f"data/{language}/dev/dev_part_0.tar.gz")) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
        for member in tar:
            name = Path(member.name).stem
            speaker = who.get(name, "None")
            if not member.isfile() or speaker == "None" or speaker in heard:
                continue
            data = tar.extractfile(member).read()
            if sf.info(io.BytesIO(data)).duration < 10:
                continue
            # The names hold a time of day, and Windows allows no ":" in a file name.
            (folder / f"{len(heard):02d}_{name.replace(':', '-')}.wav").write_bytes(data)
            heard.add(speaker)
            if len(heard) == wanted:
                break
    (folder / "asr_dev.tsv").write_bytes(table)  # last, as the sign that the folder is complete
    print(f"voxpopuli {language}: {len(heard)} speakers", flush=True)


def get_speeches(language: str, folder: Path, wanted: int) -> None:
    """The first long speech of each speaker, until there are enough of them.

    The archive is shuffled, so its first 20 MB hold many speakers. We stop reading there.
    """
    if not (folder / "asr_dev.tsv").exists():
        again(_get_speeches, language, folder, wanted)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=DEST)
    ap.add_argument("--per-source", type=int, default=100, help="as in tvlike.py: how many meetings of NOTSOFAR")
    ap.add_argument("--seed", type=int, default=0, help="as in tvlike.py")
    a = ap.parse_args()
    with ThreadPoolExecutor(7) as pool:
        jobs = [pool.submit(get_ami, a.dest / "ami")]
        jobs += [pool.submit(get_speeches, x, a.dest / "voxpopuli" / x, 8) for x in LANGUAGES]
        for session, (_, mics) in DIPCO.items():
            part = "dev" if session in DIPCO_DEV else "eval"
            for path, name in [(f"transcriptions/{part}/{session}.json", f"{session}.json"),
                               *((f"audio/{part}/{session}_{m}.wav", f"{session}_{m}.wav") for m in mics)]:
                jobs.append(pool.submit(get, link(DIPCO_COPY, path), a.dest / "dipco" / name))

        # Which meetings and microphones we need depends on the rooms, so their notes come first.
        with again(ask, HF.format(api="api/", kind="tree", path=NOTSOFAR_PATH, **NOTSOFAR)) as r:
            meetings = [x["path"].split("/")[-1] for x in json.load(r) if x["type"] == "directory"]
        notes = [pool.submit(get, link(NOTSOFAR, f"{NOTSOFAR_PATH}/{m}/{x}"), a.dest / "notsofar" / m / x)
                 for m in meetings for x in ("gt_meeting_metadata.json", "gt_transcription.json", "devices.json")]
        for job in notes:
            job.result()
        jobs += [pool.submit(get, link(NOTSOFAR, f"{NOTSOFAR_PATH}/{m}/{x}"), a.dest / "notsofar" / m / x)
                 for m, x in choose_notsofar(a.dest, a.per_source, a.seed)]
        for job in jobs:
            job.result()
    print(f"done -> {a.dest}")


if __name__ == "__main__":
    main()
