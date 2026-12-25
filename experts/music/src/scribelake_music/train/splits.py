"""Decide which source file belongs to train, val or test, before any mixing.

A model can look good only because it has heard the same song or the same voice
before. So whole *groups* go to one split: all songs of an artist, all
recordings of a speaker.

Build and save:
    python -m scribelake_music.train.splits --out data/splits.json

What is in MUSAN, and the rules that follow from it
---------------------------------------------------
music/<source>/ANNOTATIONS   "file genres vocals(Y|N) artist [composer]"
    * Artist names have spelling variants (Kevin_MacLeod / Kevin_MacLoad), so
      names are normalised and near-identical ones are merged. Merging two
      artists by mistake is harmless, missing a merge is a leak.
    * A song without an annotation line is DROPPED: its artist could be one from
      the test set, and we would not know whether it has vocals.
    * An artist with more than 5% of all songs always goes to train. Kevin
      MacLeod alone has about a quarter of MUSAN music; he would otherwise fill
      a whole test set.
    * The val and test shares are filled separately from Western art music and
      from popular music, so both kinds are in every split.
speech/librivox/ANNOTATIONS  "file gender language", NO reader name
    * LibriSpeech is also made from LibriVox, so the reader may be one of our val
      or test voices. Unknown reader -> DROPPED. With the real MUSAN files that
      is all of speech/librivox. If a name follows the language it is compared
      with the val and test speaker names, and only non-matching readers stay.
speech/us-gov                no ANNOTATIONS file at all
    * Hearings and debates from US government archives, not read by LibriVox
      volunteers, so they cannot be the same recordings as LibriSpeech. KEPT, in
      train only, one group per file. The speakers are unknown, so a chance
      overlap of a person with a LibriSpeech reader cannot be fully excluded.
noise/                       grouped by file, except a few files that hold the
                             same recording (NOISE_TWINS), found by fingerprint

LibriSpeech: dev-clean -> val, test-clean -> test, train-clean-100 -> train. A
training speaker whose *name* equals a val or test speaker's name is dropped,
even if the ID differs.

Everything is sorted before the seeded shuffle, so the result does not depend on
the order in which the disk lists files.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TypedDict, Union

import numpy as np
import soundfile as sf

SPLITS = ("train", "val", "test")
KINDS = ("music", "speech", "noise")
SOURCE_RATE = 16000
LIBRISPEECH_SUBSETS = {"train": "train-clean-100", "val": "dev-clean", "test": "test-clean"}
EVAL_SHARE = 0.10  # of MUSAN, for val and for test each
BIG_ARTIST = 0.05  # artists with more than this share of the songs go to train
MAX_UNANNOTATED = 0.10  # more songs than this without a line = we misread the file

# Same artist under another name. Checked by hand in MUSAN's LICENSE files; plain
# spelling variants are found automatically by _merge_similar.
ARTIST_ALIASES = {"jpmounier": "mounier"}

# The same recording (0840 = 0671) or takes of the same sound under two names.
NOISE_TWINS = {"noise-free-sound-0840": "noise-free-sound-0671",
               "noise-free-sound-0043": "noise-free-sound-0037",
               "noise-free-sound-0602": "noise-free-sound-0601"}


class Source(TypedDict):
    """One audio file. Plain dict, so it can go to JSON and to worker processes."""

    path: str  # relative to the dataset root, with "/"
    root: str  # "musan" or "librispeech": which dataset root
    kind: str  # "music", "speech" or "noise"
    group: str  # artist / speaker / file: never shared between splits
    has_vocals: Optional[bool]  # music only, else None
    corpus: str  # for example "musan/fma" or "librispeech/dev-clean"
    name: Optional[str]  # normalised speaker name where known
    frames: int  # length in 16 kHz samples


def normalise_name(name: str) -> str:
    """'Kevin_MacLeod ' -> 'kevinmacleod': no case, accents, punctuation, spaces."""
    text = unicodedata.normalize("NFKD", name).casefold()
    return "".join(c for c in text if c.isalnum())


# --------------------------------------------------------------------------
# Reading the metadata
# --------------------------------------------------------------------------
def read_music_annotations(path: Path) -> Dict[str, Tuple[bool, str]]:
    """file name without .wav -> (has vocals, artist as written)."""
    out = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 4 or fields[2] not in ("Y", "N") or not normalise_name(fields[3]):
            raise ValueError(f"{path}:{number}: expected 'file genres Y|N artist', got {line!r}")
        entry = (fields[2] == "Y", fields[3])
        if out.setdefault(fields[0], entry) != entry:
            raise ValueError(f"{path}:{number}: {fields[0]} is listed twice with different values")
    return out


def read_speech_annotations(path: Path) -> Dict[str, Optional[str]]:
    """file name without .wav -> normalised reader name, or None if not given.

    The real file has only 'file gender language'. Anything after the language
    is taken as the reader's name.
    """
    out: Dict[str, Optional[str]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 3 or fields[1].lower() not in ("m", "f"):
            raise ValueError(f"{path}:{number}: expected 'file m|f language [reader]', got {line!r}")
        out[fields[0]] = normalise_name(" ".join(fields[3:])) or None
    return out


def read_speakers(path: Path) -> Dict[str, Tuple[str, str]]:
    """SPEAKERS.TXT -> {speaker id: (subset, name)}. Names may contain '|'."""
    out = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith(";"):
            continue
        fields = [f.strip() for f in line.split("|", 4)]
        if len(fields) != 5 or not fields[0].isdigit():
            raise ValueError(f"{path}:{number}: expected 'id | sex | subset | minutes | name', got {line!r}")
        out[fields[0]] = (fields[2], fields[4])
    return out


def _frames(path: Path) -> int:
    info = sf.info(str(path))
    if info.samplerate != SOURCE_RATE:
        raise ValueError(f"{path}: expected {SOURCE_RATE} Hz, got {info.samplerate}")
    return int(info.frames)


def _source(root: Path, file: Path, root_name: str, kind: str, group: str, corpus: str,
            has_vocals: Optional[bool] = None, name: Optional[str] = None) -> Source:
    return Source(path=file.relative_to(root).as_posix(), root=root_name, kind=kind, group=group,
                  has_vocals=has_vocals, corpus=corpus, name=name, frames=_frames(file))


def _wavs(folder: Path) -> List[Path]:
    files = sorted(folder.glob("*/*.wav"), key=lambda p: p.relative_to(folder).as_posix())
    if not files:
        raise FileNotFoundError(f"no .wav files under {folder}")
    return files


# --------------------------------------------------------------------------
# MUSAN
# --------------------------------------------------------------------------
def _merge_similar(names: List[str]) -> Dict[str, str]:
    """Map every normalised name to one name per artist (aliases, misspellings)."""
    merged: Dict[str, str] = {}
    for name in sorted(set(names)):
        name_or_alias = ARTIST_ALIASES.get(name, name)
        match = next((m for m in sorted(set(merged.values()))
                      if min(len(m), len(name_or_alias)) >= 8
                      and difflib.SequenceMatcher(None, m, name_or_alias, autojunk=False).ratio() >= 0.9),
                     name_or_alias)
        merged[name] = match
    return merged


def _musan_music(root: Path, info: dict) -> List[Source]:
    folder = root / "music"
    files = _wavs(folder)
    notes: Dict[Path, Dict[str, Tuple[bool, str]]] = {}
    for sub in sorted({f.parent for f in files}):
        notes[sub] = read_music_annotations(sub / "ANNOTATIONS")
    known = [f for f in files if f.stem in notes[f.parent]]
    dropped = [f.relative_to(root).as_posix() for f in files if f.stem not in notes[f.parent]]
    if len(dropped) > MAX_UNANNOTATED * len(files):
        raise ValueError(f"{len(dropped)} of {len(files)} songs have no ANNOTATIONS line, "
                         f"for example {dropped[:3]}: the annotation format is not what we expect")
    info["dropped_music_without_annotation"] = dropped
    artist = _merge_similar([normalise_name(notes[f.parent][f.stem][1]) for f in known])
    return [_source(root, f, "musan", "music", "artist:" + artist[normalise_name(notes[f.parent][f.stem][1])],
                    "musan/" + f.parent.name, has_vocals=notes[f.parent][f.stem][0]) for f in known]


def _musan_speech(root: Path, blocked: set, info: dict) -> List[Source]:
    out: List[Source] = []
    dropped = {"unknown_reader": [], "reader_in_val_or_test": []}
    notes: Dict[Path, Dict[str, Optional[str]]] = {}
    for f in _wavs(root / "speech"):
        if f.parent.name == "us-gov":
            out.append(_source(root, f, "musan", "speech", "us-gov:" + f.stem, "musan/us-gov"))
            continue
        # Every other folder is treated like LibriVox: no known name, no use.
        if f.parent not in notes:
            path = f.parent / "ANNOTATIONS"
            notes[f.parent] = read_speech_annotations(path) if path.is_file() else {}
        reader = notes[f.parent].get(f.stem)
        rel = f.relative_to(root).as_posix()
        if reader is None:
            dropped["unknown_reader"].append(rel)
        elif reader in blocked:
            dropped["reader_in_val_or_test"].append(rel)
        else:
            out.append(_source(root, f, "musan", "speech", "reader:" + reader,
                               "musan/" + f.parent.name, name=reader))
    info["dropped_musan_speech"] = dropped
    return out


def _split_music(sources: List[Source], rng: np.random.Generator) -> Dict[str, List[Source]]:
    """Whole artists to val and test until each holds about 10%, the rest to train."""
    by_artist = collections.defaultdict(list)
    for s in sources:
        by_artist[s["group"]].append(s)
    classical = ("musan/fma-western-art", "musan/hd-classical")
    strata = collections.defaultdict(list)
    out: Dict[str, List[Source]] = {k: [] for k in SPLITS}
    for artist in sorted(by_artist):
        songs = by_artist[artist]
        if len(by_artist) > 20 and len(songs) > BIG_ARTIST * len(sources):
            out["train"] += songs
        else:
            strata[sum(s["corpus"] in classical for s in songs) * 2 > len(songs)].append(artist)
    for is_classical in sorted(strata):
        artists = strata[is_classical]
        total = sum((s["corpus"] in classical) == is_classical for s in sources)
        room = {k: max(1, round(EVAL_SHARE * total)) for k in ("test", "val")}
        for i in rng.permutation(len(artists)):
            songs = by_artist[artists[i]]
            split = next((k for k in ("test", "val") if len(songs) <= room[k]), "train")
            if split != "train":
                room[split] -= len(songs)
            out[split] += songs
    return out


def _split_noise(sources: List[Source], rng: np.random.Generator) -> Dict[str, List[Source]]:
    n = max(1, round(EVAL_SHARE * len(sources)))
    groups = collections.defaultdict(list)
    for s in sources:
        groups[s["group"]].append(s)
    names = sorted(groups)
    out: Dict[str, List[Source]] = {k: [] for k in SPLITS}
    for i in rng.permutation(len(names)):
        files = groups[names[i]]
        out[next((k for k in ("test", "val") if len(out[k]) + len(files) <= n), "train")] += files
    return out


# --------------------------------------------------------------------------
# LibriSpeech
# --------------------------------------------------------------------------
def _librispeech(root: Path, info: dict) -> Dict[str, List[Source]]:
    speakers = read_speakers(root / "SPEAKERS.TXT")
    out: Dict[str, List[Source]] = {}
    for split, subset in LIBRISPEECH_SUBSETS.items():
        files = sorted((root / subset).glob("*/*/*.flac"), key=lambda p: p.relative_to(root).as_posix())
        if not files:
            raise FileNotFoundError(f"no .flac files under {root / subset}")
        out[split] = []
        for f in files:
            speaker = f.parent.parent.name
            if speaker not in speakers or speakers[speaker][0] != subset:
                raise ValueError(f"{f}: speaker {speaker} is not listed for {subset} in SPEAKERS.TXT")
            name = normalise_name(speakers[speaker][1])
            if not name:
                raise ValueError(f"speaker {speaker} has no usable name in SPEAKERS.TXT")
            out[split].append(_source(root, f, "librispeech", "speech", "speaker:" + speaker,
                                      "librispeech/" + subset, name=name))
    held_out = {s["name"] for k in ("val", "test") for s in out[k]}
    info["dropped_train_speakers_same_name"] = sorted(
        {s["group"] for s in out["train"] if s["name"] in held_out})
    out["train"] = [s for s in out["train"] if s["name"] not in held_out]
    return out


# --------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------
def _root(path: Path, inner: str, proof: str) -> Path:
    """Accept both data/musan and data/musan/musan."""
    path = Path(path)
    for candidate in (path, path / inner):
        if (candidate / proof).exists():
            return candidate.resolve()
    raise FileNotFoundError(f"{proof} not found in {path} or {path / inner}")


def build_splits(musan: Union[str, Path], librispeech: Union[str, Path], seed: int = 0) -> dict:
    """Return {"train"|"val"|"test": {"music"|"speech"|"noise": [Source]}} and more.

    Two extra top-level keys: "roots" (where the datasets are on this computer,
    not part of the hash) and "info" (seed and everything that was dropped).
    """
    musan = _root(Path(musan), "musan", "music")
    librispeech = _root(Path(librispeech), "LibriSpeech", "SPEAKERS.TXT")
    info: dict = {"seed": int(seed)}
    speech = _librispeech(librispeech, info)
    blocked = {s["name"] for k in ("val", "test") for s in speech[k]}
    speech["train"] += _musan_speech(musan, blocked, info)
    music = _split_music(_musan_music(musan, info), np.random.default_rng([int(seed), 1]))
    noise_files = [_source(musan, f, "musan", "noise", "file:" + NOISE_TWINS.get(f.stem, f.stem),
                           "musan/" + f.parent.name) for f in _wavs(musan / "noise")]
    noise = _split_noise(noise_files, np.random.default_rng([int(seed), 2]))
    splits: dict = {}
    for split in SPLITS:
        # Sorted by corpus and speaker: mix.py joins neighbouring utterances.
        splits[split] = {kind: sorted(part[split], key=lambda s: (s["corpus"], s["group"], s["path"]))
                         for kind, part in (("music", music), ("speech", speech), ("noise", noise))}
        for kind in KINDS:
            if not splits[split][kind]:
                raise ValueError(f"no {kind} left for {split}: too few groups to split")
    splits["roots"] = {"musan": musan.as_posix(), "librispeech": librispeech.as_posix()}
    splits["info"] = info
    check_disjoint(splits)
    return splits


def check_disjoint(splits: dict) -> None:
    """Raise ValueError if two splits share a file, an artist, a speaker or a name."""
    for what, key in (("file", lambda s: (s["root"], s["path"])),
                      ("group (artist, speaker or file)", lambda s: (s["kind"], s["group"])),
                      ("speaker name", lambda s: s["name"])):
        seen: Dict[object, str] = {}
        for split in SPLITS:
            for kind in KINDS:
                for source in splits[split][kind]:
                    value = key(source)
                    if value is not None and seen.setdefault(value, split) != split:
                        raise ValueError(f"{what} {value} is in both {seen[value]} and {split}")


def splits_hash(splits: dict) -> str:
    """SHA-256 of which file is in which split. The dataset roots do not count."""
    content = {split: {kind: splits[split][kind] for kind in KINDS} for split in SPLITS}
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def save_splits(splits: dict, path: Union[str, Path]) -> None:
    check_disjoint(splits)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({**splits, "hash": splits_hash(splits)}, indent=0), encoding="utf-8")
    tmp.replace(path)


def load_splits(path: Union[str, Path], musan: Union[str, Path, None] = None,
                librispeech: Union[str, Path, None] = None) -> dict:
    """Read splits.json; refuse it if it was changed or has an overlap.

    `musan` / `librispeech` replace the stored dataset roots, for use on another
    computer.
    """
    splits = json.loads(Path(path).read_text(encoding="utf-8"))
    if splits.pop("hash", None) != splits_hash(splits):
        raise ValueError(f"{path}: content does not match its hash, build the splits again")
    check_disjoint(splits)
    if musan is not None:
        splits["roots"]["musan"] = _root(Path(musan), "musan", "music").as_posix()
    if librispeech is not None:
        splits["roots"]["librispeech"] = _root(Path(librispeech), "LibriSpeech", "SPEAKERS.TXT").as_posix()
    return splits


def summary(splits: dict) -> str:
    lines = []
    for split in SPLITS:
        for kind in KINDS:
            part = splits[split][kind]
            hours = sum(s["frames"] for s in part) / SOURCE_RATE / 3600
            corpora = dict(collections.Counter(s["corpus"] for s in part))
            lines.append(f"{split:5s} {kind:6s} {len(part):6d} files {len({s['group'] for s in part}):5d} groups "
                         f"{hours:7.1f} h  {corpora}")
    info = splits["info"]
    lines.append(f"dropped: {len(info['dropped_music_without_annotation'])} songs without annotation, "
                 f"{len(info['dropped_musan_speech']['unknown_reader'])} speech files with unknown reader, "
                 f"{len(info['dropped_musan_speech']['reader_in_val_or_test'])} with a val/test reader, "
                 f"{len(info['dropped_train_speakers_same_name'])} training speakers named like a val/test speaker")
    lines.append(f"hash {splits_hash(splits)}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Build data/splits.json")
    ap.add_argument("--musan", type=Path, default=Path("data/musan"))
    ap.add_argument("--librispeech", type=Path, default=Path("data/librispeech"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/splits.json"))
    a = ap.parse_args(argv)
    splits = build_splits(a.musan, a.librispeech, a.seed)
    save_splits(splits, a.out)
    print(summary(splits))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
