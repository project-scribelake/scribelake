"""A validation set that sounds more like TV: people talking in real rooms, without and with music.

    .venv/Scripts/python scripts/download_tv_sources.py          # the recordings
    python -m scribelake_music.train.tvlike --out data/frozen_tv1/val

Why a second validation set? In the clips of mix.py, people read audiobooks aloud.
Our second model marks 0.2% of that speech as music, but on real TV 15.9% of the time
without music. The old validation set could not warn us, because it holds no speech
like that. This set does, so OpenBMAT can stay what it is: a test, never a guide.

What is in it
-------------
1. Talk without music: 10 s pieces of four open collections (see SOURCES), the same
   number of each. Files: speech_only_0007.wav
2. The same pieces again, each mixed with one of our validation songs at three levels:
   music_louder_0007.wav, music_equal_0007.wav, music_much_quieter_0007.wav.
   Only the song is different, so nothing else can give away that there is music.
3. real_music: dinner parties at which the authors played music in the room. They only
   say when they switched it on, not where it can be heard. So this part is reported
   on its own, and nothing may be chosen with it.

How a piece is picked
---------------------
* The recordings of a collection take turns, and pieces never overlap.
* Somebody talks for at least 80% of the piece, as in mix.py.
* The talk is at least 10 dB louder than the background of its own recording.
* It lies outside the times at which the authors report music, singing or whistling.
Never by what a model says about a piece: a set without the hard pieces is no test.
"No music" is what the authors tell us. Nobody has listened to all of it yet.

Quiet music must be possible to hear
------------------------------------
On a far microphone the noise of the room can be only 10 dB below the voices. Music
20 dB below them would then be labelled "music" although nobody can hear it. So
the song is never quieter than the background, compared above 200 Hz (below that is
mostly hum, which does not hide music). It stays within the range of its condition.

The people and rooms in this set must stay out of training. set.json lists them.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from .mix import (CLIP_SAMPLES, CONDITIONS, GATE_WINDOW_S, HOP, MIN_SPEECH_SHARE, MUSIC, N_FRAMES, PEAK_LIMIT,
                  SAMPLE_RATE, SPEECH, SPEECH_DBFS, TRIES, Clip, _fill_and_clean, _gain, _place_music, _read_32k,
                  _rng, _sha256, _uniform, _windows_db, frozen_info, gated_db, load_frozen, loss_mask_from,
                  speech_activity, steps_from_frames, write_set)
from .splits import load_splits, splits_hash

SOURCES = {
    "notsofar": "NOTSOFAR-1 (Microsoft), CC BY 4.0: office meetings, one conference device in the room",
    "ami": "AMI Meeting Corpus (University of Edinburgh), CC BY 4.0: meetings, headsets or one room microphone",
    "voxpopuli": "VoxPopuli (recordings of the European Parliament), CC0: speeches in 16 languages",
    "dipco": "DiPCo (Amazon), CDLA-Permissive 1.0: dinner parties, close microphones or one far one",
}
MIXES = ("music_louder", "music_equal", "music_much_quieter")
CONDITION_ORDER = ("speech_only",) + MIXES + ("real_music",)
PIECE = N_FRAMES - 1  # 10 s, counted in frames of 10 ms
MIN_CLEAR_DB = 10.0
ABOVE_200_HZ = butter(4, 200, "high", fs=SAMPLE_RATE, output="sos")
MUSIC_MARGIN = 3000  # 30 s: how far we stay away from the moment the music was switched on

# The official validation part of AMI. Its people are in no meeting of the training part.
# (Two of them are in IB4005, which AMI leaves out of all parts.) AMI has only three rooms,
# so the training part shares those.
AMI_MEETINGS = tuple(g + part for g in ("ES2011", "IS1008", "TS3004") for part in "abcd") + (
    "IB4001", "IB4002", "IB4003", "IB4004", "IB4010", "IB4011")
AMI_ROOMS = {"E": "Edinburgh", "I": "Idiap", "T": "TNO"}
# Session: when the authors switched the music on, and the microphones we use. The
# close ones of a session are added up; the copy we use has all four for three sessions.
DIPCO = {
    "S01": ("38:52", ["U01.CH1"]), "S02": ("19:30", ["P05", "P06", "P07", "P08"]),
    "S03": ("33:45", ["U04.CH1"]), "S04": ("23:25", ["P13", "P14", "P15", "P16"]),
    "S05": ("31:15", ["U04.CH1"]), "S06": ("06:17", ["U04.CH1"]), "S07": ("10:05", ["U01.CH1"]),
    "S08": ("01:02", ["U01.CH1"]), "S09": ("12:18", ["U04.CH1"]), "S10": ("07:10", ["P29", "P30", "P31", "P32"]),
}
# Whole recordings that we never use, by name ("recording" in set.json). Add one here when
# somebody hears music in its talk, then build the set again under a new name.
LEFT_OUT = {
    "MTG_32183": "its authors tagged it #Music",
    "MTG_32261": "somebody is asked to sing",
}


@dataclass
class Recording:
    """One recording, with what its authors tell us about it."""

    source: str
    mic: str  # "close" to the mouth or "far" from it
    name: str
    files: List[str]  # below the sources folder; several files are added up
    room: str
    people: List[str]
    talk: Optional[np.ndarray]  # bool per 10 ms: does somebody talk? None: listen for it
    first: int  # the part we may use, in frames of 10 ms
    last: int
    step: int = PIECE  # pieces start at first, first + step, ...
    avoid: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class Piece:
    recording: Recording
    start: int  # in frames of 10 ms
    talking: np.ndarray  # bool [1001]


# --------------------------------------------------------------------------
# What the authors tell us: who talks when, in which room
# --------------------------------------------------------------------------
def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _talk(times: List[Tuple[float, float]]) -> np.ndarray:
    """(start, end) of words in seconds -> bool per 10 ms, with pauses under 0.5 s filled in."""
    on = np.zeros(round(max(end for _, end in times) * 100) + N_FRAMES, dtype=bool)
    for start, end in times:
        on[max(0, round(start * 100)) : max(0, round(end * 100))] = True
    return _fill_and_clean(on)


def _seconds(clock: str) -> float:
    """"01:02:03.45" or "02:03" -> seconds."""
    total = 0.0
    for part in clock.split(":"):
        total = 60 * total + float(part)
    return total


def choose_notsofar(root: Path, n: int, seed: int) -> List[Tuple[str, str]]:
    """n meetings, the rooms taking turns, each with one of its microphones: [(meeting, device)].

    They come from the test part of NOTSOFAR. The people and rooms of its validation part
    are in the training part too, so that part could not keep our promise.
    """
    rng = _rng("tv1", "notsofar", seed)
    rooms: Dict[str, List[str]] = {}
    for path in sorted((root / "notsofar").glob("*/gt_meeting_metadata.json")):
        if path.parent.name not in LEFT_OUT:
            rooms.setdefault(_json(path)["Room"], []).append(path.parent.name)
    turns = zip_longest(*([names[i] for i in rng.permutation(len(names))] for _, names in sorted(rooms.items())))
    chosen = [name for turn in turns for name in turn if name is not None][:n]
    out = []
    for name in chosen:
        devices = [d["wav_file_names"].replace("\\", "") for d in _json(root / "notsofar" / name / "devices.json")
                   if not d["is_mc"] and not d["is_close_talk"]]
        out.append((name, sorted(devices)[int(rng.integers(len(devices)))]))
    return out


def _notsofar(root: Path, n: int, seed: int) -> List[Recording]:
    out = []
    for name, device in choose_notsofar(root, n, seed):
        folder = root / "notsofar" / name
        about = _json(folder / "gt_meeting_metadata.json")
        words = [(a, b) for said in _json(folder / "gt_transcription.json") for _, a, b in said["word_timing"]]
        out.append(Recording("notsofar", "far", name, [f"notsofar/{name}/{device}"], about["Room"],
                             sorted(about["ParticipantAliases"]), _talk(words), 0, int(about["MeetingDurationSec"] * 100)))
    return out


def _ami(root: Path, mic: str) -> List[Recording]:
    """The headsets get every second piece of 10 s, the room microphone the ones between."""
    people = {m.get("observation"): sorted(s.get("global_name") for s in m)
              for m in ET.parse(root / "ami/corpusResources/meetings.xml").getroot()}
    out = []
    for name in AMI_MEETINGS:
        words, avoid = [], []
        for path in sorted((root / "ami/words").glob(f"{name}.*.words.xml")):
            for x in ET.parse(path).getroot():
                if x.get("starttime") is None or x.get("endtime") is None:
                    continue
                start, end = float(x.get("starttime")), float(x.get("endtime"))
                if x.tag == "w" and x.get("punc") != "true":
                    words.append((start, end))
                elif re.search("sing|whistl|hum", x.get("type", "")):
                    avoid.append((round(start * 100) - 100, round(end * 100) + 100))
        file = f"ami/{name}.{'Mix-Headset' if mic == 'close' else 'Array1-01'}.wav"
        out.append(Recording("ami", mic, name, [file], AMI_ROOMS[name[0]], people[name], _talk(words),
                             0 if mic == "close" else PIECE, sf.info(root / file).frames // 160, 2 * PIECE, avoid))
    return out


def _voxpopuli(root: Path) -> List[Recording]:
    """The start of one speech per speaker, the languages taking turns."""
    seen, languages = set(), []
    for folder in sorted(p for p in (root / "voxpopuli").iterdir() if p.is_dir()):
        with open(folder / "asr_dev.tsv", encoding="utf-8", newline="") as f:
            rows = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            who = {r["id"].replace(":", "-"): r["speaker_id"] for r in rows}
        found = []
        for path in sorted(folder.glob("*.wav")):
            speaker = who[path.stem.split("_", 1)[1]]  # the download puts a number in front
            if speaker not in seen:
                seen.add(speaker)
                found.append(Recording("voxpopuli", "close", path.stem, [f"voxpopuli/{folder.name}/{path.name}"],
                                       "European Parliament", [speaker], None, 0, PIECE))
        languages.append(found)
    return [r for turn in zip_longest(*languages) for r in turn if r is not None]


def _dipco(root: Path, mic: str, with_music: bool) -> List[Recording]:
    out = []
    for name, (music, mics) in DIPCO.items():
        if (len(mics) > 1) != (mic == "close"):
            continue
        said = _json(root / f"dipco/{name}.json")
        # Whole sentences; "[noise]" or "[laugh]" alone is no talk.
        times = [(_seconds(next(iter(s["start_time"].values()))), _seconds(next(iter(s["end_time"].values()))))
                 for s in said if re.sub(r"\[\w+\]", "", s["words"]).strip()]
        switched_on, end = round(_seconds(music) * 100), round(max(b for _, b in times) * 100)
        first, last = (switched_on + MUSIC_MARGIN, end) if with_music else (0, switched_on - MUSIC_MARGIN)
        out.append(Recording("dipco", mic, name, [f"dipco/{name}_{m}.wav" for m in mics], "the DiPCo room",
                             sorted({s["speaker_id"] for s in said}), _talk(times), first, last))
    return out


# --------------------------------------------------------------------------
# Picking pieces
# --------------------------------------------------------------------------
def read_piece(root: Path, recording: Recording, start: int) -> np.ndarray:
    """10 s from `start` (a frame number) at 32 kHz; several microphones are added up."""
    where = {"roots": {"tv": str(root)}}
    return sum(_read_32k(where, {"root": "tv", "path": f, "frames": sf.info(root / f).frames},
                         start * HOP // 2, CLIP_SAMPLES // 2) for f in recording.files)


def background_db(x: np.ndarray) -> float:
    """Level above 200 Hz of the quietest tenth of the 50 ms windows: the room, between the words."""
    return float(np.percentile(_windows_db(sosfilt(ABOVE_200_HZ, x), int(GATE_WINDOW_S * SAMPLE_RATE)), 10))


def is_clear(x: np.ndarray) -> bool:
    """Is the talk at least 10 dB louder than the background of its recording?"""
    return gated_db(sosfilt(ABOVE_200_HZ, x)) - background_db(x) >= MIN_CLEAR_DB


def _piece(root: Path, recording: Recording, start: int, clear: bool) -> Optional[Piece]:
    """The piece at `start`, or None if it breaks a rule from the top of this file."""
    if any(a < start + PIECE and b > start for a, b in recording.avoid):
        return None
    talking = recording.talk
    if talking is not None:
        talking = np.pad(talking[start : start + N_FRAMES], (0, max(0, start + N_FRAMES - len(talking))))
        if talking.mean() < MIN_SPEECH_SHARE:
            return None
    x = read_piece(root, recording, start)
    if talking is None:
        talking = speech_activity(x, [(0, CLIP_SAMPLES)])
        if talking.mean() < MIN_SPEECH_SHARE:
            return None
    return None if clear and not is_clear(x) else Piece(recording, start, talking)


def pick(root: Path, recordings: List[Recording], n: int, seed: int, clear: bool = True) -> List[Piece]:
    """n pieces; the recordings take turns, and each gives its pieces in random order."""
    recordings = [r for r in recordings if r.name not in LEFT_OUT]
    waiting = []
    for r in recordings:
        starts = np.arange(r.first, r.last - PIECE + 1, r.step)
        waiting.append(list(_rng("tv1", "pieces", seed, r.source, r.mic, r.name, r.first).permutation(starts)))
    pieces: List[Piece] = []
    while len(pieces) < n and any(waiting):
        for recording, starts in zip(recordings, waiting):
            found = None
            while starts and found is None and len(pieces) < n:
                found = _piece(root, recording, int(starts.pop()), clear)
            if found is not None:
                pieces.append(found)
    if len(pieces) < n:
        raise RuntimeError(f"only {len(pieces)} of {n} pieces found in {len(recordings)} recordings "
                           f"of {recordings[0].source if recordings else 'nothing'}")
    return pieces


# --------------------------------------------------------------------------
# Clips
# --------------------------------------------------------------------------
def add_song(splits: dict, talk: np.ndarray, talking: np.ndarray, condition: str, seed: int,
             index: int) -> Tuple[np.ndarray, np.ndarray, dict]:
    """A validation song to add to this talk: (sound, bool [1001] music on, notes).

    Placed and levelled as in mix.py: it plays for 30-70% of the clip, with talk over at
    least 80% of that, and its level is compared with the talk that plays under it.
    """
    rng = _rng("tv1", condition, seed, index)
    low, high = CONDITIONS[condition].eval_db
    background = background_db(talk)
    for attempt in range(TRIES):
        # The next song after ten tries, as in mix.py.
        song, onset, offset, source, start = _place_music(splits, "val", rng, seed, index + attempt // 10)
        t = np.arange(N_FRAMES) * HOP
        on = (t >= onset) & ((t < offset) | (offset == CLIP_SAMPLES))
        if talking[on].mean() < MIN_SPEECH_SHARE:
            continue
        level, under = gated_db(song[onset:offset]), gated_db(talk[onset:offset])
        hum = level - gated_db(sosfilt(ABOVE_200_HZ, song[onset:offset]))  # how much of the level is below 200 Hz
        audible = background + hum - under
        if audible > high:
            continue
        ratio = _uniform(rng, (max(low, audible), high))
        song *= _gain(under + ratio - level)
        return song, on, {
            "music_onset": onset / SAMPLE_RATE, "music_offset": offset / SAMPLE_RATE,
            "music_group": source["path"], "music_artist": source["group"], "has_vocals": bool(source["has_vocals"]),
            "music_start": start, "requested_db": ratio, "achieved_db": gated_db(song[onset:offset]) - under,
            "above_background_db": gated_db(sosfilt(ABOVE_200_HZ, song[onset:offset])) - background,
            "speech_share_of_music": float(talking[on].mean())}
    raise RuntimeError(f"no song can be heard under piece {index} at {condition} after {TRIES} tries")


def _clip(piece: Piece, condition: str, seed: int, index: int, sound: np.ndarray, music_on: np.ndarray,
          notes: dict) -> Clip:
    r = piece.recording
    frames = np.stack([music_on, piece.talking], axis=1)
    clip_gain = min(1.0, PEAK_LIMIT / float(np.abs(sound).max()))
    meta = {"split": "val", "condition": condition, "seed": seed, "index": index, "source": r.source, "mic": r.mic,
            "recording": r.name, "start": piece.start / 100, "files": r.files, "room": r.room, "people": r.people,
            "group": "/".join([r.source, r.room, "+".join(r.people)]),
            "talk_share": float(piece.talking.mean()), "music_group": None, "has_vocals": None,
            **notes, "clip_gain": clip_gain}
    return Clip((sound * clip_gain).astype(np.float32), frames, steps_from_frames(frames),
                loss_mask_from(frames, meta["has_vocals"]), meta)


def make_clips(root: Path, splits: dict, talk: List[Piece], music: List[Piece], seed: int) -> Iterator[Tuple[str, Clip]]:
    """(file name, clip): every piece of talk alone and with a song at three levels, then the real music."""
    silence = np.zeros(N_FRAMES, dtype=bool)
    for index, piece in enumerate(talk):
        x = read_piece(root, piece.recording, piece.start)
        was, wanted = gated_db(x), _uniform(_rng("tv1", "talk", seed, index), SPEECH_DBFS)
        x *= _gain(wanted - was)
        notes = {"recorded_dbfs": was, "talk_dbfs": wanted}
        yield f"speech_only_{index:04d}.wav", _clip(piece, "speech_only", seed, index, x, silence, notes)
        for condition in MIXES:
            song, on, about = add_song(splits, x, piece.talking, condition, seed, index)
            yield f"{condition}_{index:04d}.wav", _clip(piece, condition, seed, index, x + song, on, {**notes, **about})
        if (index + 1) % 50 == 0:
            print(f"{index + 1} of {len(talk)} pieces of talk written", flush=True)
    for index, piece in enumerate(music):
        x = read_piece(root, piece.recording, piece.start)
        was, wanted = gated_db(x), _uniform(_rng("tv1", "real_music", seed, index), SPEECH_DBFS)
        yield f"real_music_{index:04d}.wav", _clip(piece, "real_music", seed, index, x * _gain(wanted - was), ~silence,
                                                  {"recorded_dbfs": was, "talk_dbfs": wanted})


def out_of_training(pieces: List[Piece]) -> dict:
    """Every recording, room and person of the set, by source."""
    out: dict = {}
    for r in (p.recording for p in pieces):
        row = out.setdefault(r.source, {"recordings": set(), "rooms": set(), "people": set()})
        row["recordings"].add(r.name)
        row["rooms"].add(r.room)
        row["people"].update(r.people)
    return {source: {k: sorted(v) for k, v in row.items()} for source, row in out.items()}


def build(root: Union[str, Path], splits: dict, out: Union[str, Path], per_source: int = 100, seed: int = 0) -> Path:
    """Pick the pieces, make all clips and write them once (see mix.write_set)."""
    root, half = Path(root), per_source // 2
    if per_source < 2:
        raise ValueError("per_source must be at least 2")
    if Path(out).exists():
        raise FileExistsError(f"{out} already exists. A frozen set is never overwritten; choose another folder")
    talk, music = [], []
    for recordings, n in ((_notsofar(root, per_source, seed), per_source),
                          (_ami(root, "close"), half), (_ami(root, "far"), per_source - half),
                          (_voxpopuli(root), per_source),
                          (_dipco(root, "close", False), half), (_dipco(root, "far", False), per_source - half)):
        talk += pick(root, recordings, n, seed)
        print(f"{recordings[0].source}, {recordings[0].mic} microphones: {n} pieces of talk from "
              f"{len({p.recording.name for p in talk[-n:]})} recordings", flush=True)
    for mic, n in (("close", half), ("far", per_source - half)):
        music += pick(root, _dipco(root, mic, True), n, seed, clear=False)
    files = sorted({f for p in talk + music for f in p.recording.files})
    about = {"split": "val", "seed": int(seed), "pieces_per_source": int(per_source),
             "conditions": list(CONDITION_ORDER), "splits_hash": splits_hash(splits), "sources": SOURCES,
             "left_out": LEFT_OUT, "out_of_training": out_of_training(talk + music),
             "source_files": {f: _sha256(root / f) for f in files}}
    return write_set(out, make_clips(root, splits, talk, music, int(seed)), about)


def load(folder: Union[str, Path]) -> list:
    """The clips of a TV-like set, after checking that no file was changed (see mix.load_frozen)."""
    if frozen_info(folder)["conditions"] != list(CONDITION_ORDER):
        raise ValueError(f"{folder} is not a TV-like set; it has other conditions")
    return load_frozen(folder)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="new folder, e.g. data/frozen_tv1/val")
    ap.add_argument("--recordings", type=Path, default=Path("data/tv_sources"),
                    help="made by scripts/download_tv_sources.py")
    ap.add_argument("--splits", type=Path, default=Path("data/splits.json"),
                    help="made by scribelake_music.train.splits; the songs come from its validation part")
    ap.add_argument("--musan", type=Path, help="replaces the dataset folder stored in the splits file")
    ap.add_argument("--librispeech", type=Path, help="replaces the dataset folder stored in the splits file")
    ap.add_argument("--per-source", type=int, default=100, help="pieces of talk from each of the four sources")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    build(a.recordings, load_splits(a.splits, a.musan, a.librispeech), a.out, a.per_source, a.seed)
    counts = Counter(c.condition for c in load(a.out))
    print(f"saved and checked in {a.out}: {dict(counts)} (set hash {frozen_info(a.out)['set_hash'][:12]})")


if __name__ == "__main__":
    main()
