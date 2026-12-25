"""Checks that no song, artist or voice can be in two splits.

Uses a tiny made-up copy of the MUSAN and LibriSpeech folder layouts. The lines
in the ANNOTATIONS files have the same format as the real ones.
"""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from scribelake_music.train import splits as S

RATE = 16000


def write(path: Path, seconds: float = 0.1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(seconds * RATE), dtype=np.float32), RATE)


def text(path: Path, lines) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_musan(root: Path, reverse: bool = False) -> Path:
    """26 artists, one of them (MacLeod) with many songs and two spellings."""
    songs = []  # folder, file, artist, vocals
    for i in range(24):
        folder = "hd-classical" if i % 2 == 0 else "fma"
        songs += [(folder, f"music-{folder}-{i:02d}{j}", f"Artist_{chr(97 + i) * 3}", "YN"[j]) for j in range(2)]
    songs += [("rfm", f"music-rfm-{i:03d}", "Kevin_MacLeod", "N") for i in range(16)]
    songs += [("hd-classical", "music-hd-999", "Kevin_MacLoad", "N")]
    songs += [("jamendo", "music-jamendo-001", "JPMOUNIER", "N"), ("jamendo", "music-jamendo-002", "mounier", "N")]
    lines = {}
    for folder, name, artist, vocals in songs:
        composer = " Vivaldi" if folder == "hd-classical" else ""
        lines.setdefault(folder, []).append(f"{name} pop,rock {vocals} {artist}{composer}")
    names = [(f"music/{f}/{n}.wav") for f, n, _, _ in songs] + ["music/fma/music-fma-unlisted.wav"]
    names += [f"speech/us-gov/speech-us-gov-{i:04d}.wav" for i in range(4)]
    names += [f"speech/librivox/speech-librivox-{i:04d}.wav" for i in range(5)]
    names += [f"noise/{'free-sound' if i % 2 else 'sound-bible'}/noise-{i:04d}.wav" for i in range(20)]
    for name in reversed(names) if reverse else names:
        write(root / name)
    for folder, rows in lines.items():
        text(root / "music" / folder / "ANNOTATIONS", reversed(rows) if reverse else rows)
    text(root / "speech/librivox/ANNOTATIONS", [
        "speech-librivox-0000 f german ",  # real format: no reader
        "speech-librivox-0001 m english Test O. Person",  # is a test speaker
        "speech-librivox-0002 f english val_PERSON",  # is a val speaker
        "speech-librivox-0003 f english Somebody Else",
    ])  # 0004 has no line at all
    return root


def make_librispeech(root: Path) -> Path:
    people = [(10, "train-clean-100", "Train One"), (11, "train-clean-100", "VAL  person"),
              (12, "train-clean-100", "|CBW|Simon"), (20, "dev-clean", "Val Person"),
              (30, "test-clean", "Test O'Person")]
    text(root / "SPEAKERS.TXT", [";ID  |SEX| SUBSET |MINUTES| NAME"]
         + [f"{i}  | F | {subset}  | 25.0 | {name}" for i, subset, name in people])
    for i, subset, _ in people:
        for k in range(2):
            write(root / subset / str(i) / "7" / f"{i}-7-{k:04d}.flac")
    return root


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    base = tmp_path_factory.mktemp("data")
    return make_musan(base / "musan" / "musan"), make_librispeech(base / "LibriSpeech")


@pytest.fixture(scope="module")
def built(roots):
    return S.build_splits(*roots, seed=0)


def values(splits, split, kind, key):
    return {s[key] for s in splits[split][kind]}


def test_nothing_is_shared(built):
    for kind in S.KINDS:
        for key in ("path", "group"):
            sets = [values(built, split, kind, key) for split in S.SPLITS]
            assert all(sets)
            assert len(set.union(*sets)) == sum(map(len, sets)), f"{kind} {key} shared"


def test_music_shares_and_kinds(built):
    count = {k: len(built[k]["music"]) for k in S.SPLITS}
    assert sum(count.values()) == 48 + 17 + 2
    for split in ("val", "test"):
        assert 0.05 <= count[split] / sum(count.values()) <= 0.12
        assert any(c in ("musan/hd-classical",) for c in values(built, split, "music", "corpus"))
        assert "musan/fma" in values(built, split, "music", "corpus")
    assert {len(built[k]["noise"]) for k in ("val", "test")} == {2}


@pytest.mark.parametrize("seed", range(8))
def test_artist_spellings_stay_together(roots, seed):
    splits = S.build_splits(*roots, seed=seed)
    where = {s["path"].split("/")[-1]: (split, s["group"]) for split in S.SPLITS for s in splits[split]["music"]}
    assert where["music-hd-999.wav"] == where["music-rfm-000.wav"] == ("train", "artist:kevinmacleod")
    assert where["music-jamendo-001.wav"] == where["music-jamendo-002.wav"]


def test_vocals_are_read(built):
    for split in S.SPLITS:
        for s in built[split]["music"]:
            if s["corpus"] == "musan/fma":
                assert s["has_vocals"] is (s["path"][-5] == "0")


def test_librispeech_subsets(built):
    assert values(built, "val", "speech", "corpus") == {"librispeech/dev-clean"}
    assert values(built, "test", "speech", "corpus") == {"librispeech/test-clean"}
    # Speaker 11 has the same name as val speaker 20, only written differently.
    assert built["info"]["dropped_train_speakers_same_name"] == ["speaker:11"]
    assert {"speaker:10", "speaker:12"} <= values(built, "train", "speech", "group")
    assert "speaker:11" not in values(built, "train", "speech", "group")


def test_librivox_reader_filter(built):
    musan = {s["path"].split("/")[-1] for s in built["train"]["speech"] if s["root"] == "musan"}
    assert musan == {f"speech-us-gov-{i:04d}.wav" for i in range(4)} | {"speech-librivox-0003.wav"}
    dropped = built["info"]["dropped_musan_speech"]
    assert [Path(p).stem[-1] for p in dropped["unknown_reader"]] == ["0", "4"]
    assert [Path(p).stem[-1] for p in dropped["reader_in_val_or_test"]] == ["1", "2"]


def test_song_without_annotation_is_dropped_and_listed(built):
    assert built["info"]["dropped_music_without_annotation"] == ["music/fma/music-fma-unlisted.wav"]
    assert all("unlisted" not in s["path"] for k in S.SPLITS for s in built[k]["music"])


@pytest.mark.parametrize("line", ["music-fma-1 pop Y", "music-fma-1 pop maybe Someone", "music-fma-1 pop N ___"])
def test_bad_music_annotation_raises(tmp_path, line):
    text(tmp_path / "ANNOTATIONS", [line])
    with pytest.raises(ValueError, match="ANNOTATIONS:1"):
        S.read_music_annotations(tmp_path / "ANNOTATIONS")


def test_bad_speech_annotation_and_speakers_raise(tmp_path):
    text(tmp_path / "ANNOTATIONS", ["speech-librivox-0001 Jane_Reader english"])
    with pytest.raises(ValueError):
        S.read_speech_annotations(tmp_path / "ANNOTATIONS")
    text(tmp_path / "SPEAKERS.TXT", ["19 | F | train-clean-100"])
    with pytest.raises(ValueError):
        S.read_speakers(tmp_path / "SPEAKERS.TXT")


def test_misread_annotations_do_not_silently_drop_the_music(tmp_path, roots):
    musan = make_musan(tmp_path / "musan")
    path = musan / "music/fma/ANNOTATIONS"
    text(path, path.read_text().splitlines()[:3])
    with pytest.raises(ValueError, match="have no ANNOTATIONS line"):
        S.build_splits(musan, roots[1])


@pytest.mark.parametrize("kind, change", [
    ("music", {}),  # the very same file
    ("music", {"path": "music/fma/another.wav"}),  # another song of the same artist
    ("speech", {"path": "x.flac"}),  # another utterance of the same speaker
    ("speech", {"path": "x.flac", "group": "speaker:999"}),  # same name, other ID
    ("noise", {}),
])
def test_check_disjoint_finds_a_planted_overlap(built, kind, change):
    bad = copy.deepcopy(built)
    S.check_disjoint(bad)
    bad["train"][kind].append({**built["test"][kind][0], **change})
    with pytest.raises(ValueError, match="is in both"):
        S.check_disjoint(bad)


def test_seed_and_file_order(built, tmp_path, monkeypatch):
    # Another folder, files created in reverse, and the disk listing reversed.
    musan, libri = make_musan(tmp_path / "m", reverse=True), make_librispeech(tmp_path / "l")
    real = Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, pattern: iter(sorted(real(self, pattern), reverse=True)))
    again = S.build_splits(musan, libri, seed=0)
    assert {k: again[k] for k in S.SPLITS} == {k: built[k] for k in S.SPLITS}
    assert S.splits_hash(again) == S.splits_hash(built)
    assert S.splits_hash(S.build_splits(musan, libri, seed=1)) != S.splits_hash(built)


def test_save_load_and_tampering(built, tmp_path, roots):
    path = tmp_path / "splits.json"
    S.save_splits(built, path)
    assert S.load_splits(path) == built
    for split in S.SPLITS:
        for kind in S.KINDS:
            assert not any(os.path.isabs(s["path"]) for s in built[split][kind])
    data = json.loads(path.read_text())
    data["test"]["noise"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hash"):
        S.load_splits(path)


def test_noise_twins_stay_together():
    names = [f"noise-free-sound-{i:04d}" for i in (*range(30, 50), 601, 602, 671, 840)]
    files = [{"group": "file:" + S.NOISE_TWINS.get(n, n), "path": n} for n in names]
    for seed in range(20):
        parts = S._split_noise(files, np.random.default_rng(seed))
        where = {f["path"]: k for k, part in parts.items() for f in part}
        assert len(where) == len(names) and all(1 <= len(parts[k]) <= 2 for k in ("val", "test"))
        for a, b in S.NOISE_TWINS.items():
            assert where[a] == where[b]


def test_wrong_sample_rate_raises(tmp_path, roots):
    musan = make_musan(tmp_path / "musan")
    sf.write(str(musan / "noise/free-sound/noise-0001.wav"), np.zeros(800), 8000)
    with pytest.raises(ValueError, match="16000"):
        S.build_splits(musan, roots[1])


def test_command_line(roots, tmp_path, capsys):
    out = tmp_path / "splits.json"
    S.main(["--musan", str(roots[0]), "--librispeech", str(roots[1]), "--seed", "3", "--out", str(out)])
    assert S.load_splits(out)["info"]["seed"] == 3
    assert "hash" in capsys.readouterr().out
