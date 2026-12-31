"""The TV-like validation set, built from a small made-up copy of its four collections.

All sounds are generated. What the tests claim is measured again on the written WAV
files: the clip with music minus the clip without is the song, so its place and its
level can be read from the files themselves.
"""

import json
import wave

import numpy as np
import pytest
import soundfile as sf
from scipy.io import wavfile

from scribelake_music.train import mix as X
from scribelake_music.train import tvlike as T
from scribelake_music.train.splits import splits_hash

RATE, PIECE = 16000, 1000
N = 4  # pieces per collection


def voice(rng, seconds, gap=(0, 0), noise=0.0005):
    """Noise bursts ("words") over a soft background, silent in `gap` (seconds). Returns (sound, words)."""
    x, words, at = noise * rng.standard_normal(int(seconds * RATE)), [], 0.05
    while at < seconds - 0.1:
        end = min(at + rng.uniform(0.15, 0.6), seconds)
        if not gap[0] - 0.7 < at < gap[1]:
            a, b = int(at * RATE), int(end * RATE)
            x[a:b] += rng.uniform(0.03, 0.15) * rng.standard_normal(b - a).clip(-3, 3)
            words.append((round(at, 3), round(end, 3)))
        at = end + rng.uniform(0.05, 0.2)
    return x, words


def song(rng, seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    tones = sum(np.sin(2 * np.pi * f * t + p) for f, p in zip(rng.uniform(80, 3000, 5), rng.uniform(0, 6, 5)))
    return 0.05 * tones * (0.2 + np.exp(-6 * (t % 0.5)))


def save(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(x, -1, 1), RATE, subtype="PCM_16")


def clock(t):
    return f"{int(t // 3600):02d}:{int(t // 60) % 60:02d}:{t % 60:05.2f}"


def make_sources(root, rng):
    """The files of all four collections in the layout of download_tv_sources.py. Returns the words by recording."""
    words = {}
    # Six meetings in three rooms. One is tagged as music by its authors.
    for i, name in enumerate(["MTG_1", "MTG_2", "MTG_3", "MTG_4", "MTG_5", "MTG_32183"]):
        folder = root / "notsofar" / name
        x, words[name] = voice(rng, 45, gap=(20, 24))  # the piece at 20 s holds too little talk
        for device in ("sc_a_0", "sc_b_0"):
            save(folder / device / "ch0.wav", 0.5 * x)
        (folder / "gt_meeting_metadata.json").write_text(json.dumps(
            {"Room": f"ROOM_{i % 3}", "MeetingDurationSec": 45.0, "ParticipantAliases": ["Zoe", f"Person{i}"]}))
        (folder / "gt_transcription.json").write_text(json.dumps(
            [{"speaker_id": "Zoe", "word_timing": [["w", a, b] for a, b in words[name]]}]))
        (folder / "devices.json").write_text(json.dumps(
            [{"device_name": d, "is_mc": mc, "is_close_talk": near, "wav_file_names": f"{d}\\/ch0.wav"}
             for d, mc, near in (("sc_a_0", False, False), ("sc_b_0", False, False), ("mc_c_0", True, False),
                                 ("close", False, True))]))
    # Two meetings of 100 s. Somebody sings from 41 to 43 s.
    meetings = []
    for name in ("ES2011a", "IB4001"):
        x, words[name] = voice(rng, 100)
        for mic in ("Mix-Headset", "Array1-01"):
            save(root / f"ami/{name}.{mic}.wav", x)
        for k, who in enumerate("AB"):
            lines = [f'<w starttime="{a}" endtime="{b}">word</w>' for a, b in words[name][k::2]]
            lines += ['<w starttime="99" endtime="99" punc="true">.</w>', '<w>no time</w>']
            if who == "A":
                lines.append('<vocalsound starttime="41.0" endtime="43.0" type="singing"/>')
            path = root / f"ami/words/{name}.{who}.words.xml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("<root>" + "".join(lines) + "</root>")
        meetings.append(f'<meeting observation="{name}"><speaker global_name="{name}-1"/><speaker global_name="M2"/></meeting>')
    (root / "ami/corpusResources").mkdir()
    (root / "ami/corpusResources/meetings.xml").write_text("<root>" + "".join(meetings) + "</root>")
    # Two languages; the second speaker of the first one also speaks the other language.
    for language, speakers in (("aa", ["1", "2", "3"]), ("bb", ["2", "4", "5"])):
        lines = ["id\traw_text\tspeaker_id"]
        for k, speaker in enumerate(speakers):
            name = f"2015_{language}_12:30:0{speaker}"
            save(root / f"voxpopuli/{language}/{k:02d}_{name.replace(':', '-')}.wav", voice(rng, 12)[0])
            lines.append(f'{name}\t"an odd quote\t{speaker}')
        (root / f"voxpopuli/{language}/asr_dev.tsv").write_text("\n".join(lines))
    # Two parties of 200 s, with music from 1:40 on: one with two close microphones, one with a far one.
    for name, mics in (("S01", ["U01.CH1"]), ("S02", ["P05", "P06"])):
        x, words[name] = voice(rng, 200)
        for mic in mics:
            save(root / f"dipco/{name}_{mic}.wav", x + np.where(np.arange(len(x)) > 100 * RATE, song(rng, 200), 0))
        said = [{"start_time": {"U01": clock(a)}, "end_time": {"U01": clock(b)}, "words": "[noise] yes", "speaker_id": "P1"}
                for a, b in words[name]]
        said.append({"start_time": {"U01": clock(0)}, "end_time": {"U01": clock(200)}, "words": "[laugh]", "speaker_id": "P2"})
        (root / f"dipco/{name}.json").write_text(json.dumps(said))
    return words


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("tv")
    rng = np.random.default_rng(0)
    words = make_sources(base / "sources", rng)
    songs = []
    for i in range(5):
        save(base / f"musan/song{i}.wav", song(rng, 25))
        songs.append({"path": f"song{i}.wav", "root": "musan", "kind": "music", "group": f"artist{i}",
                      "has_vocals": i % 2 == 0, "corpus": "musan", "frames": 25 * RATE})
    nothing = {"music": [], "speech": [], "noise": []}
    splits = {"roots": {"musan": str(base / "musan")}, "train": nothing, "val": {**nothing, "music": songs}, "test": nothing}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(T, "AMI_MEETINGS", ("ES2011a", "IB4001"))
        patch.setattr(T, "DIPCO", {"S01": ("01:40", ["U01.CH1"]), "S02": ("01:40", ["P05", "P06"])})
        T.build(base / "sources", splits, base / "set", per_source=N)
        yield {"base": base, "root": base / "sources", "splits": splits, "words": words,
               "clips": {c.path.stem: c for c in T.load(base / "set")}}


def level(x, window=1600, gate=40.0):
    """The level definition of mix.py, written a second time and differently."""
    power = [float(np.mean(np.square(x[i : i + window], dtype=np.float64))) for i in range(0, len(x), window)]
    loud = [p for p in power if p > 0 and p >= max(power) / 10 ** (gate / 10)]
    return 10 * np.log10(sum(loud) / len(loud))


def pieces(world, condition="speech_only"):
    return [c.meta for name, c in world["clips"].items() if c.condition == condition]


# ------------------------------------------------------------------ what is in the set
def test_every_collection_gives_the_same_number_of_pieces(world):
    counts = {}
    for c in world["clips"].values():
        counts[c.condition] = counts.get(c.condition, 0) + 1
    assert counts == {"speech_only": 4 * N, "music_louder": 4 * N, "music_equal": 4 * N, "music_much_quieter": 4 * N,
                      "real_music": N}
    where = [(m["source"], m["mic"]) for m in pieces(world)]
    assert {w: where.count(w) for w in where} == {
        ("notsofar", "far"): 4, ("ami", "close"): 2, ("ami", "far"): 2, ("voxpopuli", "close"): 4,
        ("dipco", "close"): 2, ("dipco", "far"): 2}
    assert [(m["source"], m["mic"]) for m in pieces(world, "real_music")] == [("dipco", "close")] * 2 + [("dipco", "far")] * 2


def test_the_song_is_the_only_difference(world):
    """Same talk in all four versions; the difference is a song at the promised place and level."""
    for index in range(4 * N):
        alone = world["clips"][f"speech_only_{index:04d}"]
        talk = alone.audio().astype(np.float64) / alone.meta["clip_gain"]
        assert -30.1 <= level(talk) <= -17.9
        assert not alone.frames[:, 0].any() and alone.music_group is None
        for condition in T.MIXES:
            clip = world["clips"][f"{condition}_{index:04d}"]
            song_only = clip.audio() / clip.meta["clip_gain"] - talk
            a, b = (round(clip.meta[k] * 32000) for k in ("music_onset", "music_offset"))
            assert 0.29 <= (b - a) / 320_000 <= 0.71
            assert np.abs(np.delete(song_only, np.s_[a:b])).max() < 1e-6
            measured = level(song_only[a:b]) - level(talk[a:b])
            low, high = X.CONDITIONS[condition].eval_db
            assert low - 0.05 <= measured <= high + 0.05
            assert measured == pytest.approx(clip.meta["achieved_db"], abs=0.02)
            on = np.flatnonzero(clip.frames[:, 0])
            assert abs(on[0] - a / 320) <= 1 and abs(on[-1] + 1 - b / 320) <= 1
            np.testing.assert_array_equal(clip.frames[:, 1], alone.frames[:, 1])
            assert clip.frames[clip.frames[:, 0], 1].mean() >= 0.8
            assert clip.music_group.startswith("song") and clip.meta["has_vocals"] in (True, False)
            assert {k: clip.meta[k] for k in ("recording", "start", "group")} == {k: alone.meta[k] for k in ("recording", "start", "group")}


def test_pieces_keep_the_rules(world):
    used = {}
    for m in pieces(world) + pieces(world, "real_music"):
        assert m["talk_share"] >= 0.8
        assert m["recording"] != "MTG_32183"  # its authors say there is music
        used.setdefault(m["recording"], []).append(m["start"])
        if m["source"] == "ami":
            assert not 30 < m["start"] < 44  # somebody sings from 41 to 43 s
            assert m["start"] % 20 == (0 if m["mic"] == "close" else 10)
        if m["source"] == "notsofar":
            assert m["start"] != 20  # people are quiet from 20 to 24 s
    for starts in used.values():  # pieces of one recording never overlap, not even with two microphones
        assert len(set(starts)) == len(starts) and all(s % 10 == 0 for s in starts)
    assert all(m["start"] + 10 <= 70 for m in pieces(world) if m["source"] == "dipco")  # 30 s before the music
    assert all(m["start"] >= 130 for m in pieces(world, "real_music"))
    assert all(c.frames[:, 0].all() for c in world["clips"].values() if c.condition == "real_music")


def test_recordings_rooms_and_languages_take_turns(world):
    rows = pieces(world)
    assert len({m["recording"] for m in rows if m["source"] == "notsofar"}) == N
    rooms = [m["room"] for m in rows if m["source"] == "notsofar"]
    assert max(rooms.count(r) for r in set(rooms)) == 2 and len(set(rooms)) == 3
    for mic in ("close", "far"):
        assert len({m["recording"] for m in rows if m["source"] == "ami" and m["mic"] == mic}) == 2
    speakers = [m["people"][0] for m in rows if m["source"] == "voxpopuli"]
    assert len(set(speakers)) == N  # speaker 2 speaks two languages, but counts once
    assert [m["files"][0].split("/")[1] for m in rows if m["source"] == "voxpopuli"] == ["aa", "bb", "aa", "bb"]


def test_talk_labels_are_the_words_of_the_authors(world):
    for clip in world["clips"].values():
        m = clip.meta
        if m["source"] == "voxpopuli" or clip.condition not in ("speech_only", "real_music"):
            continue
        t = m["start"] + np.arange(1001) / 100
        inside = np.zeros(1001, bool)
        for a, b in world["words"][m["recording"]]:
            inside |= (t >= a) & (t < b)
        assert clip.frames[inside, 1].mean() > 0.97  # rounding to 10 ms moves edges a little
        gaps = np.array([min(abs(t0 - e) for w in world["words"][m["recording"]] for e in w) for t0 in t])
        assert not clip.frames[~inside & (gaps > 0.51), 1].any()  # pauses under 0.5 s count as talk, longer ones do not


def test_close_microphones_are_added_up(world):
    m = next(m for m in pieces(world) if m["source"] == "dipco" and m["mic"] == "close")
    assert m["files"] == ["dipco/S02_P05.wav", "dipco/S02_P06.wav"]
    recording = next(r for r in T._dipco(world["root"], "close", False))
    both = T.read_piece(world["root"], recording, round(m["start"] * 100))
    recording.files = recording.files[:1]
    one = T.read_piece(world["root"], recording, round(m["start"] * 100))
    np.testing.assert_allclose(both, 2 * one, atol=1e-9)  # the made-up microphones are the same


def test_set_lists_what_must_stay_out_of_training(world):
    info = X.frozen_info(world["base"] / "set")
    out = info["out_of_training"]
    assert set(out) == set(T.SOURCES)
    assert "Zoe" in out["notsofar"]["people"] and out["notsofar"]["rooms"] == ["ROOM_0", "ROOM_1", "ROOM_2"]
    assert out["ami"] == {"recordings": ["ES2011a", "IB4001"], "rooms": ["Edinburgh", "Idiap"],
                          "people": ["ES2011a-1", "IB4001-1", "M2"]}
    assert out["dipco"]["people"] == ["P1", "P2"]
    used = {f for c in world["clips"].values() for f in c.meta["files"]}
    assert set(info["source_files"]) == used
    assert info["splits_hash"] == splits_hash(world["splits"])


# ------------------------------------------------------------------ noise
def noisy_talk(rng, below):
    """10 s of talk at 32 kHz with a steady background `below` dB under it."""
    t = np.arange(320_000) / 32_000
    talk = 0.1 * rng.standard_normal(320_000) * (np.sin(2 * np.pi * 1.7 * t) > -0.6)
    noise = rng.standard_normal(320_000)
    return talk + noise * 10 ** ((level(talk) - below - level(noise)) / 20)


def test_noisy_pieces_are_refused():
    rng = np.random.default_rng(1)
    assert T.is_clear(noisy_talk(rng, 15)) and not T.is_clear(noisy_talk(rng, 6))
    hum = 0.3 * np.sin(2 * np.pi * 50 * np.arange(320_000) / 32_000)
    assert T.is_clear(noisy_talk(rng, 15) + hum)  # hum is loud but hides nothing


@pytest.mark.parametrize("below", [12, 40])
def test_quiet_music_can_be_heard(world, below):
    """With the noise 12 dB under the talk, music 10 to 20 dB under it would often be hidden."""
    rng = np.random.default_rng(2)
    ratios = []
    for index in range(12):
        talk = noisy_talk(rng, below)
        sound, on, notes = T.add_song(world["splits"], talk, np.ones(1001, bool), "music_much_quieter", 0, index)
        a, b = (round(notes[k] * 32000) for k in ("music_onset", "music_offset"))
        ratios.append(level(sound[a:b]) - level(talk[a:b]))
        assert notes["above_background_db"] >= -0.01
    assert min(ratios) >= -20.05 and max(ratios) <= -9.95
    assert (min(ratios) < -15) == (below == 40)


def test_song_waits_for_talk(world):
    """It only plays where somebody talks for at least 80% of the time."""
    talking = np.zeros(1001, bool)
    talking[:600] = True
    talk = noisy_talk(np.random.default_rng(3), 40)
    for index in range(6):
        _, on, notes = T.add_song(world["splits"], talk, talking, "music_equal", 0, index)
        assert talking[on].mean() >= 0.8 and notes["speech_share_of_music"] == pytest.approx(talking[on].mean())
    with pytest.raises(RuntimeError, match="no song"):
        T.add_song(world["splits"], talk, np.zeros(1001, bool), "music_equal", 0, 0)


# ------------------------------------------------------------------ files
def test_same_set_again_and_no_changes_go_unnoticed(world, tmp_path):
    T.build(world["root"], world["splits"], tmp_path / "again", per_source=N)
    again, first = (X.frozen_info(p)["set_hash"] for p in (tmp_path / "again", world["base"] / "set"))
    assert again == first
    with pytest.raises(FileExistsError, match="never overwritten"):
        T.build(world["root"], world["splits"], tmp_path / "again", per_source=N)
    T.build(world["root"], world["splits"], tmp_path / "other", per_source=N, seed=1)
    assert X.frozen_info(tmp_path / "other")["set_hash"] != first
    path = tmp_path / "again" / "speech_only_0000.wav"
    rate, x = wavfile.read(path)
    wavfile.write(path, rate, np.roll(x, 1))
    with pytest.raises(ValueError, match="was changed"):
        T.load(tmp_path / "again")


def test_a_recording_can_be_left_out(world, monkeypatch):
    everything = T._ami(world["root"], "close")
    assert {p.recording.name for p in T.pick(world["root"], everything, 4, 0)} == {"ES2011a", "IB4001"}
    monkeypatch.setitem(T.LEFT_OUT, "ES2011a", "somebody heard a radio")
    assert {p.recording.name for p in T.pick(world["root"], everything, 4, 0)} == {"IB4001"}
    monkeypatch.setitem(T.LEFT_OUT, "MTG_1", "a radio here too")
    assert "MTG_1" not in {name for name, _ in T.choose_notsofar(world["root"], 99, 0)}


def test_other_sets_and_missing_pieces_are_refused(world, tmp_path):
    X.write_set(tmp_path / "old", [], {"split": "val", "conditions": ["speech_only"]})
    with pytest.raises(ValueError, match="not a TV-like set"):
        T.load(tmp_path / "old")
    with pytest.raises(RuntimeError, match="only .* of 40 pieces"):
        T.build(world["root"], world["splits"], tmp_path / "big", per_source=40)
    assert not (tmp_path / "big").exists()

