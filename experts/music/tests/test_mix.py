"""Checks the levels, labels and repeatability of the training and test clips.

All audio is generated. Levels and edges are measured here again from the real
stems with separate code, not read from the clip's own notes.
"""

import functools
import json
import pickle

import numpy as np
import pytest
import soundfile as sf
import torch

from scribelake_music.train import mix as M
from scribelake_music.train import splits as S

RATE = 16000
MIXES = [c for c, r in M.CONDITIONS.items() if r.music and r.speech]
WITH_MUSIC = [c for c, r in M.CONDITIONS.items() if r.music]
# Every condition in every split where it exists.
CASES = [(split, c) for split in S.SPLITS for c, r in M.CONDITIONS.items() if split == "train" or r.in_eval]


def song(rng, seconds):
    """Decaying chords twice a second over a steady one, so the level varies."""
    t = np.arange(int(seconds * RATE)) / RATE
    tones = sum(np.sin(2 * np.pi * f * t + p) for f, p in zip(rng.uniform(80, 3000, 5), rng.uniform(0, 6, 5)))
    return (0.05 * tones * (0.2 + np.exp(-6 * (t % 0.5)))).astype(np.float32)


def talk(rng, seconds):
    """Noise bursts ("words") with hard edges and short true silences between."""
    x = np.zeros(int(seconds * RATE), dtype=np.float32)
    at = int(0.1 * RATE)
    while at < len(x):
        n = int(rng.uniform(0.15, 0.6) * RATE)
        word = x[at : at + n]
        word[:] = rng.uniform(0.03, 0.15) * rng.standard_normal(len(word)).clip(-3, 3)
        at += n + int(rng.uniform(0.05, 0.2) * RATE) + (int(0.6 * RATE) if rng.random() < 0.1 else 0)
    return x


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    base = tmp_path_factory.mktemp("mix")
    rng = np.random.default_rng(0)
    musan, libri = base / "musan", base / "LibriSpeech"

    def add(root, name, audio):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), audio, RATE)

    lines = []
    for i in range(20):
        x = song(rng, 25)
        if i % 3 == 0:
            x[8 * RATE : 10 * RATE] = 0  # a silent stretch that must not be used
        add(musan, f"music/fma/music-fma-{i:04d}.wav", x)
        lines.append(f"music-fma-{i:04d} pop {'YN'[i % 2]} {'abcdefghijklmnopqrst'[i] * 3}")
        add(musan, f"noise/free-sound/noise-free-sound-{i:04d}.wav",
            0.1 * rng.standard_normal(int(rng.uniform(0.5, 14) * RATE)))
    (musan / "music/fma/ANNOTATIONS").write_text("\n".join(lines))
    for i in range(2):
        add(musan, f"speech/us-gov/speech-us-gov-{i:04d}.wav", talk(rng, 40))
    people = [(10, "train-clean-100"), (11, "train-clean-100"), (20, "dev-clean"), (21, "dev-clean"),
              (30, "test-clean"), (31, "test-clean")]
    for speaker, subset in people:
        for k in range(6):
            add(libri, f"{subset}/{speaker}/1/{speaker}-1-{k:04d}.flac", talk(rng, [3, 14, 5, 4, 7, 2.5][k]))
    (libri / "SPEAKERS.TXT").write_text("\n".join(f"{s} | F | {sub} | 25 | Reader {'x' * s}" for s, sub in people))
    return S.build_splits(musan, libri, seed=0)


@pytest.fixture(scope="module")
def stems_of(splits):
    """make_stems with a memory, because several tests look at the same clips."""
    return functools.lru_cache(maxsize=None)(
        lambda split, condition, index: M.make_stems(splits, split, condition, 0, index))


def level(x, window=1600, gate=40.0):
    """The level definition of the design, written a second time and differently."""
    power = [float(np.mean(np.square(x[i : i + window], dtype=np.float64))) for i in range(0, len(x), window)]
    loud = [p for p in power if p > 0 and p >= max(power) / 10 ** (gate / 10)]
    return 10 * np.log10(sum(loud) / len(loud))


def limits(split, condition, unit):
    return getattr(M.CONDITIONS[condition], ("train_" if split == "train" else "eval_") + unit)


# ------------------------------------------------------------------ levels
def test_shares_add_up():
    assert sum(r.train_share for r in M.CONDITIONS.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("split, condition", [c for c in CASES if c[1] in MIXES])
def test_ratio_is_the_requested_one(stems_of, split, condition):
    low, high = limits(split, condition, "db")
    for index in range(5):
        stems = stems_of(split, condition, index)
        # Only the time when the music plays counts, for both.
        a, b = (round(stems.meta[k] * 32000) for k in ("music_onset", "music_offset"))
        measured = level(stems.parts["music"][a:b]) - level(stems.parts["speech"][a:b])
        assert abs(measured - stems.meta["requested_db"]) < 0.1
        assert low - 0.1 <= measured <= high + 0.1
        assert abs(stems.meta["achieved_db"] - measured) < 0.01


@pytest.mark.parametrize("split, condition", CASES)
def test_absolute_levels_and_floor(stems_of, split, condition):
    recipe = M.CONDITIONS[condition]
    for index in range(5):
        stems = stems_of(split, condition, index)
        got = {k: level(v) for k, v in stems.parts.items()}
        back = -20 * np.log10(stems.meta["clip_gain"])
        wanted = [k for k in ("music", "speech") if k in got] or ["noise"]
        # The floor is there (not digital silence) and at least 10 dB below every
        # source. A clip with one source gets it up to 25 dB lower still (20 in
        # val and test), as if it had a second, quieter source.
        below = min(got[k] for k in wanted) - got["floor"]
        spare = 3 if len(wanted) == 2 else 25 if split == "train" else 20  # 3: "equal" is measured under the music only
        assert 10 - 0.1 <= below <= 60 + spare + 0.1
        if recipe.speech:
            assert -30.1 <= got["speech"] + back <= -17.9
        else:
            low, high = limits(split, condition, "dbfs")
            assert low - 0.1 <= got[wanted[0]] + back <= high + 0.1
        if split != "train" and condition != "noise_only":
            assert "noise" not in got
        if "noise" in got and condition != "noise_only":
            top = got["speech"] + min(0, stems.meta["requested_db"] or 0) if recipe.speech else got[wanted[0]]
            assert got["noise"] <= top + 0.1


def test_background_does_not_give_music_away(splits, monkeypatch):
    """Floor and noise under speech must look the same with and without music.

    Otherwise the fine-tuned model could learn "clean background = music", which
    the original cannot know, and the comparison would be worthless.
    """
    monkeypatch.setattr(M, "TRAIN_NOISE_CHANCE", 1.0)
    # Real placing, but one fixed sound each: only the levels matter here.
    monkeypatch.setattr(M, "CLIP_SAMPLES", M.SAMPLE_RATE)  # 1 s is enough for that, and quick
    noise = np.random.default_rng(0).standard_normal(M.CLIP_SAMPLES)
    monkeypatch.setattr(M, "_place_noise", lambda *a: (noise.copy(), []))
    monkeypatch.setattr(M, "_place_speech", lambda *a: (noise.copy(), np.ones(M.N_FRAMES, bool), []))
    monkeypatch.setattr(M, "_floor", lambda rng: noise.copy())
    song = splits["train"]["music"][0]
    monkeypatch.setattr(M, "_place_music", lambda *a: (noise.copy(), 0, M.CLIP_SAMPLES, song, 0))
    shares = np.array([M.CONDITIONS[c].train_share for c in MIXES])
    levels = {"mix": [], "speech_only": []}
    for index in range(900):
        mixed = MIXES[int(np.searchsorted(np.cumsum(shares) / shares.sum(), (index + 0.5) / 900))]
        for name, condition in (("mix", mixed), ("speech_only", "speech_only")):
            got = M.make_stems(splits, "train", condition, 0, index).meta["levels_dbfs"]
            levels[name].append([got["floor"] - got["speech"], got["noise"] - got["speech"]])
    a, b = np.array(levels["mix"]), np.array(levels["speech_only"])
    for column in range(2):
        # Chance that a random speech-only clip has the louder background: 0.5 if
        # they are alike (the first version of the mixer gave about 0.75 overall).
        auc = np.mean(b[:, None, column] > a[None, :, column])
        assert 0.42 < auc < 0.58
        assert np.allclose(np.percentile(a[:, column], [10, 50, 90]), np.percentile(b[:, column], [10, 50, 90]), atol=4)


@pytest.mark.parametrize("split", ["train", "val"])
def test_background_does_not_say_what_is_in_the_clip(splits, monkeypatch, split):
    """Floor and noise, measured from the loudest source, must look the same in every kind of clip.

    In the first version the floor was 40-55 dB below speech, but only 10-25 dB
    below music or noise without speech. The model learned "clean background =
    speech" and marked 88% of clean instrumental music as speech.
    """
    monkeypatch.setattr(M, "TRAIN_NOISE_CHANCE", 1.0)
    monkeypatch.setattr(M, "CLIP_SAMPLES", M.SAMPLE_RATE)  # 1 s is enough for that, and quick
    noise = np.random.default_rng(0).standard_normal(M.CLIP_SAMPLES)
    monkeypatch.setattr(M, "_place_noise", lambda *a: (noise.copy(), []))
    monkeypatch.setattr(M, "_place_speech", lambda *a: (noise.copy(), np.ones(M.N_FRAMES, bool), []))
    monkeypatch.setattr(M, "_floor", lambda rng: noise.copy())
    song = splits[split]["music"][0]
    monkeypatch.setattr(M, "_place_music", lambda *a: (noise.copy(), 0, M.CLIP_SAMPLES, song, 0))
    mixes = [c for c in MIXES if split == "train" or M.CONDITIONS[c].in_eval]
    shares = np.array([M.CONDITIONS[c].train_share if split == "train" else 1.0 for c in mixes])
    levels = {name: [] for name in ("mix", "music_quiet_alone", "music_normal_alone", "speech_only", "noise_only")}
    for index in range(900):
        mixed = mixes[int(np.searchsorted(np.cumsum(shares) / shares.sum(), (index + 0.5) / 900))]
        for name in levels:
            got = M.make_stems(splits, split, mixed if name == "mix" else name, 0, index).meta["levels_dbfs"]
            loudest = max(got[k] for k in ("music", "speech", "noise") if k in got)
            levels[name].append([got["floor"] - loudest, got.get("noise", 0) - loudest])
    for name, values in levels.items():
        a, b = np.array(levels["mix"]), np.array(values)
        for column in (0, 1) if split == "train" and name != "noise_only" else (0,):
            auc = np.mean((b[:, None, column] > a[None, :, column]) + 0.5 * (b[:, None, column] == a[None, :, column]))
            assert 0.42 < auc < 0.58, name
            assert np.allclose(np.percentile(a[:, column], [10, 50, 90]),
                               np.percentile(b[:, column], [10, 50, 90]), atol=4), name
    # From easy to hear to almost silent.
    floors = np.concatenate([v for v in levels.values()])[:, 0]
    assert (floors > -30).mean() > 0.15 and (floors < -50).mean() > 0.15


def test_no_clipping_and_ratio_kept(splits, monkeypatch):
    # Loud speech with louder music would go far above full scale.
    monkeypatch.setattr(M, "SPEECH_DBFS", (-6.0, -4.0))
    for index in range(5):
        stems = M.make_stems(splits, "test", "music_louder", 0, index)
        audio = M.make_clip(splits, "test", "music_louder", 0, index).audio
        assert stems.meta["clip_gain"] < 1
        assert np.max(np.abs(audio)) <= 0.9901
        a, b = (round(stems.meta[k] * 32000) for k in ("music_onset", "music_offset"))
        ratio = level(stems.parts["music"][a:b]) - level(stems.parts["speech"][a:b])
        assert abs(ratio - stems.meta["requested_db"]) < 0.1
        assert np.allclose(audio, sum(stems.parts.values()), atol=1e-6)


# ------------------------------------------------------------------ labels
@pytest.mark.parametrize("split, condition", [c for c in CASES if c[1] in WITH_MUSIC])
def test_music_edges_match_the_sound(stems_of, split, condition):
    for index in range(5):
        stems = stems_of(split, condition, index)
        x = stems.parts["music"]
        # 1 ms blocks, 50 dB below the loudest: first and last audible moment.
        power = np.mean(x.reshape(-1, 32) ** 2, axis=1)
        heard = np.flatnonzero(power > power.max() * 1e-5)
        on = np.flatnonzero(stems.frames[:, 0])
        assert np.all(np.diff(on) == 1)
        # Frame t covers t * 10 - 5 to t * 10 + 5 ms.
        assert abs(on[0] * 10 - 5 - heard[0]) <= 10
        assert abs(on[-1] * 10 + 5 - (heard[-1] + 1)) <= 10
        # And no silent stretch of 0.25 s inside.
        inside = power[heard[0] : heard[-1] + 1]
        loud = np.flatnonzero(inside > inside.max() * 1e-4)
        assert np.max(np.diff(loud)) < 250


@pytest.mark.parametrize("split, condition", [c for c in CASES if M.CONDITIONS[c[1]].speech])
def test_speech_edges_match_the_sound(stems_of, split, condition):
    for index in range(5):
        stems = stems_of(split, condition, index)
        x = stems.parts["speech"]
        power = np.mean(x.reshape(-1, 32) ** 2, axis=1)  # 1 ms blocks; pauses are true silence
        loud = np.flatnonzero(power > power.max() * 1e-4)
        # Expected runs: join sounds with less than 0.5 s between them.
        cuts = np.flatnonzero(np.diff(loud) > 500)
        starts = np.concatenate([[loud[0]], loud[cuts + 1]])
        ends = np.concatenate([loud[cuts], [loud[-1]]]) + 1
        runs = np.flatnonzero(np.diff(np.concatenate([[0], stems.frames[:, 1].astype(int), [0]]))).reshape(-1, 2)
        assert len(runs) == len(starts)
        # Frame t covers t * 10 - 5 to t * 10 + 5 ms, and runs are [first, last + 1].
        assert np.all(np.abs(runs[:, 0] * 10 - 5 - starts) <= 10)
        assert np.all(np.abs(runs[:, 1] * 10 - 5 - ends) <= 10)


def test_music_fades_at_its_edges(stems_of):
    for index in range(5):
        stems = stems_of("test", "music_louder", index)
        x = stems.parts["music"]
        a, b = (round(stems.meta[k] * 32000) for k in ("music_onset", "music_offset"))
        assert a == 0 or x[a] == 0
        assert b == M.CLIP_SAMPLES or x[b - 1] == 0
        assert np.abs(x[a + 200 : a + 2000]).max() > 0


def test_room_noise_is_not_taken_for_speech(splits, tmp_path):
    """A hearing with nobody talking: steady noise only."""
    sf.write(str(tmp_path / "room.wav"), 0.05 * np.random.default_rng(0).standard_normal(30 * RATE), RATE)
    room = {**splits["train"]["speech"][0], "path": "room.wav", "root": "musan", "group": "room", "frames": 30 * RATE}
    only_room = {"train": {**splits["train"], "speech": [room]}, "roots": {**splits["roots"], "musan": str(tmp_path)}}
    with pytest.raises(RuntimeError, match="no speech"):
        M.make_stems(only_room, "train", "speech_only", 0, 0)


def test_fill_and_clean():
    x = np.zeros(1001, dtype=bool)
    x[100:200] = x[249:300] = x[350:400] = x[600:603] = True
    y = M._fill_and_clean(x)
    assert y[100:300].all()  # a 0.49 s pause is filled
    assert not y[300:350].any()  # a 0.50 s pause is not
    assert y[350:400].all() and not y[:100].any() and not y[400:].any()  # the 30 ms click is gone


@pytest.mark.parametrize("split, condition", CASES)
def test_steps_shapes_and_mask(splits, split, condition):
    for index in range(3):
        clip = M.make_clip(splits, split, condition, 4, index)
        assert clip.audio.shape == (320000,) and clip.audio.dtype == np.float32 and np.isfinite(clip.audio).all()
        assert clip.frames.shape == (1001, 2) and clip.frames.dtype == bool
        assert clip.steps.shape == clip.loss_mask.shape == (31, 2)
        assert clip.steps.dtype == clip.loss_mask.dtype == np.float32
        vocals = bool(clip.meta["has_vocals"])
        for k in range(31):
            block = clip.frames[32 * k : 32 * k + 32]
            assert (clip.steps[k] == (block.sum(axis=0) >= 16)).all()
            sung = vocals and bool((block[:, 0] & ~block[:, 1]).any())
            assert clip.loss_mask[k, 1] == (0 if sung and not clip.steps[k, 1] else 1)
        assert (clip.loss_mask[:, 0] == 1).all()
        recipe = M.CONDITIONS[condition]
        assert clip.frames[:, 0].any() == recipe.music and clip.frames[:, 1].any() == recipe.speech
        json.dumps(clip.meta)


def test_speech_loss_is_masked_only_for_vocals(splits):
    seen = set()
    for index in range(12):
        clip = M.make_clip(splits, "train", "music_normal_alone", 0, index)
        vocals = clip.meta["has_vocals"]
        seen.add(vocals)
        assert (clip.loss_mask[clip.steps[:, 0] == 1, 1] == (0 if vocals else 1)).all()
    assert seen == {True, False}


def test_step_needs_half_of_its_frames():
    frames = np.zeros((1001, 2), dtype=bool)
    frames[16:32, 0] = True  # 16 of 32
    frames[32:47, 0] = True  # 15 of 32
    assert M.steps_from_frames(frames)[:3, 0].tolist() == [1, 0, 0]


def test_music_time_and_speech_cover(stems_of):
    whole = 0
    for split, condition in [c for c in CASES if c[1] in WITH_MUSIC]:
        for index in range(5):
            stems = stems_of(split, condition, index)
            share = stems.frames[:, 0].mean()
            if split == "train" and share == 1.0:
                whole += 1
            else:
                assert 0.295 <= share <= 0.705
            if condition in MIXES:
                music = stems.frames[:, 0]
                assert stems.frames[music, 1].mean() >= 0.8 and stems.frames[:, 1].mean() >= 0.8
    assert 8 <= whole <= 22  # about half of 30


def test_eval_uses_songs_evenly(splits):
    songs = [M.make_clip(splits, "test", "music_equal", 0, i).meta["music_group"] for i in range(4)]
    assert len(set(songs)) == len(splits["test"]["music"]) == 2
    assert songs[:2] == songs[2:]


def test_training_only_conditions_are_refused_in_eval(splits):
    with pytest.raises(ValueError):
        M.make_clip(splits, "test", "music_quieter", 0, 0)


# ------------------------------------------------------------------ repeatability
@pytest.mark.parametrize("condition", list(M.CONDITIONS))
def test_same_seed_same_bytes(splits, condition):
    a = M.make_clip(splits, "train", condition, 0, 3)
    np.random.seed(123)  # global random state must not matter
    b = M.make_clip(json.loads(json.dumps(splits)), "train", condition, 0, 3)
    assert a.audio.tobytes() == b.audio.tobytes()
    assert a.meta == b.meta and (a.frames == b.frames).all() and (a.loss_mask == b.loss_mask).all()
    for seed, index in ((1, 3), (0, 4)):
        assert M.make_clip(splits, "train", condition, seed, index).audio.tobytes() != a.audio.tobytes()


def test_splits_have_their_own_random_numbers(splits):
    ratios = {s: [M.make_clip(splits, s, "music_equal", 0, i).meta["requested_db"] for i in range(3)]
              for s in ("val", "test")}
    assert not set(ratios["val"]) & set(ratios["test"])


def test_dataset_does_not_depend_on_workers(splits):
    data = pickle.loads(pickle.dumps(M.TrainMix(splits, seed=0, length=8)))
    assert len(data) == 8
    direct = [M.TrainMix(splits, seed=0, length=8)[i] for i in range(8)]
    loader = torch.utils.data.DataLoader(data, batch_size=4, num_workers=2)
    loaded = list(loader)
    for key in ("audio", "steps", "loss_mask"):
        assert torch.equal(torch.cat([b[key] for b in loaded]), torch.stack([d[key] for d in direct]))
    assert direct[0]["audio"].shape == (320000,) and direct[0]["steps"].shape == (31, 2)
    with pytest.raises(IndexError):
        data[8]


def test_dataset_condition_shares(splits):
    data = M.TrainMix(splits, seed=0, length=8000)
    names = [data.condition(i) for i in range(8000)]
    for name, recipe in M.CONDITIONS.items():
        assert names.count(name) / 8000 == pytest.approx(recipe.train_share, abs=0.015)


# ------------------------------------------------------------------ frozen sets
@pytest.fixture()
def frozen(splits, tmp_path):
    return M.freeze_set(splits, "val", 1, 0, tmp_path / "val")


def test_freeze_and_load(splits, frozen, tmp_path):
    clips = M.load_frozen(frozen)
    assert [c.condition for c in clips] == list(M.EVAL_CONDITIONS)
    for c in clips:
        fresh = M.make_clip(splits, "val", c.condition, 0, 0)
        assert c.audio().dtype == np.float32
        assert c.audio().tobytes() == fresh.audio.tobytes()
        assert (c.frames == fresh.frames).all() and c.frames.dtype == bool
        assert (c.music_group is not None) == M.CONDITIONS[c.condition].music
    info = M.frozen_info(frozen)
    assert info["splits_hash"] == S.splits_hash(splits) and info["seed"] == 0
    again = M.freeze_set(splits, "val", 1, 0, tmp_path / "again")
    assert M.frozen_info(again) == info  # file hashes too, through set_hash
    with pytest.raises(FileExistsError):
        M.freeze_set(splits, "val", 1, 0, frozen)


def test_tampered_audio_is_refused(frozen):
    path = sorted(frozen.glob("*.wav"))[0]
    data = bytearray(path.read_bytes())
    data[5000] ^= 1  # one single bit
    path.write_bytes(data)
    with pytest.raises(ValueError, match="changed after freezing"):
        M.load_frozen(frozen)


def test_tampered_labels_missing_and_extra_files_are_refused(frozen):
    path = frozen / "set.json"
    original = path.read_text()
    data = json.loads(original)
    data["clips"][0]["music_frames"][0][0] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="changed after freezing"):
        M.load_frozen(frozen)
    path.write_text(original)
    M.load_frozen(frozen)
    wav = sorted(frozen.glob("*.wav"))[0]
    wav.rename(frozen / "extra.wav")
    with pytest.raises(ValueError, match="not in set.json"):
        M.load_frozen(frozen)
    (frozen / "extra.wav").unlink()
    with pytest.raises(FileNotFoundError):
        M.load_frozen(frozen)


def test_interrupted_freeze_is_not_complete(splits, tmp_path, monkeypatch):
    real, calls = M.make_clip, []

    def stops(*args):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(M, "make_clip", stops)
    out = tmp_path / "val"
    with pytest.raises(KeyboardInterrupt):
        M.freeze_set(splits, "val", 1, 0, out)
    assert not out.exists()
    with pytest.raises(FileNotFoundError):
        M.load_frozen(tmp_path / "val.partial")
    monkeypatch.setattr(M, "make_clip", real)
    assert len(M.load_frozen(M.freeze_set(splits, "val", 1, 0, out))) == len(M.EVAL_CONDITIONS)


def test_command_line(splits, tmp_path):
    S.save_splits(splits, tmp_path / "splits.json")
    M.main(["freeze", "--split", "test", "--out", str(tmp_path / "test"), "--splits", str(tmp_path / "splits.json"),
            "--musan", splits["roots"]["musan"], "--librispeech", splits["roots"]["librispeech"], "--n", "1"])
    assert len(M.load_frozen(tmp_path / "test")) == 7
