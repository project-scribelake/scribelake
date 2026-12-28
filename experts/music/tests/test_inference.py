"""The inference pipeline: an audio file in, timed segments out.

Most tests use a stand-in for the network that reads its answers from the audio:
a constant level of 0.25 means music, 0.5 speech and 0.75 both. So the right
answer is known to the sample, and neither weights nor datasets are needed.

The tests at the end use the trained checkpoint on frozen VALIDATION clips and are
skipped if those files are not here. The test set is never used. They check that
the pipeline works, not how good the model is (that is in runs/ft2_test.json).
"""

import ast
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from scipy.signal import resample_poly

from scribelake_music.inference import AudioError, CheckpointError, MusicSpeechPredictor, predict_audio
from scribelake_music.inference import audio_preprocessor as A
from scribelake_music.inference import cli
from scribelake_music.inference import model_loader as L
from scribelake_music.inference import postprocessor as P
from scribelake_music.inference import predictor as R
from scribelake_music.train import detector, mix

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(os.environ.get(L.CHECKPOINT_VARIABLE) or ROOT / "runs" / "ft2" / "best.pt")
VAL = ROOT / "data" / "frozen2" / "val"
SPLITS = ROOT / "data" / "splits.json"
needs_checkpoint = pytest.mark.skipif(not CHECKPOINT.is_file(), reason="no trained checkpoint here")
needs_clips = pytest.mark.skipif(not (VAL / "set.json").is_file(), reason="frozen validation clips not made")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on the PATH")

SR = 32000
LEVEL = {"neither": 0.0, "music_only": 0.25, "speech_only": 0.5, "music_and_speech": 0.75}


class StandIn(torch.nn.Module):
    """Answers in the network's layout: 31 decisions, each repeated for 32 frames, and 9 frames more."""

    def __init__(self):
        super().__init__()
        self.loaded = 0  # how often the model was loaded
        self.batches = []  # the number of windows in each scored batch
        self.fits = 99  # with more windows than this at once, the GPU runs out of memory

    def forward(self, audio):
        assert audio.dtype == torch.float32 and audio.shape[1] == 320_000
        assert torch.is_inference_mode_enabled() and not torch.backends.cudnn.allow_tf32
        if len(audio) > self.fits:
            raise torch.OutOfMemoryError("stand-in")
        self.batches.append(len(audio))
        level = (audio[:, 5120::10240] * 4).round()  # in the middle of each decision
        on = torch.stack([(level == 1) | (level == 3), level >= 2], dim=2)
        frames = torch.where(on, 0.9, 0.1).repeat_interleave(32, dim=1)
        return {"framewise_output": torch.cat([frames, frames[:, -9:]], dim=1)}


@pytest.fixture
def network(monkeypatch):
    stand_in = StandIn()

    def load(checkpoint, device):
        stand_in.loaded += 1
        return L.LoadedModel(stand_in, torch.device("cpu"), (0.5, 0.5))

    monkeypatch.setattr(R, "load_model", load)
    R._remembered.cache_clear()
    yield stand_in
    R._remembered.cache_clear()


def recording(path, *parts, rate=SR, subtype="FLOAT"):
    """Write (condition, seconds), (condition, seconds), ... one after the other."""
    sf.write(path, np.concatenate([np.full(round(seconds * rate), LEVEL[condition], np.float32)
                                   for condition, seconds in parts]), rate, subtype=subtype)
    return path


def predict(path, **settings):
    return MusicSpeechPredictor(**settings).predict(path)


def found(result):
    return [(s["condition"], s["start_time"], s["end_time"]) for s in result["predictions"]]


# ----------------------------------------------------------------- windows and times

def test_times_are_those_of_the_recording(network, tmp_path):
    # Every change falls between two decisions, in the first, the middle and the last window.
    result = predict(recording(tmp_path / "a.wav", ("neither", 3.2), ("music_only", 8.0), ("music_and_speech", 12.8),
                               ("speech_only", 6.4), ("neither", 5.84)))
    assert (result["audio_duration"], result["sample_rate"]) == (36.24, 32000)
    assert found(result) == [("neither", 0.0, 3.2), ("music_only", 3.2, 11.2), ("music_and_speech", 11.2, 24.0),
                             ("speech_only", 24.0, 30.4), ("neither", 30.4, 36.24)]


@pytest.mark.parametrize("seed", range(12))
def test_any_change_is_found_within_one_decision(network, tmp_path, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(int(rng.integers(1, 12))):
        others = [c for c in LEVEL if not parts or c != parts[-1][0]]
        parts.append((str(rng.choice(others)), float(rng.uniform(1, 12))))
    result = predict(recording(tmp_path / "a.wav", *parts))
    segments = result["predictions"]
    assert [s["condition"] for s in segments] == [condition for condition, _ in parts]
    times = [s["start_time"] for s in segments] + [segments[-1]["end_time"]]
    np.testing.assert_allclose(times, np.cumsum([0.0] + [seconds for _, seconds in parts]), rtol=0, atol=0.321)
    # No gap and no overlap, from the first to the last moment.
    assert times[0] == 0.0 and times[-1] == result["audio_duration"]
    assert all(a["end_time"] == b["start_time"] for a, b in zip(segments, segments[1:]))


@pytest.mark.parametrize("rest", [1, 2_560, 2_561, 7_680, 7_681, 16_000, 100_000, 317_440, 319_999, 320_000])
def test_every_sample_is_heard_and_none_is_made_up(rest):
    audio = np.random.default_rng(0).random(2 * 317_440 + rest, dtype=np.float32)
    got = list(A.windows(np.array_split(audio, 7)))
    assert [w.fill_from for w in got] == [0, *(w.fill_to for w in got[:-1])]
    assert got[-1].fill_to == len(audio)
    for w in got:
        np.testing.assert_array_equal(w.audio, audio[w.start:w.start + 320_000])
        assert w.start <= w.fill_from and w.fill_to <= w.start + 320_000
        use, borders = w.decisions()
        assert (borders[0], borders[-1]) == (w.fill_from, w.fill_to) and (np.diff(borders) > 0).all()
        if w.fill_to - w.fill_from <= 7_680:
            assert use.tolist() == [30]  # no decision has its middle in such a short rest: the nearest one counts
            continue
        # A decision is used for its own 320 ms, and for at most half of that more at the two ends.
        own = w.start + 10_240 * use
        assert (np.abs(borders[:-1] - own) <= 5_120).all()
        assert (np.abs(borders[1:] - (own + 10_240)) <= 5_120).all()


def test_a_sound_after_the_last_full_window_is_found(network, tmp_path):
    result = predict(recording(tmp_path / "a.wav", ("neither", 23.0), ("music_only", 0.4)))
    assert found(result) == [("neither", 0.0, 23.0), ("music_only", 23.0, 23.4)]


def test_exactly_ten_seconds_is_one_window(network, tmp_path):
    path = recording(tmp_path / "a.wav", ("speech_only", 4.8), ("music_only", 5.2))
    result = MusicSpeechPredictor().predict(path, include_steps=True)
    assert network.batches == [1]
    assert found(result) == [("speech_only", 0.0, 4.8), ("music_only", 4.8, 10.0)]
    # The model decides every 320 ms, for 9.92 s. The last decision also covers the last 80 ms.
    assert [s["start_time"] for s in result["steps"]] == [round(0.32 * k, 3) for k in range(31)]
    assert [s["end_time"] for s in result["steps"]] == [*(round(0.32 * k, 3) for k in range(1, 31)), 10.0]


@pytest.mark.parametrize("samples", [1, 3_200, 32_000, 96_000, 319_999])
def test_short_clips(network, tmp_path, samples):
    result = predict(recording(tmp_path / "a.wav", ("music_only", samples / SR)))
    assert network.batches == [1]
    assert found(result) == [("music_only", 0.0, round(samples / SR, 3))]


def test_a_short_clip_is_mirrored():
    audio = np.random.default_rng(0).random(200_000, dtype=np.float32)
    window, = A.windows([audio])
    np.testing.assert_array_equal(window.audio, np.concatenate([audio, audio[-2::-1]])[:320_000])
    assert (window.fill_from, window.fill_to) == (0, 200_000)  # only the real part gets an answer


def test_half_an_hour(network, tmp_path):
    """Right at every change, in full batches, with little memory."""
    parts = [(condition, 15.36) for _ in range(30) for condition in LEVEL]
    path = recording(tmp_path / "a.wav", *parts, rate=8000, subtype="PCM_U8")
    predictor = MusicSpeechPredictor(batch_size=8)
    tracemalloc.start()
    try:
        result = predictor.predict(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert found(result) == [(condition, round(15.36 * i, 3), round(15.36 * (i + 1), 3))
                             for i, (condition, _) in enumerate(parts)]
    assert network.loaded == 1
    assert network.batches == [8] * 23 + [2]
    assert peak < 100e6  # it levels off at 62 MB; the whole recording would be 236 MB at 32 kHz


def test_batches_change_nothing_but_the_speed(network, tmp_path):
    path = recording(tmp_path / "a.wav", ("music_only", 17), ("neither", 11), ("speech_only", 17))
    one, three, eight = (MusicSpeechPredictor(batch_size=n).predict(path, include_steps=True) for n in (1, 3, 8))
    assert one == three == eight
    assert network.batches == [1] * 5 + [3, 2] + [5]


def test_a_full_gpu_gets_smaller_batches(network, tmp_path):
    path = recording(tmp_path / "a.wav", ("music_only", 17), ("neither", 11), ("speech_only", 17))
    expected = predict(path)
    network.fits, network.batches = 2, []
    assert predict(path) == expected
    assert network.batches == [2, 1, 2]
    network.fits = 0
    with pytest.raises(RuntimeError, match="too little free memory"):
        predict(path)


def test_the_precision_of_other_models_stays_as_it_was(network, tmp_path):
    """The stand-in checks that the GPU's rounding is off while it runs. It is a setting of the whole program."""
    path = recording(tmp_path / "a.wav", ("music_only", 2))
    assert torch.backends.cudnn.allow_tf32  # PyTorch's default
    predict(path)
    assert torch.backends.cudnn.allow_tf32
    network.fits = 0
    with pytest.raises(RuntimeError):
        predict(path)
    assert torch.backends.cudnn.allow_tf32


# --------------------------------------------------------------- decisions to segments

def decided(*music):
    """One decision of 320 ms per given music probability."""
    return P.Decisions(np.arange(len(music) + 1) * 0.32, np.array([[m, 0.1] for m in music], np.float32))


def segments(decisions, thresholds=(0.5, 0.5), **settings):
    return P.find_segments(decisions, thresholds, **settings)


def test_a_flicker_is_ignored():
    # Music with a dropout of one decision, then a pause with a blip of one decision.
    flicker = decided(*[0.9] * 4, 0.2, *[0.9] * 4, *[0.2] * 4, 0.9, *[0.2] * 4)
    music, pause = segments(flicker)
    assert (music["condition"], music["start_time"], music["end_time"]) == ("music_only", 0.0, 2.88)
    assert (pause["condition"], pause["start_time"], pause["end_time"]) == ("neither", 2.88, 5.76)
    assert music["music_probability"] == round((8 * 0.9 + 0.2) / 9, 4)  # the dropout still counts here
    assert len(segments(flicker, min_duration=0)) == 6


def test_changes_that_can_be_real_are_kept():
    assert len(segments(decided(0.9, 0.9, 0.2, 0.2, 0.9, 0.9))) == 3  # a pause of 0.64 s
    assert len(segments(decided(0.9, 0.2, 0.2, 0.2, 0.9))) == 3  # 0.32 s, cut off by the start and the end


def test_music_and_speech_are_smoothed_on_their_own():
    # Speech stops for one decision, exactly when music starts. Only the speech gap is filled.
    both = P.Decisions(np.arange(7) * 0.32, np.array([[.1, .9], [.1, .9], [.9, .1], [.9, .9], [.9, .9], [.9, .9]]))
    assert [s["condition"] for s in segments(both)] == ["speech_only", "music_and_speech"]


def test_probabilities_are_averaged_over_time():
    # The outer decisions of a window can be longer or shorter than 320 ms.
    segment, = segments(P.Decisions(np.array([0.0, 1.0, 4.0]), np.array([[0.9, 0.0], [0.6, 0.4]])))
    assert (segment["music_probability"], segment["speech_probability"]) == (0.675, 0.3)


def test_a_score_on_the_threshold_counts():
    """The rule that the thresholds were chosen with (train/metrics.py): on means score >= threshold."""
    score = np.float32(0.6153884530067444)
    assert segments(decided(score), (float(score), 0.5))[0]["condition"] == "music_only"
    assert segments(decided(score), (math.nextafter(float(score), 1), 0.5))[0]["condition"] == "neither"


# ------------------------------------------------------------------ predictor and output

def test_the_output_is_plain_json(network, tmp_path):
    path = recording(tmp_path / "a.wav", ("music_only", 2), ("speech_only", 2))
    result = predict(path)
    assert json.loads(json.dumps(result)) == result
    assert list(result) == ["audio_duration", "sample_rate", "thresholds", "predictions"]
    assert [list(s) for s in result["predictions"]] == [["start_time", "end_time", "music_probability",
                                                         "speech_probability", "condition"]] * 2
    detailed = MusicSpeechPredictor().predict(path, include_steps=True)
    assert json.loads(json.dumps(detailed)) == detailed and len(detailed.pop("steps")) == 12  # 4 s / 0.32 s, rounded
    assert detailed == result


def test_thresholds_come_from_the_checkpoint_unless_given(network, tmp_path):
    path = recording(tmp_path / "a.wav", ("music_and_speech", 3))  # the stand-in gives 0.9 for both
    assert predict(path)["thresholds"] == {"music": 0.5, "speech": 0.5}
    result = predict(path, music_threshold=0.95)
    assert result["thresholds"] == {"music": 0.95, "speech": 0.5}
    assert found(result) == [("speech_only", 0.0, 3.0)]


@pytest.mark.parametrize("settings", [{"batch_size": 0}, {"min_duration": -1}, {"min_duration": math.nan},
                                      {"music_threshold": 1.5}, {"speech_threshold": -0.1}])
def test_impossible_settings_are_refused(network, settings):
    with pytest.raises(ValueError, match="must be"):
        MusicSpeechPredictor(**settings)
    assert network.loaded == 0


def test_predict_audio_keeps_the_model(network, tmp_path):
    path, best = recording(tmp_path / "a.wav", ("music_only", 2)), tmp_path / "best.pt"
    best.touch()
    assert found(predict_audio(path, best)) == [("music_only", 0.0, 2.0)]
    assert len(predict_audio(path, best, include_steps=True)["steps"]) == 6
    assert network.loaded == 1
    assert predict_audio(path, best, speech_threshold=0.7)["thresholds"]["speech"] == 0.7
    assert network.loaded == 2


def test_an_output_in_another_layout_is_refused():
    frames = np.repeat(np.random.default_rng(0).random((2, 32, 2), np.float32), 32, axis=1)[:, :1001]
    np.testing.assert_array_equal(MusicSpeechPredictor._steps(frames), frames[:, :992:32])
    broken = frames.copy()
    broken[1, 500, 0] = np.nan
    for bad, message in ((broken, "not numbers"), (np.roll(frames, 1, axis=1), "laid out differently"),
                         (frames[:, :-1], "laid out differently"), (frames[..., [0, 1, 1]], "laid out differently")):
        with pytest.raises(RuntimeError, match=message):
            MusicSpeechPredictor._steps(bad)


def test_command_line(network, tmp_path, capsys):
    path, out = recording(tmp_path / "a.wav", ("music_only", 2), ("neither", 12)), tmp_path / "a.json"
    cli.main([str(path), "--steps"])
    assert json.loads(capsys.readouterr().out) == MusicSpeechPredictor().predict(path, include_steps=True)
    cli.main([str(path), "--out", str(out), "--batch-size", "1", "--speech-threshold", "0.7", "--min-duration", "0"])
    assert json.loads(out.read_text("utf-8")) == predict(path, speech_threshold=0.7)
    said = capsys.readouterr()
    assert said.out == "" and "a.json" in said.err
    with pytest.raises(SystemExit) as stop:
        cli.main([str(tmp_path / "nothing.wav")])
    said = capsys.readouterr()
    assert stop.value.code == 1 and said.out == "" and said.err.startswith("error: audio file not found")


def test_command_line_with_a_hindi_file_name(network, tmp_path, monkeypatch):
    """When output goes to a file or to another program, Windows gives it an encoding without these letters."""
    for name, errors in (("stdout", "strict"), ("stderr", "backslashreplace")):
        monkeypatch.setattr(sys, name, io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors=errors))
    path, out = recording(tmp_path / "गाना.wav", ("music_only", 2)), tmp_path / "गाना.json"
    cli.main([str(path), "--out", str(out)])
    assert json.loads(out.read_text("utf-8")) == predict(path)


# ------------------------------------------------------------------------ reading audio

def load(path):
    return np.concatenate(list(A.load_32k(path)))


def ffmpeg(*arguments):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, arguments)], check=True, stdin=subprocess.DEVNULL)


def beep(path):
    """12 s of silence with a beep from 5 to 6 s."""
    t = np.arange(12 * 48000) / 48000
    sf.write(path, np.where((t >= 5) & (t < 6), 0.5 * np.sin(2 * np.pi * 440 * t), 0.0), 48000)
    return path


def beeps(path):
    """When the beeps start, in seconds."""
    loud = np.flatnonzero(np.abs(load(path)) > 0.1)
    return loud[np.diff(loud, prepend=-SR) > SR // 4] / SR


def test_audio_is_prepared_as_in_training(tmp_path):
    audio = np.random.default_rng(0).uniform(-0.5, 0.5, (25 * 16000 + 7, 2))
    sf.write(tmp_path / "a.flac", audio, 16000)
    source = {"root": "here", "path": "a.flac", "frames": len(audio)}
    expected = mix._read_32k({"roots": {"here": str(tmp_path)}}, source, 0, len(audio))
    np.testing.assert_array_equal(load(tmp_path / "a.flac"), expected.astype(np.float32))


@pytest.mark.parametrize("rate", [8000, 11025, 16000, 22050, 32000, 44100, 48000, 96000])
def test_resampling_in_pieces_changes_nothing(rate):
    rng = np.random.default_rng(rate)
    audio = rng.standard_normal(3 * rate + 17).astype(np.float32)
    pieces = np.split(audio, np.sort(rng.integers(0, len(audio), 6)))
    got = np.concatenate(list(A.resample(iter(pieces), rate)))
    np.testing.assert_array_equal(got, audio if rate == SR else resample_poly(audio, SR, rate))


@needs_ffmpeg
def test_both_decoders_give_the_same_samples(tmp_path):
    sf.write(tmp_path / "a.wav", np.random.default_rng(0).uniform(-0.5, 0.5, (3 * 44100, 2)), 44100)
    ffmpeg("-i", tmp_path / "a.wav", "-c:a", "alac", tmp_path / "a.m4a")  # lossless, and not known to soundfile
    np.testing.assert_array_equal(load(tmp_path / "a.m4a"), load(tmp_path / "a.wav"))


@needs_ffmpeg
def test_an_mp3_that_does_not_say_how_long_it_is(tmp_path):
    """Noise takes more bytes than silence, so soundfile would expect the end much too early."""
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, 10 * 48000)
    sf.write(tmp_path / "a.wav", np.concatenate([noise, np.zeros(30 * 48000), sf.read(beep(tmp_path / "b.wav"))[0]]),
             48000)
    path = tmp_path / "a.mp3"
    ffmpeg("-i", tmp_path / "a.wav", "-q:a", 2, "-write_xing", 0, path)
    assert sf.info(path).duration < 20  # otherwise this would test nothing
    assert len(load(path)) / SR == pytest.approx(52, abs=0.1)
    assert beeps(path) == pytest.approx([0, 45], abs=0.06)


@needs_ffmpeg
def test_an_ogg_with_two_recordings(tmp_path):
    """Saved radio streams look like this. soundfile would read only the first one."""
    path = tmp_path / "a.ogg"
    ffmpeg("-i", beep(tmp_path / "a.wav"), "-c:a", "libvorbis", path)
    path.write_bytes(path.read_bytes() * 2)
    assert sf.info(path).duration == pytest.approx(12, abs=0.1)  # otherwise this would test nothing
    assert len(load(path)) / SR == pytest.approx(24, abs=0.1)
    assert beeps(path) == pytest.approx([5, 17], abs=0.06)


@needs_ffmpeg
def test_times_in_a_video_count_from_its_start(tmp_path):
    late = ["-f", "lavfi", "-i", "color=s=64x64:r=10:d=15", "-itsoffset", 2, "-i", beep(tmp_path / "a.wav")]
    ffmpeg(*late, "-c:v", "mpeg4", tmp_path / "a.mp4")
    assert beeps(tmp_path / "a.mp4") == pytest.approx([7], abs=0.06)
    # A piece of a stream, whose clock does not start at 0; and two of them in one file.
    ffmpeg(*late, "-c:v", "mpeg2video", "-c:a", "aac", "-output_ts_offset", 5000, tmp_path / "a.ts")
    assert beeps(tmp_path / "a.ts") == pytest.approx([7], abs=0.06)
    (tmp_path / "b.ts").write_bytes((tmp_path / "a.ts").read_bytes() * 2)
    assert beeps(tmp_path / "b.ts") == pytest.approx([7, 22], abs=0.06)


def test_files_that_cannot_be_used(tmp_path):
    with pytest.raises(FileNotFoundError, match="audio file not found"):
        load(tmp_path / "nothing.wav")
    sf.write(tmp_path / "empty.wav", np.zeros(0), SR)
    with pytest.raises(AudioError, match="contains no audio"):
        load(tmp_path / "empty.wav")
    sf.write(tmp_path / "nan.wav", np.array([0.1, np.nan, 0.1]), SR, subtype="FLOAT")
    with pytest.raises(AudioError, match="not numbers"):
        load(tmp_path / "nan.wav")
    sf.write(tmp_path / "cut.flac", np.random.default_rng(0).uniform(-0.5, 0.5, 5 * SR), SR)
    (tmp_path / "cut.flac").write_bytes((tmp_path / "cut.flac").read_bytes()[:200_000])
    with pytest.raises(AudioError, match="is damaged"):
        load(tmp_path / "cut.flac")


@needs_ffmpeg
def test_files_that_ffmpeg_cannot_use(tmp_path):
    (tmp_path / "notes.txt").write_text("not a sound")
    with pytest.raises(AudioError, match="cannot be decoded"):
        load(tmp_path / "notes.txt")
    ffmpeg("-f", "lavfi", "-i", "color=s=64x64:d=1", "-c:v", "mpeg4", tmp_path / "silent.mp4")
    with pytest.raises(AudioError, match="no audio track"):
        load(tmp_path / "silent.mp4")


def test_without_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(A.shutil, "which", lambda name: None)
    assert len(load(recording(tmp_path / "a.wav", ("neither", 1)))) == SR
    (tmp_path / "a.mp4").write_bytes(b"something soundfile does not know")
    with pytest.raises(AudioError, match="needs the program ffmpeg"):
        load(tmp_path / "a.mp4")


# -------------------------------------------------------------------- loading the model

def checkpoint(path, **changes):
    """A small file like best.pt, but without weights."""
    torch.save({"format": L.CHECKPOINT_FORMAT, "model": {},
                "meta": {"val": {"threshold": 0.6, "speech_threshold": 0.4}}, **changes}, path)
    return path


class Dangerous:
    """Unpickling this makes a folder. Any other command would be just as easy."""

    def __init__(self, folder):
        self.folder = folder

    def __reduce__(self):
        return os.mkdir, (self.folder,)


@pytest.mark.parametrize("changes, message", [
    ({"format": None}, "not a fine-tuned"),  # for example the original PANNs file
    ({"meta": {}}, "no validated thresholds"),  # last.pt, which is for resuming training
    ({"meta": {"val": {"threshold": 0.6, "speech_threshold": 4.0}}}, "impossible thresholds"),
    ({}, "do not fit our CNN14"),
])
def test_other_checkpoints_are_refused(tmp_path, changes, message):
    with pytest.raises(CheckpointError, match=message):
        L.load_model(checkpoint(tmp_path / "a.pt", **changes), "cpu")


def test_a_checkpoint_cannot_run_code(tmp_path):
    folder = tmp_path / "made by the checkpoint"
    with pytest.raises(CheckpointError, match="cannot be read"):
        L.load_model(checkpoint(tmp_path / "a.pt", extra=Dangerous(str(folder))), "cpu")
    assert not folder.exists()
    (tmp_path / "b.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError, match="cannot be read"):
        L.load_model(tmp_path / "b.pt", "cpu")


def test_where_the_checkpoint_comes_from(tmp_path, monkeypatch):
    monkeypatch.delenv(L.CHECKPOINT_VARIABLE, raising=False)
    with pytest.raises(CheckpointError, match=L.CHECKPOINT_VARIABLE):
        L.find_checkpoint()
    first, second = checkpoint(tmp_path / "1.pt"), checkpoint(tmp_path / "2.pt")
    monkeypatch.setenv(L.CHECKPOINT_VARIABLE, str(first))
    assert L.find_checkpoint() == first.resolve()
    assert L.find_checkpoint(second) == second.resolve()
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        L.find_checkpoint(tmp_path / "3.pt")


def test_choice_of_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert (L.pick_device().type, L.pick_device("cpu").type) == ("cuda", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert L.pick_device().type == "cpu"
    with pytest.raises(RuntimeError, match="no NVIDIA GPU"):
        L.pick_device("cuda")


# ------------------------------------------------------------------ next to the training

def test_same_conventions_as_the_training_code():
    """They are written down again in inference/, which must not depend on train/."""
    assert L.CHECKPOINT_FORMAT == detector.FORMAT
    assert (L.OUTPUTS.index("music"), L.OUTPUTS.index("speech")) == (mix.MUSIC, mix.SPEECH)
    assert (A.SAMPLE_RATE, A.WINDOW, A.STEPS) == (mix.SAMPLE_RATE, mix.CLIP_SAMPLES, mix.N_STEPS)
    assert A.STEP == mix.FRAMES_PER_STEP * mix.HOP
    assert P.MIN_DURATION == mix.MAX_PAUSE_FRAMES * mix.HOP / mix.SAMPLE_RATE


def test_inference_does_not_use_the_training_code():
    package = Path(A.__file__).parents[1]
    files = [*(package / "inference").glob("*.py"), *(package / "model").glob("*.py")]
    assert len(files) > 8
    for file in files:
        for node in ast.walk(ast.parse(file.read_text("utf-8"))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [getattr(node, "module", None) or "", *(alias.name for alias in node.names)]
                assert not any("train" in name.split(".") for name in names), f"{file.name}, line {node.lineno}"


# --------------------------------------------------- the trained checkpoint on real sounds

@pytest.fixture(scope="module")
def trained():
    return MusicSpeechPredictor(CHECKPOINT, "cpu")


@pytest.fixture(scope="module")
def truth():
    """Clip name -> bool [1000, 2]: is there music, and speech, in each 10 ms?"""
    labels = {}
    for clip in json.loads((VAL / "set.json").read_text("utf-8"))["clips"]:
        on = np.zeros((1001, 2), dtype=bool)
        for column, key in enumerate(("music_frames", "speech_frames")):
            for a, b in clip[key]:
                on[a:b, column] = True
        labels[Path(clip["file"]).stem] = on[:1000]
    return labels


def agreement(result, on):
    """The share of the time with the right answer, for music and for speech."""
    middles = (np.arange(len(on)) + 0.5) / 100
    said = np.zeros_like(on)
    for condition, start, end in found(result):
        said[(middles >= start) & (middles < end)] = {v: k for k, v in P.CONDITIONS.items()}[condition]
    return (said == on).mean(axis=0)


@needs_checkpoint
def test_the_trained_checkpoint_is_loaded_unchanged(trained):
    content = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state = trained.model.state_dict()
    assert state.keys() == content["model"].keys()
    assert all(torch.equal(state[name], weights) for name, weights in content["model"].items())
    chosen = content["meta"]["val"]
    assert trained.thresholds == (chosen["threshold"], chosen["speech_threshold"])
    assert not trained.model.training and not any(p.requires_grad for p in trained.model.parameters())


@needs_checkpoint
@needs_clips
def test_same_scores_as_the_training_code(trained):
    clip = VAL / "music_equal_0000.wav"
    audio = torch.from_numpy(sf.read(clip, dtype="float32")[0])[None]
    with torch.inference_mode():
        expected = detector.load_detector(CHECKPOINT, "cpu").scores(audio)[0].numpy()
    np.testing.assert_allclose(trained.decisions(clip).probabilities, expected[:992:32], rtol=0, atol=1e-6)


@needs_checkpoint
def test_silence_is_neither(trained, tmp_path):
    sf.write(tmp_path / "a.wav", np.zeros(12 * SR), SR)
    assert found(trained.predict(tmp_path / "a.wav")) == [("neither", 0.0, 12.0)]


@needs_checkpoint
@needs_clips
@pytest.mark.parametrize("clip, conditions", [
    ("speech_only_0000", {"neither", "speech_only"}),
    ("speech_only_0001", {"neither", "speech_only"}),
    # The first two of these clips whose songs have no singing. Like all music in training they have
    # background noise; see test_clean_music_is_not_speech for music without it.
    ("music_quiet_alone_0000", {"neither", "music_only"}),
    ("music_quiet_alone_0005", {"neither", "music_only"}),
    # In these two the speaker pauses while the music plays, so all four are right at some time.
    ("music_equal_0000", {"neither", "music_only", "speech_only", "music_and_speech"}),
    ("music_louder_0000", {"neither", "music_only", "speech_only", "music_and_speech"}),
    ("noise_only_0000", {"neither"}),
    ("noise_only_0001", {"neither"}),
])
def test_real_sounds(trained, truth, clip, conditions):
    assert conditions == {P.CONDITIONS[bool(music), bool(speech)] for music, speech in truth[clip]}
    result = trained.predict(VAL / f"{clip}.wav")
    assert {s["condition"] for s in result["predictions"]} <= conditions
    assert agreement(result, truth[clip]).min() > 0.85


@needs_checkpoint
@needs_clips
@pytest.mark.parametrize("clip, seconds, condition", [("speech_only_0003", 1, "speech_only"),
                                                      ("music_equal_0005", 3, "music_and_speech")])
def test_a_short_real_clip(trained, tmp_path, clip, seconds, condition):
    audio, rate = sf.read(VAL / f"{clip}.wav", frames=seconds * SR, dtype="float32")
    sf.write(tmp_path / "a.wav", audio, rate, subtype="FLOAT")
    result = trained.predict(tmp_path / "a.wav")
    assert result["audio_duration"] == seconds
    assert max(result["predictions"], key=lambda s: s["end_time"] - s["start_time"])["condition"] == condition


LONG = ["speech_only_0000", "music_equal_0000", "noise_only_0000", "music_louder_0000",
        "music_quiet_alone_0000", "speech_only_0001", "music_much_quieter_0000", "noise_only_0001"]


@pytest.fixture(scope="module")
def long_recording(tmp_path_factory):
    """80 s: speech, music, both and noise after each other."""
    path = tmp_path_factory.mktemp("long") / "a.wav"
    sf.write(path, np.concatenate([sf.read(VAL / f"{clip}.wav", dtype="float32")[0] for clip in LONG]), SR,
             subtype="FLOAT")
    return path


@pytest.fixture(scope="module")
def long_answer(trained, long_recording):
    return trained.predict(long_recording, include_steps=True)


@needs_checkpoint
@needs_clips
def test_a_long_real_recording(long_answer, truth):
    assert long_answer["audio_duration"] == 80.0
    assert agreement(long_answer, np.concatenate([truth[clip] for clip in LONG])).min() > 0.85


@needs_checkpoint
@needs_clips
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no NVIDIA GPU")
def test_the_gpu_gives_the_same_answer(long_answer, long_recording):
    torch.cuda.reset_peak_memory_stats()
    predictor = MusicSpeechPredictor(CHECKPOINT)
    assert predictor.device.type == "cuda" and next(predictor.model.parameters()).is_cuda
    for predictor.batch_size in (8, 3):
        result = predictor.predict(long_recording, include_steps=True)
        assert found(result) == found(long_answer)
        for name in ("music_probability", "speech_probability"):
            np.testing.assert_allclose([s[name] for s in result["steps"]], [s[name] for s in long_answer["steps"]],
                                       rtol=0, atol=2e-4)  # they are rounded to 4 digits
    assert torch.cuda.max_memory_allocated() < 4e9  # it has to fit on a card with 6 GB, next to the screen


@needs_checkpoint
def test_clean_music_is_not_speech(trained, tmp_path):
    """The first model (runs/ft1) failed this: it took any clean background for speech."""
    if not SPLITS.is_file():
        pytest.skip("datasets not downloaded")
    splits = json.loads(SPLITS.read_text("utf-8"))
    song = next(s for s in splits["val"]["music"] if not s["has_vocals"])
    audio, rate = sf.read(Path(splits["roots"][song["root"]]) / song["path"], start=20 * 16000, frames=10 * 16000)
    sf.write(tmp_path / "song.wav", audio, rate)
    assert found(trained.predict(tmp_path / "song.wav")) == [("music_only", 0.0, 10.0)]
