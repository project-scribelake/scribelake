"""Stage 2: right/wrong labels, the measures, and fitting apart from scoring. No downloads."""

import json
import math

import numpy as np
import pytest
import soundfile as sf
import torch

from scribelake_voice.model.heads import ConfidenceHead, load_head, log_odds
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import ArchOptions, ModelDimensions, Whisper
from scribelake_voice.train import confidence
from scribelake_voice.train.confidence import (
    CONDITIONS, Words, auroc, auroc_difference, background_clip, background_kinds, decode_clip, decode_set, ece,
    false_music_rate, fit_scale_and_shift, fit_temperature, invented_words, label_words, random_span,
    refuse_test_folders, set_level, speech_clip, tag_scores, word_error_rate, words_per_minute, worst_examples,
)
from scribelake_voice.train.data import SAMPLE_RATE, LibriSpeech, NoiseSources, SoundFolder
from scribelake_voice.train.finetune import save_checkpoint

TINY = ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2, n_audio_layer=1,
                       n_vocab=51864, n_text_ctx=448, n_text_state=32, n_text_head=8, n_text_layer=6)


def tiny(tag_head=True):
    torch.manual_seed(0)
    model = Whisper(TINY, ArchOptions(tag_head=tag_head))
    torch.nn.init.normal_(model.decoder.positional_embedding, std=0.5)
    return model.eval()


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Three small LibriSpeech-like folders, one file of music and noise per set, and a tiny checkpoint."""
    base, rng = tmp_path_factory.mktemp("conf"), np.random.default_rng(0)
    for folder in ("train-clean", "dev-clean", "test-clean"):
        chapter = base / folder / "1" / "2"
        chapter.mkdir(parents=True)
        lines = []
        for k in range(30):
            wave = 0.1 * rng.standard_normal(int(rng.uniform(1.0, 2.0) * SAMPLE_RATE))
            sf.write(str(chapter / f"1-2-{k:04d}.flac"), wave.astype(np.float32), SAMPLE_RATE)
            lines.append(f"1-2-{k:04d} HELLO WORLD NUMBER {k}")
        (chapter / "1-2.trans.txt").write_text("\n".join(lines))
        for kind in ("music", "noise"):
            sounds = base / f"{kind}-{folder.split('-')[0]}"
            sounds.mkdir()
            wave = 0.1 * rng.standard_normal(SAMPLE_RATE)
            sf.write(str(sounds / f"{kind}-{folder}.wav"), wave.astype(np.float32), SAMPLE_RATE)
    save_checkpoint(tiny(), base / "model.pt", {"length_mode": "variable"})
    return base


# -- right or wrong --------------------------------------------------------
@pytest.mark.parametrize("reference, words, expected", [
    ("the cat sat", [" The", " cat", " sat."], [True, True, True]),
    ("the cat sat on the mat", [" the", " cat", " sad", " on", " the", " big", " mat"],
     [True, True, False, True, True, False, True]),                       # sad: changed, big: invented
    ("the cat sat on the mat", [" the", " cat", " on", " the", " mat"], [True] * 5),  # sat: missed, no label
    ("a well known fact", [" a", " well-known", " fact"], [True, True, True]),
    ("a well known fact", [" a", " well-nown", " fact"], [True, False, True]),        # half right is wrong
    ("yes i do", [" yes", " -", " I", " do"], [True, None, True, True]),              # a dash is not a word
    ("i am here", [" 'I", " am", " here,'"], [True, True, True]),                     # quote marks do not count
    ("the boys' hats don't fit", [" the", " boys'", " hats", " don't", " fit"], [True] * 5),
    ("", [" you", " you"], [False, False]),                                           # nothing was said
    ("hello", [], []),
    ("hello", [" ..."], [None]),
])
def test_label_words(reference, words, expected):
    assert label_words(reference, words) == expected


# -- measures, by hand -----------------------------------------------------
def test_auroc_by_hand():
    # right: 0.9 and 0.4, wrong: 0.8 and 0.4. Pairs won: 1, 1, 0 and a tie (0.5) -> 2.5 / 4
    assert auroc([0.9, 0.8, 0.4, 0.4], [1, 0, 1, 0]) == pytest.approx(0.625)
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert auroc([0.5] * 4, [1, 0, 1, 0]) == 0.5
    assert math.isnan(auroc([0.1, 0.2], [1, 1]))


def test_auroc_equals_counting_all_pairs_and_ignores_temperature():
    rng = np.random.default_rng(0)
    score, right = rng.integers(0, 20, 200) / 20, rng.random(200) < 0.7
    pairs = np.sign(score[right][:, None] - score[~right][None])
    assert auroc(score, right) == pytest.approx((pairs + 1).mean() / 2)
    assert auroc(1 / (1 + np.exp(-score / 3)), right) == pytest.approx(auroc(score, right))
    assert auroc(-score, ~right) == pytest.approx(auroc(score, right))  # same number for finding errors


def test_ece_by_hand():
    # 0.9-1.0: said 0.95, half were right -> gap 0.45 for 2 of 4 words
    # 0.8-0.9: said 0.85, right -> 0.15 for 1 word.  0.1-0.2: said 0.15, wrong -> 0.15 for 1 word
    assert ece([0.95, 0.95, 0.85, 0.15], [1, 0, 1, 0]) == pytest.approx(0.45 / 2 + 0.15 / 4 + 0.15 / 4)
    assert ece([1.0, 1.0, 0.0], [1, 1, 0]) == 0.0
    assert ece([0.75] * 4, [1, 1, 1, 0]) == 0.0
    # gaps in opposite directions inside one group cancel, in different groups they do not
    assert ece([0.5, 0.5], [1, 0]) == 0.0
    assert ece([0.4, 0.6], [1, 0]) == pytest.approx(0.6)


def test_temperature_by_hand():
    # All scores are 2 and 3 of 4 are right: sigmoid(2 / T) must be 0.75, so T = 2 / ln 3
    assert fit_temperature([2.0] * 4, [1, 1, 1, 0]) == pytest.approx(2 / math.log(3), abs=1e-6)


def test_temperature_undoes_overconfidence():
    rng = np.random.default_rng(1)
    honest = rng.normal(1, 1.5, 20000)
    right = rng.random(20000) < 1 / (1 + np.exp(-honest))
    boasting = 3 * honest
    t = fit_temperature(boasting, right)
    assert t == pytest.approx(3, rel=0.05)
    before, after = (ece(1 / (1 + np.exp(-boasting / x)), right) for x in (1, t))
    assert after < 0.02 < before
    assert fit_temperature([1.0, 2.0], [1, 1]) == pytest.approx(0.01)  # never wrong: stops at the limit


def test_scale_and_shift_by_hand():
    # Score 0: 1 of 4 right. Score 2: 3 of 4 right. The line goes through both: b = -ln 3, 2a + b = ln 3.
    a, b = fit_scale_and_shift([0.0] * 4 + [2.0] * 4, [1, 0, 0, 0, 1, 1, 1, 0])
    assert a == pytest.approx(math.log(3), abs=1e-4) and b == pytest.approx(-math.log(3), abs=1e-4)
    a, b = fit_scale_and_shift([-1.0, 1.0, 2.0], [0, 1, 1])  # perfectly separated: large, but finite
    assert 1 < a < 1000 and math.isfinite(b)


def test_a_shift_needs_more_than_a_temperature():
    rng = np.random.default_rng(3)
    honest = rng.normal(0, 2, 20000)
    right = rng.random(20000) < 1 / (1 + np.exp(-honest))
    too_high = 2 * honest + 3
    a, b = fit_scale_and_shift(too_high, right)
    assert a == pytest.approx(0.5, abs=0.03) and b == pytest.approx(-1.5, abs=0.1)
    t = fit_temperature(too_high, right)
    assert ece(1 / (1 + np.exp(-(a * too_high + b))), right) < 0.02 < ece(1 / (1 + np.exp(-too_high / t)), right)


def one_clip(right, written="a b", **more):
    n = len(right)
    return {"name": "c", "condition": "clean", "seconds": 5, "reference": "a b", "written": written,
            "words": ["w"] * n, "right": torch.tensor(right, dtype=torch.bool), "state": torch.zeros(n, 8).half(),
            "probability": torch.full((n,), 0.7), "tags": None, "tag_counts": None, **more}


def test_auroc_difference_and_its_range():
    rng = np.random.default_rng(0)
    clips = [one_clip(rng.random(10) < 0.7) for _ in range(60)]
    right = np.concatenate([c["right"].numpy() for c in clips])
    good, poor = right + rng.normal(0, 0.5, 600), right + rng.normal(0, 3, 600)
    d = auroc_difference(clips, good, poor)
    assert d["difference"] == pytest.approx(auroc(good, right) - auroc(poor, right), abs=1e-12)
    assert 0 < d["low"] < d["difference"] < d["high"]
    assert d == auroc_difference(clips, good, poor)  # seeded
    assert auroc_difference(clips, good, good) == {"difference": 0.0, "low": 0.0, "high": 0.0}
    same = auroc_difference(clips, right + rng.normal(0, 3, 600), poor)
    assert same["low"] < 0 < same["high"]
    assert math.isnan(auroc_difference([one_clip([True])], [0.5], [0.5])["low"])


def test_range_is_wider_when_words_of_a_clip_go_wrong_together():
    """Drawing words instead of clips would hide that ten words of one clip are not ten experiments."""
    rng = np.random.default_rng(1)
    whole = np.repeat(rng.random(60) < 0.5, 10)  # a clip is all right or all wrong, and scored as a whole
    first, second = (np.repeat(whole[::10] + rng.normal(0, 1, 60), 10) for _ in range(2))
    by_clip = auroc_difference([one_clip(whole[i : i + 10]) for i in range(0, 600, 10)], first, second)
    by_word = auroc_difference([one_clip(whole[i : i + 1]) for i in range(600)], first, second)
    assert by_clip["high"] - by_clip["low"] > 2 * (by_word["high"] - by_word["low"])


def test_tag_scores_and_false_music():
    # rows: hit, false alarm, miss; columns: speech, music, noise
    clips = [{"condition": "clean", "frames": 100, "tag_counts": torch.tensor([[90, 0, 0], [0, 5, 0], [10, 0, 0]])},
             {"condition": "music 0dB", "frames": 100,
              "tag_counts": torch.tensor([[100, 40, 0], [0, 15, 0], [0, 10, 0]])}]
    s = tag_scores(clips)
    assert s["speech"]["f1"] == pytest.approx(2 * 190 / (2 * 190 + 10))
    assert s["music"]["f1"] == pytest.approx(2 * 40 / (2 * 40 + 20 + 10))
    assert s["music"]["share_of_frames"] == pytest.approx(0.25) and s["music"]["always_on_f1"] == pytest.approx(0.4)
    assert math.isnan(s["noise"]["f1"])
    assert false_music_rate(clips) == pytest.approx(5.0)  # the clean clip only


def test_invented_words_and_wer():
    silent = [{"seconds": 20, "written": "you you you", "reference": ""},
              {"seconds": 40, "written": "", "reference": ""}]
    assert words_per_minute(silent) == pytest.approx(3.0)
    clips = [{"reference": "a b c d", "written": "a x c d"}, {"reference": "e", "written": "e"}]
    assert word_error_rate(clips) == pytest.approx(20.0)


def test_invented_words_per_kind():
    clips = [one_clip([False], "you", condition="noise only", seconds=20),
             one_clip([False] * 3, "you and me", condition="noise only", seconds=40),
             one_clip([], "", condition="music only", seconds=60),
             one_clip([False] * 200, "no " * 200, condition="music only", seconds=60)]
    score = np.concatenate([[0.4], [0.1, 0.2, 0.3], [0.9] * 200])
    found = invented_words(clips, {"head": score})
    noise, music = found["noise only"], found["music only"]
    assert noise["words_per_minute"] == pytest.approx(4.0) and noise["clips_with_several_words_percent"] == 50.0
    assert noise["mean_confidence"]["head"] == pytest.approx(0.25)
    assert (music["clips"], music["looping_clips"], music["clips_with_several_words_percent"]) == (2, 1, 50.0)
    assert music["mean_confidence"]["head"] == pytest.approx(0.9)
    assert math.isnan(music["mean_confidence_without_loops"]["head"])  # nothing else was written


def test_worst_examples_one_per_clip_worst_first():
    def clip(name, right):
        return {"name": name, "condition": "clean", "reference": "", "written": "", "words": ["a", "b"][: len(right)],
                "right": torch.tensor(right, dtype=torch.bool), "probability": torch.full((len(right),), 0.5)}

    clips = [clip("first", [True, False]), clip("empty", []), clip("second", [False, False])]
    found = worst_examples(clips, np.array([0.9, 0.6, 0.95, 0.99]), n=5)
    assert [(e["clip"], e["word"], e["confidence"]) for e in found] == [("second", "b", 0.99), ("first", "b", 0.6)]


# -- clips -----------------------------------------------------------------
def test_speech_clips_hit_their_loudness_inside_their_span(data):
    ds = LibriSpeech(data / "train-clean")
    sources = NoiseSources(dataset=ds)
    assert {("noise", 0), ("noise", -5), ("music", 0), ("music", -5)} <= set(CONDITIONS)
    for k, (kind, snr) in enumerate(CONDITIONS):
        clip, original = speech_clip(ds, sources, k, k, [0, 0]), ds.audio(k)
        assert clip.speech == [(0, len(original))] and clip.text == ds.texts[k]
        assert np.array_equal(clip.audio, speech_clip(ds, sources, k, k, [0, 0]).audio)
        if snr is None:
            assert np.array_equal(clip.audio, original) and not clip.music and not clip.noise
            continue
        (start, end), = getattr(clip, kind)
        added = clip.audio.astype(np.float64) - original
        assert not added[:start].any() and not added[end:].any()
        got = 10 * np.log10(np.mean(original.astype(np.float64) ** 2) / np.mean(added[start:end] ** 2))
        assert got == pytest.approx(snr, abs=0.6)  # not exact: loud samples are clipped at 1


def test_background_clips_have_sound_and_no_text():
    kinds = background_kinds(NoiseSources())
    for k, tag in enumerate(("music", "noise", "music")):
        clip = background_clip(kinds, k, [0, 0])
        assert clip.condition == f"{tag} only" and clip.text == "" and clip.speech == []
        assert getattr(clip, tag) == [(0, len(clip.audio))] and 10 <= len(clip.audio) / SAMPLE_RATE <= 30
        assert -41 < 10 * np.log10(np.mean(clip.audio.astype(np.float64) ** 2)) < -9


def test_no_voices_in_clips_without_speech(data):
    ds = LibriSpeech(data / "train-clean")
    ds.audio = lambda i: pytest.fail("babble is made of real voices")
    kinds = background_kinds(NoiseSources(dataset=ds))
    for k in range(1, 60, 2):
        assert background_clip(kinds, k, [0, 0]).condition == "noise only"


def test_music_with_singing_is_kept_apart(tmp_path):
    (tmp_path / "music").mkdir()
    for name, value in (("song", 0.1), ("piano", 0.2)):
        sf.write(str(tmp_path / "music" / f"{name}.wav"), np.full(SAMPLE_RATE, value, dtype=np.float32), SAMPLE_RATE)
    lists = {"train": {"music": [{"path": "fma/song.wav", "has_vocals": True}]}, "test": {"music": []},
             "val": {"music": [{"path": "fma/piano.wav", "has_vocals": False}]}}
    (tmp_path / "splits.json").write_text(json.dumps(lists))
    sources = NoiseSources(music_dir=SoundFolder(tmp_path / "music"))
    kinds = background_kinds(sources, str(tmp_path / "splits.json"))
    assert list(kinds) == ["music without singing", "music with singing", "noise only"]
    assert [[f.stem for f in kinds[k][1].music_dir.files] for k in list(kinds)[:2]] == [["piano"], ["song"]]
    clips = [background_clip(kinds, k, [0, 0]) for k in range(6)]
    assert [c.condition for c in clips] == list(kinds) * 2 and clips[1].music and clips[2].noise
    assert len(sources.music_dir.files) == 2  # the folder itself is unchanged
    assert list(background_kinds(sources)) == ["music only", "noise only"]
    lists["val"]["music"] = []
    (tmp_path / "splits.json").write_text(json.dumps(lists))
    with pytest.raises(SystemExit, match="piano.wav"):
        background_kinds(sources, str(tmp_path / "splits.json"))


def test_level_and_span():
    rng = np.random.default_rng(0)
    out = set_level((0.1 * rng.standard_normal(16000)).astype(np.float32), -30)
    assert 10 * np.log10(np.mean(out.astype(np.float64) ** 2)) == pytest.approx(-30, abs=1e-3)
    assert not set_level(np.zeros(100, dtype=np.float32), -30).any()
    for _ in range(200):
        start, end = random_span(1000, rng)
        assert 0 <= start < end <= 1000 and end - start >= 200


# -- decoding and its cache ------------------------------------------------
def test_decode_clip_shapes(data):
    ds = LibriSpeech(data / "train-clean")
    clip = speech_clip(ds, NoiseSources(dataset=ds), 0, 1, [0, 0])
    with_tags = decode_clip(tiny(), get_tokenizer(), clip, True, "cpu")
    n = len(with_tags["words"])
    assert n > 0 and with_tags["condition"] == "noise 10dB" and with_tags["reference"] == "hello world number 0"
    assert with_tags["state"].shape == (n, 32) and with_tags["state"].dtype == torch.float16
    assert with_tags["probability"].shape == with_tags["right"].shape == (n,) and with_tags["tags"].shape == (n, 3)
    assert with_tags["frames"] == (len(clip.audio) // 160 + 1) // 2
    assert (with_tags["tag_counts"].sum(0) <= with_tags["frames"]).all()

    padded = decode_clip(tiny(), get_tokenizer(), clip, False, "cpu")
    assert padded["frames"] == with_tags["frames"]  # padding is never counted
    model = tiny()
    model.tag_head = None
    without = decode_clip(model, get_tokenizer(), clip, True, "cpu")
    assert without["tags"] is None and without["tag_counts"] is None and without["written"] == with_tags["written"]


def test_cache_continues_and_never_mixes_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(confidence, "SAVE_EVERY", 2)
    seen = []

    def decode(k):
        seen.append(k)
        if len(seen) == 4:
            raise KeyboardInterrupt
        return {"clip": k, "x": torch.tensor([k])}

    with pytest.raises(KeyboardInterrupt):
        decode_set("train", lambda k: k, 5, decode, {"seed": 0}, tmp_path)
    clips = decode_set("train", lambda k: k, 5, decode, {"seed": 0}, tmp_path)
    assert seen == [0, 1, 2, 3, 2, 3, 4] and [c["clip"] for c in clips] == [0, 1, 2, 3, 4]
    assert [c["clip"] for c in decode_set("train", lambda k: k, 3, decode, {"seed": 0}, tmp_path)] == [0, 1, 2]
    assert len(seen) == 7  # read from disk
    decode_set("train", lambda k: k, 1, decode, {"seed": 1}, tmp_path)
    assert seen[7:] == [0] and len(list(tmp_path.glob("*.pt"))) == 2


# -- the two steps ---------------------------------------------------------
def fake_decode(model, tok, clip, variable, device, allow_silence=False):
    """Words whose first state number says how likely they are right; `probability` knows less."""
    rng = np.random.default_rng(len(clip.audio))
    n = 40 if clip.text else 0 if allow_silence else 1
    state = rng.standard_normal((n, 32)).astype(np.float32)
    chance = 1 / (1 + np.exp(-(1.5 + 3 * state[:, 0]))) if clip.text else np.zeros(n)
    hint = 1.5 + state[:, 0] + 2 * rng.standard_normal(n)
    return {"name": clip.name, "condition": clip.condition, "seconds": len(clip.audio) / SAMPLE_RATE,
            "reference": clip.text, "written": clip.text or "you" * n, "words": ["w"] * n,
            "right": torch.from_numpy(rng.random(n) < chance), "state": torch.from_numpy(state).half(),
            "probability": torch.from_numpy(1 / (1 + np.exp(-3 * hint))).float(),
            "tags": torch.from_numpy(rng.random((n, 3))).float(),
            "tag_counts": torch.ones(3, 3, dtype=torch.long), "frames": 50}


def test_results_with_and_without_loops_side_by_side(capsys, tmp_path):
    head, baseline = ConfidenceHead(n_state=8, use_tags=False), {"temperature": 1.0, "scale": 1.0, "shift": 0.0}
    clips = [one_clip([True, False], "a c"), one_clip([True] + [False] * 200, "a " + "no " * 200)]
    m = confidence.measure(clips, [], head, baseline, "a note")
    assert (m["clips"], m["looping_clips"]) == (2, 1) and m["wer"] > 1000
    assert (m["with_loops"]["words"], m["with_loops"]["wrong_words"]) == (203, 201)
    assert (m["without_loops"]["words"], m["without_loops"]["wrong_words"]) == (2, 1)
    assert m["wrong_words_in_loops_percent"] == pytest.approx(100 * 200 / 201)
    assert m["without_loops"]["ece"]["probability"] == pytest.approx(0.2, abs=1e-6)  # said 0.7, 1 of 2 right
    assert m["with_loops"]["ece"]["probability"] == pytest.approx(0.7 - 2 / 203, abs=1e-6)

    # The error rate without loops (50% here) would flatter a model that loops more: it is nowhere.
    confidence.report(confidence.build_parser().parse_args(["--checkpoint", "x", "--out", str(tmp_path)]), "r.json",
                      {"dev": m})
    printed, saved = capsys.readouterr().out, (tmp_path / "r.json").read_text()
    assert printed.count("WER") == 1 and "50.0" not in printed and "wer_without_loops" not in saved
    assert "dev (a note)" in printed and "with loops" in printed and "99.5% of the wrong words" in printed


def arguments(data, out, *extra):
    return ["--checkpoint", str(data / "model.pt"), "--out", str(out), "--device", "cpu", *extra]


def fit_arguments(data, out, *extra):
    return arguments(data, out, "--train-root", str(data / "train-clean"), "--val-root", str(data / "dev-clean"),
                     "--music-dir", str(data / "music-train"), "--noise-dir", str(data / "noise-train"),
                     "--val-music-dir", str(data / "music-dev"), "--val-noise-dir", str(data / "noise-dev"),
                     "--n-train", "28", "--n-val", "28", "--n-background", "4", *extra)


def score_arguments(data, out, *extra):
    return arguments(data, out, "--score-root", str(data / "test-clean"), "--music-dir", str(data / "music-test"),
                     "--noise-dir", str(data / "noise-test"), "--n-score", "28", "--n-background", "4", *extra)


@pytest.fixture(scope="module")
def fitted(data):
    with pytest.MonkeyPatch.context() as m:
        m.setattr(confidence, "decode_clip", fake_decode)
        return data / "fit", confidence.main(fit_arguments(data, data / "fit"))


def test_fit_learns_and_reports_everything(fitted, data):
    out, result = fitted
    dev = result["dev-clean"]
    words = dev["without_loops"]
    assert words["auroc"]["head"] > words["auroc"]["probability"] + 0.05
    assert words["auroc_head_minus_probability"]["low"] > 0
    same_order = ["probability", "probability, scale and shift", "probability, no temperature"]
    assert len({words["auroc"][name] for name in same_order}) == 1  # even for words near 1
    assert words["ece"]["probability"] < words["ece"]["probability, no temperature"]
    assert result["train-clean"]["wer"] == 0.0 and dev["wer"] == 0.0  # both error rates are reported
    assert set(dev["no_speech"]) == {"music only", "noise only"}
    assert set(dev["no_speech"]["noise only"]["mean_confidence"]) == set(words["auroc"])
    assert set(dev["tags"]) == {"speech", "music", "noise"} and "false_music_rate" in dev
    assert len(words["worst_examples"]) == 5
    assert result["note"] == result["train-clean"]["note"] == dev["note"] == "fitted here, optimistic"
    assert json.loads((out / "fit.json").read_text())["dev-clean"] == dev
    _, meta = load_head(out / "head.pt")
    assert (meta["allow_silence"], meta["variable"], len(meta["fit_folders"])) == (False, True, 6)
    assert str((data / "music-dev").resolve()) in meta["fit_folders"]


def test_starting_from_the_probability(data, fitted, monkeypatch):
    monkeypatch.setattr(confidence, "decode_clip", lambda *a: pytest.fail("the cache was not used"))
    cache = ["--cache", str(fitted[0]), "--start-from-probability"]
    r = confidence.main(fit_arguments(data, data / "start", *cache))
    assert r["inputs"]["start_from_probability"] and not fitted[1]["inputs"]["start_from_probability"]
    assert len(r["val_loss_per_pass"]) == len(fitted[1]["val_loss_per_pass"]) + 1 and r["best_pass"] > 0
    assert r["dev-clean"]["without_loops"]["auroc_head_minus_probability"]["low"] > 0
    dropped = confidence.main(fit_arguments(data, data / "start2", *cache, "--drop", "probability"))
    assert not dropped["inputs"]["start_from_probability"]


def test_pass_zero_wins_when_the_other_inputs_mislead():
    rng = np.random.default_rng(0)
    x = rng.normal(1, 2, 2000)
    right = torch.from_numpy(rng.random(2000) < 1 / (1 + np.exp(-(0.5 * x - 0.4))))
    state = torch.randn(2000, 8)
    state[:1000, 0] += 2.0 * right[:1000]  # helps on the training words,
    state[1000:, 0] -= 2.0 * right[1000:]  # and says the opposite on the others
    train, val = (Words(state[s], torch.from_numpy(1 / (1 + np.exp(-x[s]))), torch.rand(1000, 3), right[s])
                  for s in (slice(0, 1000), slice(1000, 2000)))
    torch.manual_seed(0)
    head = ConfidenceHead(n_state=8, start_from_probability=True)
    losses = confidence.train_head(head, train, val, seed=0)
    assert losses.index(min(losses)) == 0 and not head.layers[-1].weight.any()
    a, b = fit_scale_and_shift(log_odds(train.probability), train.right)
    assert (head.scale.item(), head.shift.item()) == (pytest.approx(a), pytest.approx(b))


def test_same_seed_same_head(data, fitted, monkeypatch):
    monkeypatch.setattr(confidence, "decode_clip", lambda *a: pytest.fail("the cache was not used"))
    again = confidence.main(fit_arguments(data, data / "again", "--cache", str(fitted[0])))
    assert {k: v for k, v in again.items() if k != "args"} == {k: v for k, v in fitted[1].items() if k != "args"}
    a, b = (load_head(d / "head.pt")[0].state_dict() for d in (fitted[0], data / "again"))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_inputs_can_be_dropped_without_decoding_again(data, fitted, monkeypatch):
    monkeypatch.setattr(confidence, "decode_clip", lambda *a: pytest.fail("the cache was not used"))
    r = confidence.main(fit_arguments(data, data / "drop", "--cache", str(fitted[0]), "--drop", "state", "tags"))
    assert r["inputs"]["use_probability"] and not r["inputs"]["use_state"] and not r["inputs"]["use_tags"]
    dropped, full = (x["dev-clean"]["without_loops"]["auroc"]["head"] for x in (r, fitted[1]))
    assert dropped < full


def test_scoring_fits_nothing(data, fitted, monkeypatch):
    out, fit_result = fitted
    monkeypatch.setattr(confidence, "decode_clip", fake_decode)
    for name in ("train_head", "fit_temperature", "fit_scale_and_shift", "fit_baseline", "save_head", "fit"):
        monkeypatch.setattr(confidence, name, lambda *a, _n=name, **k: pytest.fail(f"scoring called {_n}"))
    monkeypatch.setattr(torch.Tensor, "backward", lambda *a, **k: pytest.fail("scoring computed gradients"))
    before = (out / "head.pt").read_bytes()
    result = confidence.main(score_arguments(data, out))
    assert (out / "head.pt").read_bytes() == before
    assert result["temperature"] == fit_result["temperature"]
    assert result["baseline"] == fit_result["baseline"]
    assert result["test-clean"]["without_loops"]["auroc_head_minus_probability"]["low"] > 0
    assert result["test-clean"]["note"] == "nothing was fitted here"
    assert (out / "score-test-clean.json").is_file()


def test_fitting_on_test_data_is_refused(data, tmp_path):
    test, dev = str(data / "test-clean"), str(data / "dev-clean")
    for roots in (["--train-root", test, "--val-root", dev], ["--train-root", dev, "--val-root", test],
                  ["--train-root", dev, "--val-root", dev, "--music-dir", "data/music-test", "--val-music-dir", "x"],
                  ["--train-root", dev, "--val-root", dev, "--val-noise-dir", "data/noise-test"]):
        with pytest.raises(SystemExit, match="looks like test data"):
            confidence.main(arguments(data, tmp_path, *roots))
    for roots in ([], ["--train-root", dev], ["--train-root", dev, "--val-root", dev, "--score-root", test],
                  ["--invented", "--score-root", test]):
        with pytest.raises(SystemExit):
            confidence.main(arguments(data, tmp_path, *roots))


@pytest.mark.parametrize("folder, refused", [
    ("data/music-test", True), ("data/music-test/part1/a", True), ("LibriSpeech/test-clean/61", True),
    ("Test/music", True), ("sets/mytestset", True), ("data/music-train", False), ("latest/dev-clean", False),
    ("pytest-of-me/pytest-3/dev-clean", False), (None, False)])
def test_every_part_of_the_path_is_checked_for_test_data(folder, refused):
    if refused:
        with pytest.raises(SystemExit, match="looks like test data"):
            refuse_test_folders("data/ok", folder)
    else:
        refuse_test_folders("data/ok", folder)


@pytest.mark.parametrize("kind", ["music", "noise"])
def test_validation_sounds_must_be_named(data, tmp_path, kind):
    with pytest.raises(SystemExit, match=f"--{kind}-dir also needs --val-{kind}-dir"):
        confidence.main(arguments(data, tmp_path, "--train-root", str(data / "train-clean"),
                                  "--val-root", str(data / "dev-clean"), f"--{kind}-dir", str(data / f"{kind}-train")))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("change, message", [
    (["--allow-silence"], "allow_silence=False, but now allow_silence=True"),
    (["--short-mode", "pad"], "variable=True, but now variable=False"),
    (["--score-root", "{data}/dev-clean"], "was used to fit"),
    (["--score-root", "{data}/train-clean/1"], "was used to fit"),         # a part of it
    (["--music-dir", "{data}/music-dev"], "was used to fit"),
    (["--noise-dir", "{data}/test-clean/../noise-train"], "was used to fit"),  # the same folder, written differently
])
def test_scoring_unlike_the_fit_is_refused(data, fitted, monkeypatch, change, message):
    monkeypatch.setattr(confidence, "decode_clip", lambda *a: pytest.fail("decoded before checking"))
    with pytest.raises(SystemExit, match=message):
        confidence.main(score_arguments(data, fitted[0], *(c.format(data=data) for c in change)))


def test_invented_words_need_no_head_and_come_both_ways(data, tmp_path, monkeypatch):
    monkeypatch.setattr(confidence, "decode_clip", fake_decode)
    r = confidence.main(arguments(data, tmp_path, "--invented", "--music-dir", str(data / "music-dev"),
                                  "--noise-dir", str(data / "noise-dev"), "--n-background", "4"))
    without, allowed = (r[f"{w} --allow-silence"]["no_speech"]["noise only"] for w in ("without", "with"))
    assert without["words_per_minute"] > 0 and allowed["words_per_minute"] == 0
    assert without["clips_with_several_words_percent"] == 0  # one forced word each
    assert (tmp_path / "invented-music-dev.json").is_file() and not (tmp_path / "head.pt").exists()


def test_another_cache_version_decodes_again(data, tmp_path, monkeypatch):
    monkeypatch.setattr(confidence, "decode_clip", fake_decode)
    command = arguments(data, tmp_path, "--invented", "--n-background", "2")
    confidence.main(command)
    assert len(list(tmp_path.glob("words-*.pt"))) == 2  # with and without --allow-silence
    monkeypatch.setattr(confidence, "CACHE_VERSION", confidence.CACHE_VERSION + 1)
    confidence.main(command)
    assert len(list(tmp_path.glob("words-*.pt"))) == 4


def test_head_of_another_checkpoint_is_refused(data, fitted, tmp_path):
    save_checkpoint(tiny(tag_head=False), tmp_path / "other.pt")
    with pytest.raises(SystemExit, match="another checkpoint"):
        confidence.main(["--checkpoint", str(tmp_path / "other.pt"), "--out", str(fitted[0]), "--device", "cpu",
                         "--score-root", str(data / "test-clean")])


def test_head_needs_right_and_wrong_words():
    words = Words(torch.randn(5, 8), torch.rand(5), torch.rand(5, 3), torch.ones(5, dtype=torch.bool))
    with pytest.raises(ValueError, match="right and wrong"):
        confidence.train_head(ConfidenceHead(n_state=8), words, words, seed=0)
