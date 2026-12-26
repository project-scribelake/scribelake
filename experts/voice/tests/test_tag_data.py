"""Clips for the tag head: where sounds are, clips without speech, staying silent, and word records."""

import numpy as np
import pytest
import soundfile as sf
import torch

from scribelake_voice.model.decode import greedy_decode
from scribelake_voice.model.heads import is_loop
from scribelake_voice.model.timing import WordTiming
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import ModelDimensions
from scribelake_voice.record import word_records
from scribelake_voice.train import data
from scribelake_voice.train.data import (
    BACKGROUND_DB, N_SAMPLES_30S, SAMPLE_RATE, BatchBuilder, BatchConfig, LibriSpeech, NoiseSources, SoundFolder,
)

TINY = ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2, n_audio_layer=1,
                       n_vocab=51864, n_text_ctx=448, n_text_state=32, n_text_head=8, n_text_layer=6)


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root, rng = tmp_path_factory.mktemp("speech"), np.random.default_rng(0)
    chapter = root / "1" / "2"
    chapter.mkdir(parents=True)
    lines = []
    for k in range(12):
        n = int(rng.uniform(1.0, 3.0) * SAMPLE_RATE)
        sf.write(str(chapter / f"1-2-{k:04d}.flac"), (0.05 * rng.standard_normal(n)).astype(np.float32), SAMPLE_RATE)
        lines.append(f"1-2-{k:04d} HELLO WORLD NUMBER {k}")
    (chapter / "1-2.trans.txt").write_text("\n".join(lines))
    return LibriSpeech(root)


def loudness(x):
    return 10 * np.log10(np.mean(x.astype(np.float64) ** 2))


# -- where sounds are ------------------------------------------------------
def test_placed_utterances_are_exactly_where_we_say(ds):
    b = BatchBuilder(ds, BatchConfig(length_mode="variable"))
    audio, text, placed = b._concat_to_length(12 * SAMPLE_RATE, np.random.default_rng(3))
    assert len(audio) == 12 * SAMPLE_RATE and len(placed) > 2
    assert text == " ".join(ds.texts[i] for i, _, _ in placed)
    rest = np.ones(len(audio), dtype=bool)
    for i, start, length in placed:
        assert np.array_equal(audio[start : start + length], ds.audio(i))
        assert rest[start : start + length].all()  # no overlap
        rest[start : start + length] = False
    assert rest.any() and not audio[rest].any()  # everything else is a silent gap


def test_speech_spans_leave_out_gaps_and_padding(ds):
    variable = BatchBuilder(ds, BatchConfig(batch_size=2, p_clean=1.0, length_mode="variable",
                                            length_range=(8, 9))).build(0)
    for audio, spans in zip(variable.audio, variable.speech):
        assert 0 < sum(e - s for s, e in spans) < len(audio)
    fixed = BatchBuilder(ds, BatchConfig(batch_size=2, p_clean=1.0)).build(0)
    for audio, ((start, end),) in zip(fixed.audio, fixed.speech):
        assert start == 0 and end < N_SAMPLES_30S and not audio[end:].any()
    assert variable.music == variable.noise == [[], []]


@pytest.mark.parametrize("partial", [False, True])
def test_background_is_only_inside_its_span(ds, partial):
    cfg = BatchConfig(batch_size=6, p_clean=0.0, p_noise=0.0, p_music=1.0, snr_range=(10.0, 10.0),
                      length_mode="variable", length_range=(6, 6), partial_background=partial)
    batch = BatchBuilder(ds, cfg).build(0)
    lengths = []
    for audio, speech, ((start, end),) in zip(batch.audio, batch.speech, batch.music):
        quiet = np.ones(len(audio), dtype=bool)
        for s, e in speech:
            quiet[s:e] = False
        outside = np.r_[0:start, end : len(audio)]
        assert not audio[outside][quiet[outside]].any()  # gaps outside the span stay silent
        lengths.append((end - start) / len(audio))
    assert all(x == 1.0 for x in lengths) if not partial else (0.2 <= min(lengths) and len(set(lengths)) > 3)


@pytest.fixture(scope="module")
def sources(ds, tmp_path_factory):
    """Real files of different lengths, so that the choice of file and place matters."""
    rng, folders = np.random.default_rng(5), {}
    for kind in ("music", "noise"):
        folders[kind] = tmp_path_factory.mktemp(kind)
        for k in range(5):
            wave = (0.1 * rng.standard_normal(int(rng.uniform(1, 9) * SAMPLE_RATE))).astype(np.float32)
            sf.write(str(folders[kind] / f"{k}.wav"), wave, SAMPLE_RATE)
    return NoiseSources(dataset=ds, music_dir=SoundFolder(folders["music"]), noise_dir=SoundFolder(folders["noise"]))


@pytest.mark.parametrize("mode", ["fixed30", "variable"])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_new_options_do_not_change_the_speech_that_is_heard(ds, sources, mode, batch_size):
    """Run F must differ from run B only in what the options add: same speech, sounds and loudness."""
    old = dict(batch_size=batch_size, length_mode=mode, length_range=(2, 8))
    b = BatchBuilder(ds, BatchConfig(**old), sources, seed=3)
    f = BatchBuilder(ds, BatchConfig(**old, partial_background=True, p_background_only=0.25), sources, seed=3)
    seen, replaced, shortened = 0, 0, 0
    for step in range(160 // batch_size):
        x, y = b.build(step), f.build(step)
        assert x.audio.shape == y.audio.shape
        for k in range(batch_size):
            if y.texts[k] == "":
                assert y.kinds[k] in ("music only", "noise only") and y.speech[k] == []
                replaced += 1
                continue
            seen += 1
            assert (x.texts[k], x.kinds[k], x.speech[k]) == (y.texts[k], y.kinds[k], y.speech[k])
            where = {name: np.zeros(x.audio.shape[1], dtype=bool) for name in ("music", "noise")}
            for name, mask in where.items():
                for start, end in getattr(y, name)[k]:
                    mask[start:end] = True
                    shortened += end - start < getattr(x, name)[k][0][1]
            kinds = [name for name in where if name in x.kinds[k]]
            all_play = np.ones(len(x.audio[k]), dtype=bool)
            for name in kinds:
                all_play &= where[name]
            assert np.array_equal(x.audio[k][all_play], y.audio[k][all_play])  # there it is the very same mix
            nothing = ~np.logical_or.reduce(list(where.values()))
            spoken = np.zeros(len(x.audio[k]), dtype=bool)
            for start, end in y.speech[k]:
                spoken[start:end] = True
            assert not y.audio[k][nothing & ~spoken].any()  # and silence outside
    assert 0.15 < replaced / (seen + replaced) < 0.35 and shortened > 20


def test_each_option_alone_keeps_the_speech_too(ds, sources):
    plain = BatchBuilder(ds, BatchConfig(batch_size=3), sources)
    for extra in ({"partial_background": True}, {"p_background_only": 0.5}):
        changed = BatchBuilder(ds, BatchConfig(batch_size=3, **extra), sources)
        for step in range(8):
            x, y = plain.build(step), changed.build(step)
            keep = [k for k, text in enumerate(y.texts) if text]
            assert [(x.texts[k], x.kinds[k]) for k in keep] == [(y.texts[k], y.kinds[k]) for k in keep]
            if "p_background_only" in extra:
                assert np.array_equal(x.audio[keep], y.audio[keep])


def test_partial_background_is_the_full_mix_cut_to_its_span(ds, sources):
    speech = ds.audio(0)
    mixes = []
    for partial in (False, True):
        cfg = BatchConfig(p_clean=0.0, p_noise=1.0, p_music=1.0, snr_range=(10.0, 10.0), partial_background=partial)
        mixes.append(BatchBuilder(ds, cfg, sources).add_background(speech, np.random.default_rng(1),
                                                                    np.random.default_rng(2)))
    (whole, kind, _), (part, same_kind, spans) = mixes
    assert kind == same_kind == "noise+music" and spans["noise"] != spans["music"]
    both = np.arange(len(speech))
    inside = {k: (both >= s) & (both < e) for k, (s, e) in spans.items()}
    assert np.array_equal(part[inside["noise"] & inside["music"]], whole[inside["noise"] & inside["music"]])
    outside = ~inside["noise"] & ~inside["music"]
    assert np.array_equal(part[outside], speech[outside])


def test_silent_music_file_gets_no_tag(ds, tmp_path):
    sf.write(str(tmp_path / "silence.wav"), np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)
    sources = NoiseSources(dataset=ds, music_dir=SoundFolder(tmp_path))
    for extra in ({"partial_background": True}, {}, {"p_background_only": 1.0}):
        cfg = BatchConfig(batch_size=4, p_clean=0.0, p_noise=0.0, p_music=1.0, **extra)
        batch = BatchBuilder(ds, cfg, sources).build(0)
        assert not any(spans for spans, kind in zip(batch.music, batch.kinds) if "music" in kind)


# -- clips without speech --------------------------------------------------
@pytest.mark.parametrize("mode", ["fixed30", "variable"])
def test_background_only_clips(ds, mode):
    cfg = BatchConfig(batch_size=20, p_background_only=1.0, length_mode=mode, length_range=(2, 3))
    batch = BatchBuilder(ds, cfg).build(0)
    assert set(batch.kinds) == {"music only", "noise only"} and batch.texts == [""] * 20
    for k, kind in enumerate(batch.kinds):
        assert batch.speech[k] == []
        spans, other = (batch.music[k], batch.noise[k]) if kind == "music only" else (batch.noise[k], batch.music[k])
        (start, end), = spans
        assert start == 0 and other == [] and not batch.audio[k][end:].any()
        # As long as the speech it replaces: in 30 s mode "no padding" must not give away "no speech".
        assert (end == batch.audio.shape[1]) if mode == "variable" else (end in ds.lengths)
        assert BACKGROUND_DB[0] - 0.1 < loudness(batch.audio[k][:end]) < BACKGROUND_DB[1] + 0.1  # never silent
    levels = [loudness(a) for a in batch.audio]
    assert max(levels) - min(levels) > 8  # not all equally loud


def test_no_voices_in_clips_without_speech(ds, monkeypatch):
    used = []
    monkeypatch.setattr(data, "synthetic_noise", lambda kind, n, rng, dataset=None: used.append(dataset) or np.ones(n))
    b = BatchBuilder(ds, BatchConfig(p_background_only=1.0))
    for seed in range(20):
        b._background_only(1000, np.random.default_rng(seed))
    assert used and not any(used)  # babble needs the dataset
    assert b.sources.dataset is ds  # under speech it is still allowed


def test_share_of_background_only_clips_and_shortest_length(ds):
    # A length below the shortest utterance is raised to it, also for clips without speech.
    cfg = BatchConfig(batch_size=4, p_background_only=0.25, length_mode="variable", length_range=(0.1, 0.1))
    b = BatchBuilder(ds, cfg)
    batches = [b.build(s) for s in range(50)]
    assert all(x.audio.shape == (4, ds.lengths.min()) for x in batches)
    share = np.mean([k.endswith("only") for x in batches for k in x.kinds])
    assert 0.17 < share < 0.33
    assert all((t == "") == k.endswith("only") for x in batches for t, k in zip(x.texts, x.kinds))


# -- writing nothing, and records ------------------------------------------
def test_greedy_decode_may_end_at_once_only_when_asked():
    tok = get_tokenizer()
    hello = tok.encode(" hello")[0]

    class WantsToStop:
        dims = TINY

        def encoder(self, mel):
            return mel

        def decoder(self, tokens, features, kv_cache=None):
            logits = torch.zeros(1, tokens.shape[1], TINY.n_vocab)
            logits[..., tok.eot], logits[..., hello] = 9.0, 5.0
            return logits

    mel = torch.zeros(1, 80, 10)
    assert greedy_decode(WantsToStop(), mel, tok, use_cache=False) == [hello]  # forced to write something
    assert greedy_decode(WantsToStop(), mel, tok, use_cache=False, allow_silence=False) == [hello]
    assert greedy_decode(WantsToStop(), mel, tok, use_cache=False, allow_silence=True) == []


def test_word_records():
    words = [WordTiming(" hello", [1], 0.0, 0.4, 0.9), WordTiming(" there.", [2, 3], 0.4, 0.8, 0.5)]
    records = word_records("vid1", words, torch.tensor([0.75, 0.25]), "whisper-F")
    assert [(r.text_or_match, r.start, r.end, r.confidence) for r in records] == [
        ("hello", 0.0, 0.4, 0.75), ("there.", 0.4, 0.8, 0.25)]
    with pytest.raises(ValueError):
        word_records("vid1", words, [0.5], "whisper-F")  # one confidence is missing


def test_looping_words_get_no_confidence():
    def at(text, start):
        return WordTiming(f" {text}", [1], start, start + 0.1, 0.99)

    normal = "wabi on the other hand was an indian in appearance from his moccasins to the crown of his head".split()
    words = [at(w, i) for i, w in enumerate(normal)] + [at("no", 31 + i / 10) for i in range(200)]
    words += [at(w, 61 + i) for i, w in enumerate(normal)]
    records = word_records("vid1", words, [0.9] * len(words), "whisper-F")
    assert [r.confidence for r in records] == [0.9] * len(normal) + [0.0] * 200 + [0.9] * len(normal)


def test_a_long_normal_video_is_not_a_loop():
    """The normal text of many minutes also shrinks a lot, so the check must look at 30 s at a time."""
    rng = np.random.default_rng(0)
    vocabulary = ["".join(rng.choice(list("etaoinshrdlu"), rng.integers(2, 8))) for _ in range(150)]
    said = rng.choice(vocabulary, 6000)
    words = [WordTiming(f" {w}", [1], 0.4 * i, 0.4 * i + 0.3, 0.9) for i, w in enumerate(said)]
    assert is_loop("".join(w.word for w in words))
    assert {r.confidence for r in word_records("vid1", words, [0.8] * 6000, "whisper-F")} == {0.8}
