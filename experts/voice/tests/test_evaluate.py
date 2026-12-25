"""The scoring script: row building and scoring, with a fake transcriber (no weights needed)."""

import numpy as np
import pytest
import soundfile as sf

from scribelake_voice.train import evaluate
from scribelake_voice.train.data import SAMPLE_RATE, LibriSpeech


@pytest.fixture(scope="module")
def speech(tmp_path_factory):
    root = tmp_path_factory.mktemp("ls")
    chapter = root / "1" / "2"
    chapter.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for k in range(24):
        n = int(rng.uniform(1.0, 5.0) * SAMPLE_RATE)
        sf.write(str(chapter / f"1-2-{k:04d}.flac"), (0.1 * rng.standard_normal(n)).astype(np.float32), SAMPLE_RATE)
    (chapter / "1-2.trans.txt").write_text("\n".join(f"1-2-{k:04d} HELLO WORLD NUMBER {k}" for k in range(24)))
    return LibriSpeech(root)


@pytest.fixture(scope="module")
def hum(tmp_path_factory):
    folder = tmp_path_factory.mktemp("noise")
    t = np.arange(8 * SAMPLE_RATE) / SAMPLE_RATE
    sf.write(str(folder / "hum.wav"), (0.2 * np.sin(2 * np.pi * 100 * t)).astype(np.float32), SAMPLE_RATE)
    return folder


def test_length_rows_are_exact_and_have_equal_audio(speech):
    rows = evaluate.build_lengths(speech, minutes=3, seed=1)
    assert list(rows) == ["length 5s", "length 15s", "length 30s", "length 60s", "length 90s"]
    for name, items in rows.items():
        seconds = int(name.split()[1][:-1])
        assert all(len(a) == seconds * SAMPLE_RATE and text for a, text in items)
        assert sum(len(a) for a, _ in items) == 180 * SAMPLE_RATE
    again = evaluate.build_lengths(speech, minutes=3, seed=1)
    assert np.array_equal(rows["length 90s"][0][0], again["length 90s"][0][0])


def test_real_noise_rows_only_with_a_folder_and_other_rows_unchanged(speech, hum):
    without = evaluate.build_conditions(speech, 4, 1, seed=3)
    with_real = evaluate.build_conditions(speech, 4, 1, seed=3, noise_dir=hum)
    assert without["real noise 0dB"] == []
    assert len(with_real["real noise 0dB"]) == 4
    for name in ("clean", "music 0dB", "noise 0dB", "long ~45s"):
        for (a, _), (b, _) in zip(without[name], with_real[name]):
            assert np.array_equal(a, b), name
    clean, noisy = with_real["clean"][0][0], with_real["real noise 0dB"][0][0]
    snr = 10 * np.log10(np.mean(clean**2) / np.mean((noisy - clean) ** 2))
    assert abs(snr) < 0.5


def test_wer_counts_all_words_together():
    items = [(np.zeros(16000, dtype=np.float32), "One two, three four."), (np.zeros(32000, dtype=np.float32), "five six")]
    replies = iter(["one two three", "five six seven"])  # 1 missing + 1 extra, of 6 words
    wer, _, audio_seconds, pairs = evaluate.run_set(lambda audios: [next(replies) for _ in audios], items)
    assert abs(wer - 100 * 2 / 6) < 1e-9
    assert audio_seconds == 3.0
    assert pairs[0] == ["one two three four", "one two three"]


def test_only_the_baseline_gets_the_extra_long_rows(speech, monkeypatch):
    monkeypatch.setattr(evaluate, "decode_many", lambda model, tok, audios, *a: ["hello world"] * len(audios))
    monkeypatch.setattr(evaluate, "openai_long", lambda *a: "hello world")
    conds = evaluate.build_conditions(speech, 2, 1, seed=3)
    lengths = evaluate.build_lengths(speech, 1.5, seed=3)
    ours, _ = evaluate.evaluate_model(None, None, conds, lengths, False, "cpu")
    base, texts = evaluate.evaluate_model(None, None, conds, lengths, False, "cpu", reference=object())
    assert set(base) - set(ours) == {"long ~45s, 30s window", "long ~45s, OpenAI long method",
                                     "length 60s, OpenAI long method", "length 90s, OpenAI long method"}
    assert len(texts["length 90s"]) == 1
    assert "length 90s" in evaluate.format_table({"baseline": base, "A": ours})
