"""The scoring script: row building and scoring, with a fake transcriber (no weights needed)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from scribelake_voice.model.whisper import ArchOptions, ModelDimensions, Whisper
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
    pairs = [["One two, three four.", "one two three"], ["five six", "five six seven"]]  # 1 missing + 1 extra, of 6
    assert abs(evaluate.word_error_rate(pairs, evaluate.normalize) - 100 * 2 / 6) < 1e-9


def test_normalisers():
    assert evaluate.normalize("The Prot\u00e9g\u00e9s, don't  STOP!") == "the proteges don't stop"
    pairs = [["missus smith's favourite", "Mrs. Smith's favorite."]]
    assert evaluate.word_error_rate(pairs, evaluate.normalize) > 60
    assert evaluate.word_error_rate(pairs, evaluate.openai_normalizer()) == 0


def test_which_model_gets_which_rows(speech, monkeypatch):
    fed = []

    def fake(model, tok, audios, variable, device):
        fed.append(variable)
        return ["Hello world"] * len(audios)

    monkeypatch.setattr(evaluate, "decode_many", fake)
    monkeypatch.setattr(evaluate, "openai_long", lambda *a: "hello world")
    conds = evaluate.build_conditions(speech, 2, 1, seed=3)
    lengths = evaluate.build_lengths(speech, 1.5, seed=3)
    changed, _ = evaluate.evaluate_model(None, None, conds, lengths, False, "cpu")
    ours, _ = evaluate.evaluate_model(None, None, conds, lengths, False, "cpu", reference=object())
    base, speed = evaluate.evaluate_model(None, None, conds, lengths, False, "cpu", reference=object(), is_baseline=True)
    # Short clips: both ways, for every model.
    assert {"length 5s", "length 5s, padded to 30s", "length 15s, padded to 30s", "length 90s"} <= set(changed)
    assert "length 30s, padded to 30s" not in changed  # the same thing
    assert {f"{n}, in 30s pieces" for n in ("long ~45s", "length 60s", "length 90s")} <= set(changed)
    assert "length 30s, in 30s pieces" not in changed
    assert set(ours) - set(changed) == {f"{n}, OpenAI long method" for n in ("long ~45s", "length 60s", "length 90s")}
    assert set(base) - set(ours) == {"long ~45s, 30s window"}
    assert base["length 90s"][0][1] == "Hello world"  # kept as written
    assert speed is not None and True in fed and False in fed
    table = evaluate.format_table({"baseline": {k: 1 for k in base}, "D": {k: 2 for k in changed}}, "WER")
    assert table.count("\n") == len(base) and "-" in table.splitlines()[-1]


def test_long_clips_are_read_piece_by_piece(monkeypatch):
    fed = []

    def fake(model, tok, audios, variable, device):
        fed.extend((len(a), variable) for a in audios)
        return [str(int(a[0])) for a in audios]  # which piece this is

    monkeypatch.setattr(evaluate, "decode_many", fake)
    half = 30 * SAMPLE_RATE
    long, short = np.repeat([1.0, 2.0, 3.0], half)[: 2 * half + 5], np.full(half + 1, 4.0)
    assert evaluate.read_in_pieces(None, None, [long, short], "cpu") == ["1 2 3", "4 4"]
    assert fed == [(half, False), (half, False), (5, False), (half, False), (1, False)]


def test_loop_guard_cuts_and_counts(monkeypatch):
    tok = evaluate.get_tokenizer()
    written = [tok.encode(x) for x in ("a normal line", "to the" + " west of the" * 60, "well no no no he said")]
    monkeypatch.setattr(evaluate, "greedy_decode_batch", lambda model, mel, tok, **options: written[: len(mel)])
    model = SimpleNamespace(dims=SimpleNamespace(n_text_ctx=448, n_mels=80), encoder=SimpleNamespace())
    audios, cut = [np.zeros(SAMPLE_RATE, dtype=np.float32)] * 3, []
    plain = evaluate.decode_many(model, tok, audios, False, "cpu")
    assert plain == [tok.decode(w) for w in written]
    assert evaluate.decode_many(model, tok, audios, False, "cpu", cut) == [plain[0], "to the west of", plain[2]]
    assert cut == [1]


def test_loop_guard_reaches_every_row(speech, monkeypatch):
    ours, openai = [], []

    def fake(model, tok, audios, variable, device, cut=None):
        ours.append(cut is not None)
        if cut is not None:
            cut.append(0)
        return ["hello"] * len(audios)

    monkeypatch.setattr(evaluate, "decode_many", fake)
    monkeypatch.setattr(evaluate, "openai_long", lambda ref, audio, retry=False: openai.append(retry) or "hello")
    conds, lengths = evaluate.build_conditions(speech, 2, 1, seed=3), evaluate.build_lengths(speech, 1.5, seed=3)
    for cuts in (None, {}):
        texts, _ = evaluate.evaluate_model(None, None, conds, lengths, False, "cpu", reference=object(),
                                           is_baseline=True, cuts=cuts)
        assert set(ours) == set(openai) == {cuts is not None}
        ours.clear(), openai.clear()
    assert cuts == {row: 1 for row in texts if "OpenAI" not in row}


def test_openai_long_method_only_retries_with_the_guard():
    class Fake(torch.nn.Linear):
        def transcribe(self, audio, **options):
            self.options, self.chance = options, torch.rand(1).item()
            return {"text": "hello"}

    model, chances = Fake(1, 1), []
    assert evaluate.openai_long(model, np.zeros(10)) == "hello" and model.options["temperature"] == 0.0
    for _ in range(2):
        evaluate.openai_long(model, np.zeros(10), retry=True)
        chances.append(model.chance)
    assert model.options["temperature"] == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert chances[0] == chances[1]  # the same audio gives the same text


def test_command_line_switches_the_guard_on(speech, monkeypatch, tmp_path):
    def fake(*args, cuts=None, **options):
        if cuts is not None:
            cuts["clean"] = 7
        return {"clean": [["hello", "hello"]]}, 1.0

    for name, value in {"evaluate_model": fake, "LibriSpeech": lambda root: speech, "openai_twin": lambda model: None,
                        "build_conditions": lambda *a: {}, "use_full_speed": lambda: None,
                        "load_whisper": lambda *a, **k: SimpleNamespace(
                            encoder=SimpleNamespace(use_fast_attention=lambda: None))}.items():
        monkeypatch.setattr(evaluate, name, value)
    saved = []
    for more in ([], ["--loop-guard"]):
        evaluate.main(["--root", "x", "--device", "cpu", "--out", str(tmp_path / "e.json"), *more])
        saved.append(json.loads((tmp_path / "e.json").read_text())["cut_texts"])
    assert saved == [{}, {"baseline": {"clean": 7}}]


def test_openai_twin_is_the_same_model_without_our_layers():
    def tiny(**options):
        torch.manual_seed(0)
        model = Whisper(ModelDimensions(80, 1500, 32, 2, 1, 51864, 448, 32, 2, 1), ArchOptions(**options)).eval()
        torch.nn.init.normal_(model.decoder.positional_embedding)
        return model

    mel, tokens = torch.randn(1, 80, 3000), torch.tensor([[1, 2, 3]])
    for options in ({}, {"ctc_head": True, "tag_head": True}):
        model = tiny(**options)
        twin = evaluate.openai_twin(model)
        assert type(twin).__module__ == "whisper.model"
        with torch.no_grad():
            assert torch.allclose(twin(mel, tokens), model(mel, tokens), atol=1e-5)
    assert evaluate.openai_twin(tiny(positions="rope", rope_mix=0.5)) is None
