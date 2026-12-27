"""Greedy decoding: our token ids must equal OpenAI's for the same input."""

from pathlib import Path

import numpy as np
import pytest
import torch
import whisper as ref_whisper

from scribelake_voice.audio import load_audio
from scribelake_voice.model.decode import (
    cut_loop, greedy_decode, greedy_decode_batch, suppressed_tokens, transcribe_audio,
)
from scribelake_voice.model.heads import is_loop
from scribelake_voice.model.mel import N_SAMPLES, log_mel_spectrogram, pad_or_trim
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import load_whisper

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "weights" / "base.en.pt"
SPEECH = ROOT / "data" / "samples" / "speech.wav"

pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="base.en weights not downloaded")

OPTIONS = dict(language="en", temperature=0.0, without_timestamps=True, fp16=False)


@pytest.fixture(scope="module")
def models():
    ours = load_whisper(WEIGHTS)
    ref = ref_whisper.load_model("base.en", device="cpu", download_root=str(WEIGHTS.parent))
    return ours, ref, get_tokenizer()


def reference_tokens(ref, mel):
    result = ref_whisper.decode(ref, mel, ref_whisper.DecodingOptions(**OPTIONS))[0]
    return list(result.tokens)


def test_suppressed_tokens_include_control_tokens():
    tok = get_tokenizer()
    banned = suppressed_tokens(tok)
    assert tok.sot in banned
    assert tok.eot not in banned  # the model must still be able to stop
    assert banned == sorted(set(banned))


def test_tokens_match_reference_on_tone(models):
    ours, ref, tok = models
    t = np.arange(4 * 16000) / 16000
    audio = (0.3 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    mel = log_mel_spectrogram(pad_or_trim(audio, N_SAMPLES))[None]
    assert greedy_decode(ours, mel, tok) == reference_tokens(ref, mel)


@pytest.mark.skipif(not SPEECH.exists(), reason="data/samples/speech.wav not generated")
def test_speech_matches_reference_and_is_correct(models):
    ours, ref, tok = models
    audio = load_audio(SPEECH)
    mel = log_mel_spectrogram(pad_or_trim(audio, N_SAMPLES))[None]
    mine = greedy_decode(ours, mel, tok)
    assert mine == reference_tokens(ref, mel)
    text = transcribe_audio(ours, tok, audio).lower()
    assert "quick brown fox" in text and "lazy dog" in text


def test_max_new_tokens_is_respected(models):
    ours, _, tok = models
    mel = log_mel_spectrogram(pad_or_trim(np.zeros(16000, dtype=np.float32), N_SAMPLES))[None]
    assert len(greedy_decode(ours, mel, tok, max_new_tokens=3)) <= 3


@pytest.mark.skipif(not SPEECH.exists(), reason="data/samples/speech.wav not generated")
def test_clips_in_one_batch_do_not_influence_each_other(models):
    """Different clips, one of which finishes early: each gets the tokens it gets alone."""
    ours, ref, tok = models
    speech = load_audio(SPEECH)
    t = np.arange(4 * 16000) / 16000
    clips = [speech, speech[: 3 * 16000], (0.3 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)]
    mel = torch.stack([log_mel_spectrogram(pad_or_trim(c, N_SAMPLES)) for c in clips])
    together = greedy_decode_batch(ours, mel, tok)
    assert together == [reference_tokens(ref, m[None]) for m in mel]
    assert len({len(row) for row in together}) > 1


def test_cut_loop_keeps_the_phrase_once():
    assert cut_loop([1, 2, 3] + [4, 5] * 20) == [1, 2, 3, 4, 5]
    assert cut_loop([5] * 9) == [5]
    assert cut_loop([1, 2, 3, 1, 2, 3, 1, 2, 3, 9, 8]) == [1, 2, 3]  # what follows a loop is dropped too
    long = list(range(60))
    assert cut_loop([7] + long * 3) == [7] + long
    for fine in ([], [1], [1, 1], [1, 2, 1, 2], [1, 2, 9, 1, 2, 8, 1, 2], long + long):
        assert cut_loop(fine) == fine


class Scripted:
    """A stand-in for Whisper that writes fixed tokens, one list per clip."""

    def __init__(self, scripts, tok):
        self.dims = type("Dims", (), {"n_text_ctx": 448})
        self.scripts, self.tok = [s + [tok.eot] for s in scripts], tok

    def encoder(self, mel):
        return mel

    def decoder(self, tokens, features, kv_cache=None):
        done = tokens.shape[1] - len(self.tok.sot_sequence_including_notimestamps)
        scores = torch.zeros(tokens.shape[0], 1, 51864)
        for row, script in zip(scores, self.scripts):
            row[0, script[min(done, len(script) - 1)]] = 9.0
        return scores


def test_loop_guard_only_touches_stuck_text():
    tok = get_tokenizer()
    texts = ["to the" + " west of the" * 60, "well no no no he said", "a normal line that ends by itself"]
    scripts = [tok.encode(t) for t in texts]
    model, mel = Scripted(scripts, tok), torch.zeros(3, 80, 3000)
    off = greedy_decode_batch(model, mel, tok, use_cache=False)
    on = greedy_decode_batch(model, mel, tok, use_cache=False, loop_guard=True)
    assert off == scripts  # the default never cuts
    assert tok.decode(on[0]) == "to the west of"
    assert cut_loop(scripts[1]) != scripts[1]  # three times "no" in a row, but the text is not stuck
    assert on[1:] == scripts[1:]


def test_loop_guard_changes_nothing_on_normal_audio(models):
    ours, _, tok = models
    t = np.arange(4 * 16000) / 16000
    audio = (0.3 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    plain = transcribe_audio(ours, tok, audio)
    assert plain and not is_loop(plain)
    assert transcribe_audio(ours, tok, audio, loop_guard=True) == plain
