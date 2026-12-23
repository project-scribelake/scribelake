"""KV cache: same tokens as without it, same as OpenAI, hooks cleaned up."""

import statistics
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import whisper as ref_whisper

from scribelake_voice.audio import load_audio
from scribelake_voice.model.decode import greedy_decode
from scribelake_voice.model.kvcache import kv_cache_hooks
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


def tone_mel():
    t = np.arange(4 * 16000) / 16000
    audio = (0.3 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    return log_mel_spectrogram(pad_or_trim(audio, N_SAMPLES))[None]


def speech_mel():
    audio = load_audio(SPEECH)
    return log_mel_spectrogram(pad_or_trim(audio, N_SAMPLES))[None]


def ref_tokens(ref, mel):
    return list(ref_whisper.decode(ref, mel, ref_whisper.DecodingOptions(**OPTIONS))[0].tokens)


def check(models, mel):
    ours, ref, tok = models
    cached = greedy_decode(ours, mel, tok, use_cache=True)
    plain = greedy_decode(ours, mel, tok, use_cache=False)
    assert cached == plain
    assert cached == ref_tokens(ref, mel)


def test_cached_equals_uncached_equals_reference_tone(models):
    check(models, tone_mel())


@pytest.mark.skipif(not SPEECH.exists(), reason="speech sample missing")
def test_cached_equals_uncached_equals_reference_speech(models):
    check(models, speech_mel())


def test_per_step_logits_match_full_pass(models):
    ours = models[0]
    ours.eval()
    with torch.no_grad():
        xa = ours.encoder(tone_mel())
        toks = torch.tensor([[50257 % 50000, 11, 22, 33, 44, 55, 66, 77]])
        full = ours.decoder(toks, xa)
        with kv_cache_hooks(ours.decoder) as cache:
            for i in range(toks.shape[1]):
                step = ours.decoder(toks[:, i : i + 1], xa, kv_cache=cache)
                assert (step[:, -1] - full[:, i]).abs().max() < 1e-4


def test_hooks_removed(models):
    ours, _, tok = models
    greedy_decode(ours, tone_mel(), tok, max_new_tokens=3)
    for b in ours.decoder.blocks:
        for a in (b.attn, b.cross_attn):
            for lin in (a.key, a.value):
                assert len(lin._forward_hooks) == 0
    with pytest.raises(RuntimeError):
        with kv_cache_hooks(ours.decoder):
            raise RuntimeError
    assert len(ours.decoder.blocks[0].attn.key._forward_hooks) == 0


def test_cache_shapes_grow(models):
    ours = models[0]
    with torch.no_grad():
        xa = ours.encoder(tone_mel())
        with kv_cache_hooks(ours.decoder) as cache:
            for i in range(4):
                ours.decoder(torch.tensor([[10 + i]]), xa, kv_cache=cache)
                for b in ours.decoder.blocks:
                    assert cache[b.attn.key].shape[1] == i + 1
                    assert cache[b.attn.value].shape[1] == i + 1
                    assert cache[b.cross_attn.key].shape[1] == 1500
                    assert cache[b.cross_attn.value].shape[1] == 1500


@pytest.mark.skipif(not SPEECH.exists(), reason="speech sample missing")
def test_timings_report(models):
    ours, ref, tok = models
    mel = speech_mel()

    def med(fn):
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts)

    opts = ref_whisper.DecodingOptions(**OPTIONS)
    print(
        f"\nTIMING cached={med(lambda: greedy_decode(ours, mel, tok, use_cache=True)):.3f}s "
        f"uncached={med(lambda: greedy_decode(ours, mel, tok, use_cache=False)):.3f}s "
        f"openai={med(lambda: ref_whisper.decode(ref, mel, opts)):.3f}s"
    )
