"""Word timestamps: parity with OpenAI's whisper.timing on the real base.en model."""

from pathlib import Path

import numpy as np
import pytest
import torch
import whisper as ref_whisper
import whisper.timing as ref_timing

from scribelake_voice.audio import load_audio
from scribelake_voice.model import timing
from scribelake_voice.model.mel import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import load_whisper

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "weights" / "base.en.pt"
SAMPLE = ROOT / "data" / "samples" / "speech.wav"

pytestmark = pytest.mark.skipif(
    not (WEIGHTS.exists() and SAMPLE.exists()), reason="weights or sample missing"
)


@pytest.fixture(scope="module")
def ctx():
    ours = load_whisper(WEIGHTS)
    ref = ref_whisper.load_model("base.en", device="cpu", download_root=str(WEIGHTS.parent))
    tok = get_tokenizer()
    audio = load_audio(SAMPLE)
    mel = pad_or_trim(log_mel_spectrogram(audio), N_FRAMES)
    num_frames = int(len(audio) // 160)
    opts = ref_whisper.DecodingOptions(
        language="en", temperature=0.0, without_timestamps=True, fp16=False
    )
    with torch.no_grad():
        res = ref_whisper.decode(ref, mel, opts)
    text_tokens = [t for t in res.tokens if t < tok.eot]
    return ours, ref, tok, mel, num_frames, text_tokens, len(audio) / 16000


def test_alignment_heads_match_reference(ctx):
    _, ref, *_ = ctx
    assert np.array_equal(timing.ALIGNMENT_HEADS_BASE_EN, ref.alignment_heads.to_dense().numpy())


def test_dtw_matches_reference():
    rng = np.random.default_rng(0)
    for shape in [(5, 9), (12, 40), (7, 7), (20, 300), (1, 5)]:
        c = rng.standard_normal(shape)
        a, b = timing.dtw(c)
        ra, rb = ref_timing.dtw_cpu(c)
        assert np.array_equal(a, ra) and np.array_equal(b, rb)
    c = rng.integers(0, 3, (10, 25)).astype(float)  # many ties
    a, b = timing.dtw(c)
    ra, rb = ref_timing.dtw_cpu(c)
    assert np.array_equal(a, ra) and np.array_equal(b, rb)


def test_median_filter_matches_reference():
    x = torch.randn(3, 11, 50)
    for w in (3, 7):
        assert torch.equal(timing.median_filter(x, w), ref_timing.median_filter(x, w))


def test_split_into_words_matches_reference(ctx):
    _, _, tok, _, _, text_tokens, _ = ctx
    ours = timing.split_into_words(tok, text_tokens + [tok.eot])
    theirs = tok.split_to_word_tokens(text_tokens + [tok.eot])
    assert ours == theirs
    print("words:", ours[0])


def test_end_to_end_matches_reference(ctx):
    ours, ref, tok, mel, num_frames, text_tokens, duration = ctx
    mine = timing.word_timestamps(ours, tok, mel, text_tokens, num_frames)
    theirs = ref_timing.find_alignment(ref, tok, text_tokens, mel, num_frames)
    # The reference does punctuation merging in add_word_timestamps; apply it here.
    ref_timing.merge_punctuations(theirs, timing._PREPEND, timing._APPEND)
    theirs = [w for w in theirs if w.word]

    assert [w.word for w in mine] == [w.word for w in theirs]
    diff = max(
        max(abs(a.start - b.start), abs(a.end - b.end)) for a, b in zip(mine, theirs)
    )
    print(f"\nmax abs time diff vs reference: {diff:.6f} s")
    print(f"{'word':<14}{'start':>7}{'end':>7}")
    for w in mine:
        print(f"{w.word:<14}{w.start:7.2f}{w.end:7.2f}")
    assert diff <= 0.02

    starts = [w.start for w in mine]
    assert starts == sorted(starts)
    assert all(w.end >= w.start for w in mine)
    assert mine[-1].end <= duration + 0.5
    assert mine[0].start < 0.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_gpu_gives_the_same_word_times_as_cpu(ctx):
    ours, _, tok, mel, num_frames, text_tokens, _ = ctx
    on_cpu = timing.word_timestamps(ours, tok, mel, text_tokens, num_frames)
    try:
        on_gpu = timing.word_timestamps(ours.cuda(), tok, mel.cuda(), text_tokens, num_frames)
    finally:
        ours.cpu()
    assert [w.word for w in on_gpu] == [w.word for w in on_cpu]
    for a, b in zip(on_gpu, on_cpu):
        assert abs(a.start - b.start) <= 0.02 and abs(a.end - b.end) <= 0.02
        assert abs(a.probability - b.probability) < 1e-2
