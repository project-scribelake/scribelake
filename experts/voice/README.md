# Voice expert

The voice expert turns the speech in a video into text, with the start and end time of every word. It is our own PyTorch reimplementation of OpenAI Whisper `base.en`, built layer by layer, with OpenAI's trained weights loaded into it. On its own it lets users search a video for a phrase. Later it is the "voice" input of the ScribeLake cross-modal model. How the model works, layer by layer, is explained in [src/scribelake_voice/model/README.md](src/scribelake_voice/model/README.md).

## Install

You need Python 3.10+ and `ffmpeg` on the PATH.

```bash
cd experts/voice
python -m venv .venv
# Windows: .venv\Scripts\activate        Linux/Mac: source .venv/bin/activate
pip install -e ".[dev,reference]"
```

The `reference` extra installs OpenAI's `openai-whisper` package. We use it for the tokenizer, to download the weights, and to check our model against OpenAI's.

Download the `base.en` weights (about 140 MB) into `data/weights/`:

```bash
python -c "import whisper; whisper.load_model('base.en', device='cpu', download_root='data/weights')"
```

`data/` is not committed to git.

## Run the tests

```bash
python -m pytest -q
```

334 tests pass at the moment. Tests that need the weights, the sample clip or an NVIDIA GPU are skipped if those are missing.

One parity test compares with OpenAI's model to 1e-4 and depends on rounding. On an i7-13700H it misses that limit by a little when PyTorch uses all CPU threads, so set `OMP_NUM_THREADS=4` first (PowerShell: `$env:OMP_NUM_THREADS = 4`).

## Use it

```python
from scribelake_voice.audio import load_audio
from scribelake_voice.model.whisper import load_whisper
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.decode import greedy_decode, transcribe_audio
from scribelake_voice.model.mel import log_mel_spectrogram, pad_or_trim, N_SAMPLES
from scribelake_voice.model.timing import word_timestamps

model = load_whisper("data/weights/base.en.pt")
tok = get_tokenizer()
audio = load_audio("my_video.mp4")            # any audio or video -> 16 kHz mono

# Baseline: exactly like OpenAI (reads the first 30 s)
print(transcribe_audio(model, tok, audio))

# Our change: the real length, shorter or longer than 30 s
print(transcribe_audio(model, tok, audio, variable_length=True))

# Loud audio: cut the text if the model gets stuck repeating one phrase
print(transcribe_audio(model, tok, audio, loop_guard=True))

# Word times (baseline 30 s window)
mel = log_mel_spectrogram(pad_or_trim(audio, N_SAMPLES))
tokens = greedy_decode(model, mel[None], tok)
num_frames = min(len(audio), N_SAMPLES) // 160
for w in word_timestamps(model, tok, mel, tokens, num_frames):
    print(f"{w.word:>12} {w.start:6.2f} {w.end:6.2f}")
```

## Folder map

```
src/scribelake_voice/
  audio.py          any audio/video file -> 16 kHz mono waveform (ffmpeg)
  record.py         the shared output record and its validator (local copy until #1 is merged)
  model/
    README.md       architecture explained block by block
    mel.py          waveform -> log-mel spectrogram
    blocks.py       attention, residual blocks, position table
    encoder.py      audio encoder (with variable_length switch, layer outputs, freeze_layers)
    rotary.py       rotary positions for the encoder (off by default)
    decoder.py      text decoder
    whisper.py      full model, our optional layers (ArchOptions), loading of weights
    tokenizer.py    OpenAI's tokenizer (reused)
    decode.py       greedy decoding loop, transcribe_audio, guard against stuck text (off by default)
    kvcache.py      key/value cache for faster decoding
    timing.py       word timestamps (cross-attention + DTW)
    ctc.py          word times from the CTC head: training loss and aligner (off by default)
    heads.py        tag head (speech, music, noise per 20 ms) and confidence head (is this word right?)
  train/
    data.py         LibriSpeech reader, music/noise mixing, variable-length batches
    finetune.py     fine-tuning script
    evaluate.py     WER table: baseline vs fine-tuned checkpoints
    evaluate_timing.py  word time errors: attention vs CTC head, against LibriSpeech alignments
    confidence.py   second stage: trains and scores the confidence head, counts words invented without speech
    speed.py        stops Windows from slowing down long runs
scripts/download_librispeech.py   downloads LibriSpeech subsets
TRAIN_ON_GPU.md                   step-by-step sheet for the GPU training runs
```

## Status

| Part | State |
|---|---|
| Our Whisper with OpenAI's weights | Done. All 245 weight tensors identical, same tokens and text as OpenAI |
| Key/value cache | Done. Same tokens as without it, about 1.8x faster decoding |
| Word timestamps | Done. Identical to OpenAI's on our sample clip |
| Variable-length input (`encoder.variable_length`) | Done. Off = identical to OpenAI, on = any length |
| Fine-tuning pipeline (music/noise, variable length, resume) | Done. Runs A to G trained on a 6 GB laptop GPU (#5), results below |
| Rotary positions (`--positions rope`) | Trained (run D). Read in one pass, better than run B on 60 and 90 s, but worse on short clips and in 30 s pieces, so **not used in run G** |
| Word times from a CTC head (`--ctc-weight 0.3`) | Trained (runs E and G) |
| Speech, music and noise tags from a tag head (`--tag-weight 0.1`) | Trained (runs F and G) |
| Confidence per written word (`train/confidence.py`, run after fine-tuning) | Trained on run F. Not better than Whisper's own word probability, so we use that probability with a fitted scale and shift |

## Numbers measured so far

Accuracy is always one number: **WER**, wrong words per 100 spoken words (lower is better).

### After training (#5), on `dev-clean`

These are **development** scores: we used them to choose settings, so they are a little optimistic, above all those with `--loop-guard`, which we added after G got stuck on these same clips. The final test (`test-clean` with songs and noise no run has heard) has not been run yet.

`base.en` is OpenAI's unchanged model. B is trained on variable length (2 to 60 s) with music and noise. E is B with the CTC head, F is B with the tag head, and G has both. All four: 4000 steps, same data and same seed (in F and G about 1 clip in 10 is music or noise without speech). 200 clips per short row, padded to 30 s, OpenAI's text normaliser, `--loop-guard` on.

| | base.en | B | E | F | G |
|---|---|---|---|---|---|
| Clean | 4.16 | 3.44 | 3.54 | 3.44 | 3.61 |
| Music 10 dB | 5.95 | 5.02 | 5.14 | 5.07 | 5.35 |
| Music 0 dB | 21.91 | 16.03 | 15.93 | 16.68 | 16.61 |
| Synthetic noise 10 dB | 7.96 | 6.42 | 6.42 | 6.58 | 6.72 |
| Synthetic noise 0 dB | 33.36 | 26.96 | 26.66 | 27.05 | 27.15 |
| Real noise 10 dB | 4.98 | 4.37 | 4.40 | 4.23 | 4.47 |
| Real noise 0 dB | 13.77 | 11.07 | 11.03 | 11.30 | 11.17 |
| **These 7 together** | 13.16 | 10.47 | 10.44 | 10.62 | 10.72 |
| 60 s, one pass | 64.26 | 18.22 | 10.68 | 8.62 | 9.70 |
| 90 s, one pass (longer than in training) | 95.42 | 56.99 | 55.15 | 59.78 | 59.44 |
| 60 s, in 30 s pieces | 29.28 | 3.63 | 3.59 | 3.51 | 3.65 |
| 90 s, in 30 s pieces | 27.82 | 3.32 | 3.56 | 3.50 | 3.62 |

- **Read long audio in 30 s pieces.** One pass is worse at 60 s and fails at 90 s. OpenAI's own long method gives `base.en` 3.75 (60 s) and 4.38 (90 s), and the differences to our pieces are within chance (G: -0.72 to 0.46 at 60 s, 30 clips; -3.18 to 0.70 at 90 s, 20 clips).
- **Better than `base.en`:** all four, on the 7 short rows together (G: 1.85 to 3.03 points, 95% range). Row by row, G's lead is within chance on clean speech, music at 10 dB and real noise at 10 dB, and outside chance on the other four.
- **G pays a little for doing everything:** 0.28 points worse than E (0.04 to 0.53), and level with B and F within chance.
- **Without `--loop-guard`** the 7 together are 14.61, 10.47, 10.44, 10.64 and 11.95. One phrase repeated over and over in 2 of 1,400 clips costs G those 1.2 points.

What else G gives:

| | G | To compare |
|---|---|---|
| Word starts within 50 ms, clean speech, correct text given | 94.8% | 44.9%: `base.en`, cross-attention + DTW |
| Word ends within 50 ms | 82.1% | 46.7% |
| Speech tag, F1 per 20 ms | 0.988 | 0.704: always saying yes |
| Music tag | 0.879 | 0.531 |
| Noise tag (finds only 19% of quiet noise) | 0.789 | 0.544 |
| Words written per minute when nobody speaks, `--allow-silence`: music, singing, noise | 0.2, 0, 0 | 16, 135, 45: `base.en` without OpenAI's silence filter. Some of the 135 are really sung words |

The word times are after removing each method's constant shift, measured on other dev clips. The tag clips are our own mixes, partly without speech.

Runs A and C had only 1000 steps, and A also had 4 encoder tensors frozen by mistake, so they are not in the table. After 1000 steps, freezing 2 layers (C) made no clear difference to B on short clips.

### Before training

**Baseline (OpenAI's `base.en`, unchanged).** Small CPU test on 20 LibriSpeech sentences only, so treat as a first look:

| Condition | WER |
|---|---|
| Clean | 4.75 |
| Music at 10 dB | 4.75 |
| Music at 0 dB | 5.13 |
| Noise at 10 dB | 6.08 |
| Noise at 0 dB | 38.59 |
| Long clip (~45 s), one pass | 41.64 |
| Long clip (~45 s), 30 s window | 38.43 |

The music rows used a crude built-in synthetic music, not real songs.

**Variable-length check, before any training:**
- 7 s clip: same correct text, 1.0 s instead of 2.1 s (no 23 s of padding to process).
- 45 s clip in one pass: reads past 30 s but skips content. The model has only learned from 30 s windows, so long inputs need fine-tuning.

## Plan

Runs A to G are trained and scored on development data (commands in [TRAIN_ON_GPU.md](TRAIN_ON_GPU.md)). Next: one final test on `test-clean`, `data/music-test` and `data/noise-test`, with every setting fixed before it starts.

## Still open

- Issue #2 evaluation: WER and timestamp error on about 70 LibriSpeech clips. Timestamp error needs reference word times, which LibriSpeech does not include.
- Save the encoder's internal features with timestamps, for the core.
- A `VoiceExpert` class that returns shared records, and phrase search.
- Switch to the shared record from issue #1 once it is merged.
- Decide whether `openai-whisper` (needed for the tokenizer) moves from the optional `reference` extra into the main dependencies.
