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
| Fine-tuning pipeline (music/noise, variable length, resume) | Built and tested on a 6 GB laptop GPU. First runs in progress (#5), **no results yet** |
| Rotary positions (`--positions rope`) | Built and tested. **Not trained yet** |
| Word times from a CTC head (`--ctc-weight 0.3`) | Built and tested. **Not trained yet** |
| Speech, music and noise tags from a tag head (`--tag-weight 0.1`) | Built and tested. **Not trained yet** |
| Confidence per written word (`train/confidence.py`, run after fine-tuning) | Built and tested. **Not trained yet** |

## Numbers measured so far

Accuracy is always one number: **WER**, wrong words per 100 spoken words (lower is better).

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

Three training runs on a GPU, then compare with the unchanged baseline (instructions in [TRAIN_ON_GPU.md](TRAIN_ON_GPU.md)):

- **Run A (control):** fine-tune on speech with music and noise, normal 30 s windows.
- **Run B:** same, plus variable-length inputs (2 to 60 s).
- **Run C:** like B, with the first 2 encoder layers frozen.

If B beats A on long audio, the variable-length change is what helped.

## Still open

- Issue #2 evaluation: WER and timestamp error on about 70 LibriSpeech clips. Timestamp error needs reference word times, which LibriSpeech does not include.
- Save the encoder's internal features with timestamps, for the core.
- A `VoiceExpert` class that returns shared records, and phrase search.
- Switch to the shared record from issue #1 once it is merged.
- Real music data for training (now a synthetic stand-in).
- Decide whether `openai-whisper` (needed for the tokenizer) moves from the optional `reference` extra into the main dependencies.
