# Voice expert

The voice expert turns the speech in a video into text, with the start and end time of every word. It is our own PyTorch reimplementation of OpenAI Whisper `base.en`, built layer by layer, with OpenAI's trained weights loaded into it. On its own it lets users search a video for a phrase. Later it is the "voice" input of the ScribeLake cross-modal model. How the model works, layer by layer, is explained in [src/scribelake_voice/model/README.md](src/scribelake_voice/model/README.md).

## Install

You need Python 3.10+ and `ffmpeg` on the PATH.

```bash
cd experts/voice
python -m venv .venv
# Windows: .venv\Scripts\activate        Linux/Mac: source .venv/bin/activate
pip install -e ".[dev]"
```

This also installs OpenAI's `openai-whisper` package. We use it for the tokenizer, to download the weights, and to check our model against OpenAI's.

Download the `base.en` weights (about 140 MB) into `data/weights/`:

```bash
python -c "import whisper; whisper.load_model('base.en', device='cpu', download_root='data/weights')"
```

`data/` is not committed to git.

## Run the tests

```bash
python -m pytest -q
```

400 tests pass at the moment. Tests that need the weights, the sample clip or an NVIDIA GPU are skipped if those are missing.

One parity test compares with OpenAI's model to 1e-4 and depends on rounding. On an i7-13700H it misses that limit by a little when PyTorch uses all CPU threads, so set `OMP_NUM_THREADS=4` first (PowerShell: `$env:OMP_NUM_THREADS = 4`).

## Use it

**Read a whole recording** with two models together: OpenAI's `base.en` writes the text, and our run G times the words and says where there is speech, music or noise. This is what we recommend for real videos, see "Two models together" below. The files are not in git: ask the team for both folders, `G` (290 MB) and `base` (145 MB), and put them in `runs/`. Each holds a `model.pt` and the small `voice.json` that belongs to it. (`runs/base/model.pt` is OpenAI's `base.en.pt` under another name.)

```python
from scribelake_voice.transcribe import VoiceExpert

expert = VoiceExpert.load("runs/base/model.pt", helper="runs/G/model.pt")   # uses the GPU if there is one
reading = expert.read("my_video.mp4")          # any audio or video, any length

print(reading.text)
for w in reading.words:
    print(f"{w.text:>12} {w.start:6.2f} {w.end:6.2f}  sure: {w.confidence:.2f}")
print(reading.tags["music"])                   # [(start, end), ...] in seconds
print(reading.stuck)                           # where the model got stuck and words are missing
print(reading.unwritten)                       # where there seems to be speech, but nothing was written
print(reading.doubtful)                        # words where nobody seems to speak: often invented, sometimes sung
records = reading.records("my_video")          # one shared record per word
```

Or from a terminal:

```bash
python -m scribelake_voice.transcribe read my_video.mp4 --checkpoint runs/base/model.pt --helper runs/G/model.pt --out my_video.json
```

It reads in pieces of at most 29 s, cut at the quietest moment, and cuts a text that got stuck. Good to know:

- **`base.en` writes something even when nobody speaks:** in our test in all 40 clips without speech, G alone in 1 of 40. Most of these words are marked, see `reading.doubtful`. `reading.unwritten` hardly ever comes with `base.en`, because it needs a piece without any text. If silence matters most, use G alone.
- One model alone works too: `VoiceExpert.load("runs/G/model.pt")`. **On real videos G's text is worse than `base.en`'s**, above all for modern names ("space eggs" for SpaceX). See "Real videos" below.
- Doubtful words stay in the text, because some are probably sung. Drop them only if song lyrics do not matter to you.
- `base.en` writes digits ("2024"). Words with digits get less exact times.
- G alone writes small letters only, without punctuation or digits ("twenty three"), because its training texts look like that. It also learned their old spelling: "to morrow", "to day", "to night". A search for "tomorrow" has to look for both.
- With loud music or noise, or people who talk without a pause, there may be no quiet moment. Then a word can be cut in two.
- `base.en` alone works as well, but then there are no tags, no `unwritten` and no `doubtful`, and the word times are less exact.

**The parts one by one**, for experiments:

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
  transcribe.py     VoiceExpert: reads a whole recording (text, word times, confidence, tags, records)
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
    mix.py          averages a trained model with the one it started from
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

### Final test (#5): `test-clean`

Run once, on 2026-12-27, with speech, songs and noise that no run was trained on or chosen with. The model, the settings and the main comparison were written down before it started.

`base.en` is OpenAI's unchanged model. B is trained on variable length (2 to 60 s) with music and noise. E is B with the CTC head, F is B with the tag head, and G has both. All four: 4000 steps, same data and same seed (in F and G about 1 clip in 10 is music or noise without speech). 500 clips per short row, padded to 30 s, OpenAI's text normaliser, `--loop-guard` on, `--allow-silence` not used.

| | base.en | B | E | F | G |
|---|---|---|---|---|---|
| Clean | 4.09 | 3.84 | 3.99 | 3.68 | 4.03 |
| Music 10 dB | 5.18 | 4.84 | 4.85 | 4.83 | 4.97 |
| Music 0 dB | 14.73 | 11.94 | 11.92 | 12.45 | 12.53 |
| Synthetic noise 10 dB | 7.88 | 6.75 | 7.06 | 6.72 | 7.16 |
| Synthetic noise 0 dB | 34.34 | 28.26 | 28.81 | 29.10 | 29.07 |
| Real noise 10 dB | 5.67 | 5.02 | 5.20 | 5.29 | 5.31 |
| Real noise 0 dB | 13.62 | 11.20 | 11.25 | 11.53 | 11.23 |
| **These 7 together** | **12.21** | **10.26** | **10.44** | **10.51** | **10.62** |
| The same without `--loop-guard` | 13.82 | 10.51 | 10.44 | 10.76 | 10.87 |
| ~45 s, best way to read it | 3.37 | 3.58 | 3.87 | 3.78 | 3.84 |
| 60 s, best way to read it | 3.76 | 3.73 | 4.40 | 3.76 | 4.48 |
| 90 s, best way to read it | 4.66 | 4.37 | 4.32 | 4.17 | 4.34 |
| 60 s, one pass | 62.36 | 17.81 | 14.35 | 12.86 | 11.69 |
| 90 s, one pass (longer than in training) | 94.61 | 57.93 | 56.57 | 59.42 | 57.74 |

"Best way to read it": our models in 30 s pieces, `base.en` with OpenAI's long method and its retries. The three long rows have 50, 75 and 50 clips.

- **Main result:** on the 7 short rows together, G makes 1.60 fewer errors per 100 words than `base.en` (95% range 1.19 to 2.03). Without the guard it is 2.95 fewer (1.85 to 4.19). B, E and F are better than `base.en` too (1.95, 1.77 and 1.70).
- **The gain is in loud music and in noise, not on clean speech.** Row by row, G's lead is outside chance for music at 0 dB, both synthetic noises and real noise at 0 dB. Clean (-0.06, range -0.50 to 0.39), music at 10 dB and real noise at 10 dB are within chance.
- **B has the lowest WER with the guard.** G is 0.35 behind it (0.17 to 0.53). Without the guard, E is lowest and G is within chance of B. We trained each model once, so part of these small gaps can be luck. G's distance to E and F is within chance.
- **No gain on long clean audio.** Read in the best way, 11 of the 12 comparisons with `base.en` are within chance. The other one, F at 90 s (0.49 better, 0.02 to 1.02), is only just outside. At 60 s, E and G wrote one long passage twice, which `--loop-guard` does not catch.
- **Do not read long audio in one pass.** It is worse at 60 s and fails at 90 s for every model.

What else G gives:

| | G | To compare |
|---|---|---|
| Word starts within 50 ms, clean speech, correct text given | 93.3% | 43.2%: `base.en`, cross-attention + DTW |
| Word ends within 50 ms | 83.4% | 45.0% |
| Word starts within 50 ms, synthetic noise at 0 dB | 85.4% | 40.4% |
| Speech tag, F1 per 20 ms, all 820 clips | 0.984 | 0.823: always saying yes |
| Music tag | 0.848 | 0.548 |
| Noise tag | 0.667 | 0.427 |
| Word confidence: how well it ranks right above wrong words (AUROC) | 0.951 | 0.5: guessing |
| Word confidence: average gap to the real share of right words (ECE) | 0.003 | 0.019: before the fitted scale and shift |
| Words written per minute when nobody speaks, `--allow-silence`: music, singing, noise | 0, 4.9, 0 | 20, 182, 43: `base.en` without OpenAI's silence filter |

**Tags:** 120 of the 820 clips have no speech, and there music and noise are easy to hear. On the 700 clips with speech alone, F1 is 0.704 for music and 0.490 for noise (always yes: 0.400 and 0.396). Behind speech, G finds only 19% of the noise at 10 dB, and it sometimes mixes the two up: loud music is also called noise in 28 to 38% of the frames.

**Nobody speaks:** 14 of `base.en`'s 120 clips are stuck, and there is no loop guard in these numbers. Without the stuck clips it writes 12, 98 and 7 words per minute. G had no stuck clip.

**Confidence** is Whisper's usual word probability. Our part is only the scale and shift.

The word times are after removing each method's constant shift, measured on `dev-clean`. The scale and shift of the confidence come from `dev-clean` too. The 4.9 comes from 1 song of 40, and both numbers for singing can contain really sung words. With `--allow-silence`, G wrote nothing in 1 of 700 clips with speech (music louder than the voice).

**What this test does not show:** more clips give more sentences, but not more kinds of songs, noises or speakers. All speech is read aloud from books, and the music and noise are mixed in by us. The long clips are glued from separate sentences, so they also miss a weakness of F and G that we found later (see "Reading a real, continuous recording" below).

**All runs on development data** (`dev-clean`, 200 clips, used to choose settings, without `--loop-guard`):

| Run | Steps | Clean | Music 0 dB | Synthetic noise 0 dB | Real noise 0 dB | 7 together | 60 s, one pass |
|---|---|---|---|---|---|---|---|
| base.en | - | 4.16 | 21.91 | 43.55 | 13.77 | 14.61 | 64.26 |
| A: fixed 30 s windows | 1000 | 3.98 | 17.79 | 32.22 | 12.14 | 11.93 | 52.19 |
| B: variable length | 1000 | 3.56 | 18.33 | 32.31 | 12.47 | 11.89 | 187.05 |
| C: B, 2 layers frozen | 1000 | 3.63 | 19.07 | 32.80 | 12.14 | 12.09 | 196.17 |
| B again | 4000 | 3.44 | 16.03 | 26.96 | 11.07 | 10.47 | 22.71 |
| D: B with rotary positions | 4000 | 9.03 | 42.34 | 47.64 | 37.96 | 30.05 | 12.33 |
| E: B with word times | 4000 | 3.54 | 15.93 | 26.66 | 11.03 | 10.44 | 10.68 |
| F: B with tags | 4000 | 3.44 | 16.68 | 27.15 | 11.30 | 10.64 | 8.62 |
| G: B with both | 4000 | 3.61 | 16.61 | 31.80 | 15.07 | 11.95 | 9.70 |

- Compare only runs with the same number of steps. A and the first B also had 4 encoder tensors frozen by mistake.
- Short clips are padded to 30 s here, for every run. Only D suffers from it: at real length D is better (clean: 4.95), but still worse than B.
- G got stuck in 2 clips, which is why we added `--loop-guard`. With it, base.en, B, E, F and G have 13.16, 10.47, 10.44, 10.62 and 10.72 for the 7 together: G's lead over `base.en` was larger here than in the final test (2.43 against 1.60).

**By clip length, read in one pass** (`dev-clean`, without `--loop-guard`, WER):

| Run | Steps | 5 s | 15 s | 30 s | 45 s | 60 s | 90 s |
|---|---|---|---|---|---|---|---|
| base.en | - | 5.63 | 10.70 | 12.06 | 51.23 | 64.26 | 95.42 |
| A: fixed 30 s windows | 1000 | 4.88 | 4.59 | 3.62 | 43.46 | 52.19 | 94.86 |
| B: variable length | 4000 | 3.93 | 4.38 | 3.36 | 9.37 | 22.71 | 122.59 |
| D: B with rotary positions | 4000 | 5.12 | 5.50 | 4.91 | 9.10 | 12.33 | 31.92 |

`base.en` and A read the 5 and 15 s clips padded to 30 s, as they expect. Without padding they mostly get stuck there. 90 s is longer than any clip in the training.

### Reading a real, continuous recording (`dev-clean`)

Measured after the final test, so these are development results. The long clips of the final test are glued from separate sentences. A real recording is different: a cut every 30 s often falls inside a sentence, and then G (and F even more) sometimes writes nothing at all for that piece. Silence at the end of the piece makes this rare, so `VoiceExpert` reads at most 29 s at once. It also cuts at the quietest moment, which removes more errors.

WER of G on 49 recordings (the first 14 utterances of a chapter, in order), used to choose how to cut:

| How the recording is cut | Clean | Music 5 dB | Noise 5 dB | Pieces without any text |
|---|---|---|---|---|
| Every 30 s | 6.07 | 9.19 | 10.08 | 5, 2 and 5 of 194 |
| Every 29 s | 4.28 | 8.62 | 7.97 | 0, 2 and 0 of 201 |
| At the quietest moment, at most 30 s | 3.68 | 7.79 | 7.42 | 0 |
| At the quietest moment, at most 29 s (`VoiceExpert`) | 3.70 | 7.92 | 7.48 | 0 |

WER on the other 48 recordings (85 minutes), not used to choose anything:

| | base.en, OpenAI's long method with retries | B | E | F | G | G, cut every 30 s |
|---|---|---|---|---|---|---|
| Clean | 3.70 | 3.29 | 3.39 | 3.29 | 3.37 | 10.01 |
| Music 5 dB | 10.38 | 8.59 | 8.73 | 8.85 | 8.98 | 12.79 |
| Noise 5 dB | 6.75 | 6.16 | 6.42 | 6.33 | 6.44 | 11.56 |

- With music, G is better than `base.en` by 1.40 (95% range 0.47 to 2.47). Clean (0.33 better) and noise (0.32 better) are within chance.
- B is lowest in every row, on clean speech together with F. G is 0.28 behind B with noise (0.11 to 0.47, outside chance), 0.39 with music (-0.01 to 0.77) and 0.08 on clean speech (within chance). G's distance to E and F is within chance.
- The two halves share 27 of 40 speakers and the same songs and noises. The speech is read from books, with a pause between most sentences. People who talk through each other, or without pauses, are not tested.

**`VoiceExpert` with G, other checks on `dev-clean`:**

- **Word times:** in clips of about 45 s, 92.8% of the word starts and 82.1% of the ends are within 50 ms, for words that G wrote itself and got right.
- **Tags as time spans:** F1 0.972 for speech, 0.868 for music and 0.807 for noise, about the same as per 20 ms (0.975, 0.874, 0.813).
- **Confidence:** AUROC 0.957, ECE 0.014.
- **The glued long clips** (20, 30 and 20 clips of about 45, 60 and 90 s): WER 4.57, 3.27 and 2.92. Cut every 30 s, as in the final test: 4.98, 3.65 and 3.62.
- **Loud noise (0 dB), 80 clips each:** the same WER with real noise (9.09). With synthetic noise 27.03 instead of 26.86, because it now writes nothing in 3 clips, where it wrote a few mostly wrong words before. `unwritten` reports all 3.
- **One hour of speech in one recording:** read in 78 s on an RTX 4050 Laptop with less than 1 GB of GPU memory, WER 3.38, nothing reported as missing.
- **The `unwritten` warning** also comes for songs: in 6 of 40 clips with singing and no speech, and in 0 of 80 with only instruments or noise. In 140 clips with speech it came once, and there the last 5.6 s were really missing. A piece of which only a part was written is not reported.

### Real videos

A first small test after everything else: three public-domain NASA videos from Wikimedia Commons, chosen before we saw any result. WER against their captions, which have a few mistakes of their own:

| | base.en, OpenAI's long method with retries | G (`VoiceExpert`) |
|---|---|---|
| [Moon lander interviews](https://commons.wikimedia.org/wiki/File:NASA_Picks_SpaceX_for_Artemis_Human_Lunar_Lander_Development.webm), with music (463 words) | 3.7 | 8.2 |
| [Kennedy Space Center film](https://commons.wikimedia.org/wiki/File:Kennedy_Space_Center_50th_Anniversary_Video_WrGEU5irS8o.webm), old recordings with loud music (65 words) | 26.2 | 66.2 |
| [Black hole simulation](https://commons.wikimedia.org/wiki/File:Supercomputer_Simulation_Reveals_Supermassive_Black_Holes.webm), music only, nobody speaks | wrote 11 invented words | wrote nothing |

- **On these videos G is worse than `base.en`.** In the final test it was better, but all speech there is from audiobooks.
- **Modern names go wrong:** "space eggs" for SpaceX, "loki martin" for Lockheed Martin. B, E and F make the same mistakes, so the likely cause is that we trained only on old audiobooks. Most ordinary sentences are right.
- **G wrote nothing for Kennedy's speech** and for "Godspeed, John Glenn", but reported both places in `unwritten`. When we forced it to write, much of the text was invented.
- Only two of the videos contain speech, so the size of the gap is uncertain.

### Mixing G with `base.en`

Averaging the weights of a fine-tuned model with those of the original can bring back what the fine-tuning lost. It is a published technique (WiSE-FT) and needs no training. We mixed all 245 shared weight tensors. The word-time head and the tag head exist only in G and were kept unchanged. The rule for choosing a mix was written down before the first result: the lowest errors relative to `base.en`, averaged over `dev-clean` and the first group of videos, as long as speech F1 stays at 0.95 or more and word starts stay within 5 points of G's.

| | `base.en` | 25% G | 50% G | 75% G | G |
|---|---|---|---|---|---|
| `dev-clean`, 7 short conditions together (WER) | 13.16 | 11.97 | 11.29 | 10.75 | 10.72 |
| 6 real videos used for choosing, 1816 words (WER) | 15.09 | 15.42 | 17.73 | 19.99 | 23.90 |
| Tags on `dev-clean`: speech F1 | no tags | 0.884 | 0.929 | 0.962 | 0.975 |
| Word starts within 50 ms, `dev-clean` | not measured here | 94.2% | 94.3% | 93.3% | 92.8% |
| Words written in 40 clips without speech | not measured here | 241 | 81 | 37 | 39 |
| The rule's score (`base.en` = 1, lower is better) | 1.00 | 0.97 | 1.02 | 1.07 | 1.20 |

On all videos `base.en` reads with OpenAI's long method and retries, G and the mixes with `VoiceExpert`, so those gaps contain the reading method too. Two of the 6 choosing videos are the ones from the section above, where G's result was already known.

The 25% mix has the lowest score, but its tags fail the rule, probably because the tag head was trained on G's encoder. So the rule picks 75%, although by the same score that mix is worse than plain `base.en`. That mix was then checked once on 5 other captioned videos that no model had read before:

| 5 unseen videos, 1638 words | `base.en` | 75% G | G |
|---|---|---|---|
| WER together | **5.25** | 8.42 | 10.50 |

- **Mixing helps, but not enough.** Against the captions, the 75% mix beats G on all 5 unseen videos and is behind `base.en` on all 5, on two of them by a single word. We did not make it the new model.
- **One caption file has a gap.** In one video the captions miss a spoken sentence of 15 words. G and the mix wrote it, `base.en` skipped it. With that sentence counted, the mix is ahead of `base.en` on that video, and the totals are 6.1 / 7.4 / 9.5. We found this after seeing the results and did not check the other captions against the sound, so the table keeps the original numbers.
- With 25% or 50% G, "SpaceX" is written right 6 times, as often as with `base.en`. With 75% it is right once, with G never. All 6 are in one video.
- 11 videos are still a small test. Two more were left out: one has on-screen text as captions, not speech, and in the other every caption line is repeated (dropped before any model read it).

**New heads for the 25% mix.** We trained only its word-time and tag heads again (`--heads-only`: 4000 steps with G's data and settings, every other weight stays the same to the last bit). The marks to pass were written down before the start:

| `dev-clean` | needed | 25% mix, G's heads | 25% mix, new heads | G |
|---|---|---|---|---|
| Speech F1 | 0.95 | 0.884 | 0.951 | 0.975 |
| Music F1 | 0.844 | 0.701 | **0.772** | 0.874 |
| Noise F1 | 0.783 | 0.712 | **0.751** | 0.813 |
| Word starts within 50 ms | 93.2% | 94.2% | **93.1%** | 92.8% |

- **It did not pass.** Music and noise are clearly too low, word starts by 0.1 points. Each head is one small layer that can only use what the encoder already gives it. That may be the limit here, but we did not test it. The videos chosen for a last check were not read at that time.
- **Many of the 241 words "without speech" are probably sung.** 153 of them are in 4 clips from 4 different songs. All 4 songs are marked as having singing, and the words read like lyrics (not checked against the songs). G's speech tag still says that nobody speaks at 68 of these 153, and at all 88 words in the other 36 clips. In 140 clips with speech it would wrongly drop 2 of 2362 right words. The new heads' own speech tag catches 114 of the 241 words and drops none of the 2362.

### Two models together

One model writes the text, G gives the tags (`VoiceExpert.load(writer, helper=G)`). The writer times its own words if it has a CTC head. `base.en` has none, so G times the words for it. We tried two writers: `base.en` itself, and G25, the 25% mix from the section above.

**Real videos.** 8 new captioned videos from Wikimedia Commons were read once for this table. They were chosen by fixed rules for length and captions, before any model had read them. The second row adds the 5 videos from the check above. The 6 videos in the third row were used to choose the mix, so G25's number there is too good. All columns but the first were read with `VoiceExpert`. WER:

| | `base.en`, OpenAI's long method | `base.en` + G | G25 + G | G alone |
|---|---|---|---|---|
| 7 new videos, 2256 words | 7.71 | **7.00** | 7.93 | 12.50 |
| All 12 videos not used to choose the mix, 3894 words | 6.68 | **6.32** | 6.86 | 11.66 |
| 6 videos used to choose the mix, 1816 words | **15.09** | 17.07 | 15.42 | 23.90 |
| All 18 videos, 5710 words | **9.35** | 9.74 | 9.58 | 15.55 |

- **We recommend `base.en` + G for real videos.** On the 12 videos it makes 0.54 fewer errors per 100 words than G25 + G (95% range over the videos 0.09 to 1.13).
- **Its text is about as good as with `base.en` alone, not better.** G does not change the text, only the way of reading differs. On the 12 videos that gives 0.36 fewer errors per 100 words (0.87 fewer to 0.17 more), on all 18 it gives 0.39 more (0.58 fewer to 1.88 more). Both are within chance. The gain is the tags and the word times. Both were measured only on audiobooks, never on real videos.
- **Careful with music and old recordings.** In the Kennedy film (65 words) `base.en` + G invented whole sentences: 41 errors, `base.en` alone made 17. G marked 25 words there as doubtful, and without them 17 errors are left. In "Free-Speech-Cloud-Film" (240 words) it made 123 errors against 103, mostly because it left out more words (81 against 52). The 22 doubtful words there are song lyrics, which the captions include, so dropping them made it worse (132). The other 16 videos have only 9 doubtful words together. The 7 new videos could not show this problem: we chose only videos whose captions never stop for more than 8 s.
- **This choice was made after seeing the results.** The comparison planned before was G25 + G against `base.en`: 0.22 more errors on the 7 new videos (0.52 fewer to 1.09 more). That is within the limit of 0.5 set before, but a gap of about 1 is not ruled out. New videos should confirm the choice.
- One of the 8 videos was left out by a rule set before: every reader made more than 80 errors per 100 words there. Its speech is mostly not in English, and the captions are a translation. Another video had no sound and was replaced by the next on the list before anything was read.

<details><summary>The videos, by their names on Wikimedia Commons</summary>

- **Used to choose the mix (6):** the two NASA videos with speech from "Real videos" above, "Raising Awareness for Wikipedia- Lesson from Nigeria", "Airplane Turbulence explained by simpleshow foundation", "Astronaut Moments- Christina Koch" and "Free-Speech-Cloud-Film".
- **First check (5):** "What is The Black Ducks", "Open Data - explained in a nutshell", "Prisoners of war - The Laws of War - ICRC", "Making Laws (UK)" and "AI - Augmenting Human Perception".
- **New (7):** "DAReS - How to create an account for Wikibooks", "Basic Income, a new human right", "B-36 bomber", "WP25 Anthem video - alternate cut", "Be Best", "GibraltarpediA introduction video" and "BOT Candidate - Ravan J Al-Taie". Left out: "PBBM Message on Death Threats".

</details>

**`dev-clean`** (audiobooks, partly with music or noise mixed in):

| | `base.en` + G | G25 + G | G alone |
|---|---|---|---|
| 7 short conditions together (WER of the writer alone) | 13.16 | 11.97 | 10.72 |
| Speech / music / noise F1 | 0.975 / 0.874 / 0.813 | the same | the same |
| Word starts within 50 ms | 92.8% | 94.2% | 92.8% |
| Words written in 40 clips without speech, lyrics included | 360 | 241 | 39 |
| of these marked as doubtful | 275 | 154 | 14 |
| Right words marked as doubtful, in 140 clips with speech | 2 of 2336 | 2 of 2362 | 2 of 2428 |

- **Of the two writers, G25 is better on audiobook speech with music or noise** (G alone is better still). On real videos only the 6 used to choose the mix show such a gain (15.42 against 17.07), because of the two films named above. The 12 others do not.
- **Doubtful words** are marked, not deleted. In songs the mark also hits words that are probably sung.
- **Word confidence** of `base.en` + G: AUROC 0.902, ECE 0.021 (G alone: 0.957 and 0.014).
- G25 + G had marks to pass on `dev-clean`, written down first. A first version took the word times from G and missed one of them (92.8%, needed 93.2%). We then let G25 time its own words, which was already known to give 94.2%. The marks did not change. `base.en` + G was not part of that plan. With 92.8% it would miss the same mark.
- **Cost** of `base.en` + G against G alone: 1.0 GB of GPU memory instead of 0.7 GB, and 16.7 s instead of 14.8 s to read 10 minutes of speech (RTX 4050 Laptop).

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

Runs A to G are trained and the final test is done (commands in [TRAIN_ON_GPU.md](TRAIN_ON_GPU.md)). **For real videos we recommend two models together: `base.en` for the text, G for the tags and the word times.** No model of ours beats `base.en`'s text on real videos yet. For audiobooks, or when silence matters, use G alone: of our runs only G has both tags and word times, and it writes almost nothing when nobody speaks. B's text is slightly better on audiobooks, but B writes 39 to 136 words per minute when nobody speaks (on `dev-clean`), so it only fits audio that always contains speech.

Choose any later change on `dev-clean`: `test-clean` has now been used.

## Still open

- Better text on real videos: train again with modern speech added. And a larger test with real videos.
- A passage written twice in a row, and quiet noise behind speech.
- Issue #2 evaluation: WER and timestamp error on about 70 LibriSpeech clips. Timestamp error needs reference word times, which LibriSpeech does not include.
- Save the encoder's internal features with timestamps, for the core.
- Phrase search in the records of `VoiceExpert`, also for the old spelling ("to morrow").
- Switch to the shared record from issue #1 once it is merged.
