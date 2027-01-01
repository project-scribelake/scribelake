# ScribeLake v2

ScribeLake v2 is a content auditing platform with two main features: **uploaded videos** and **live streams**. Given a video (or a stream, a few seconds at a time), it automatically finds the moments that break a platform's content policy and reports each one with a start time, end time, violation type and confidence score.

It looks for three kinds of violations:

- **Copyrighted background music**
- **Banned spoken words**
- **Banned visuals**

A swappable **policy profile** (YouTube, or another platform) maps each finding to an action: **flag**, **warn** or **allow**.

> Status: early design. The voice expert is built and trained. Tech choices below are suggestions, not decisions. Items marked **Open** are not yet settled.

## How it works

ScribeLake is built in three layers.

### 1. Expert models (isolated)

Three independent models, each useful on its own:

| Expert | Input | Output |
|---|---|---|
| [Voice](experts/voice/README.md) | Audio | Speech-to-text transcript with the start, end and confidence of every word, and where there is speech, music or noise |
| Lips | Video frames | Lip-reading text (video-to-text) |
| Music | Audio | When music plays (even under speech), labelled FREE / RISKY / UNKNOWN, with a free alternative |

### 2. Cross-modal model

A model on top of the experts, trained on video, audio and text together. It checks whether the voice, text and lip evidence agree and produces **one verdict per moment**.

### 3. Platform

- **Storage:** lakehouse (PySpark, Delta Lake)
- **Backend:** Python, with a REST API and a background job queue
- **Front end:** web app with upload, a timeline of flags, clickable timestamps, phrase search and metrics

## Standard record format

Every finding, from any layer, is stored in one shared record shape:

| Field | Description |
|---|---|
| `video_id` | Identifier of the source video |
| `start` | Start time of the moment |
| `end` | End time of the moment |
| `modality` | Source modality (voice, lips, music, visual, cross-modal) |
| `violation_type` | Kind of violation found |
| `voice_evidence` | Evidence flag from the voice expert |
| `text_evidence` | Evidence flag from the text/transcript |
| `lip_evidence` | Evidence flag from the lips expert |
| `confidence` | Confidence score for the finding |

**Open:** exact field types, time units, and the full list of violation types.

## Architecture

![ScribeLake architecture diagram](docs/architecture.png)

## Try the voice expert

You need Python 3.10+ and `ffmpeg`. `pip` installs the other packages, including OpenAI's `openai-whisper`, which we use for the tokenizer.

```bash
cd experts/voice
python -m venv .venv
# Windows: .venv\Scripts\activate        Linux/Mac: source .venv/bin/activate
pip install -e .
python -m scribelake_voice.transcribe read my_video.mp4 --checkpoint runs/base/model.pt --helper runs/G/model.pt --out my_video.json
```

Two models work together. OpenAI's Whisper `base.en` writes the text. Our own trained model, run G, times the words and says where there is speech, music or noise. The model files are not in git: ask the team for the folders `G` (290 MB) and `base` (145 MB), and put both in `experts/voice/runs`.

- **The text on real videos** is about as good as with `base.en` alone: 9.7 against 9.4 errors per 100 words on 18 captioned videos, which is within chance.
- **What our model adds** are the speech, music and noise tags and more exact word times. On clean audiobook speech, 93% of its word starts are within 50 ms, against 43% with Whisper's own method. On real videos this has not been measured yet.
- **When nobody speaks** `base.en` can invent words, for example over music. Most of them are marked as doubtful, but the mark also hits song lyrics, so the words stay in the text.
- **Our model alone** (`--checkpoint runs/G/model.pt`, no `--helper`) makes 13% fewer word errors than `base.en` on audiobook speech, over 7 short tests, most of them with music or noise. It also writes almost nothing when nobody speaks. But on the real videos it makes 15.6 errors per 100 words and gets modern names wrong ("space eggs" for SpaceX), probably because it was trained only on old audiobooks.

All results and limits are in the [voice expert's README](experts/voice/README.md).

## Research contributions

Paper type: an **application + dataset** paper (not a new-theory paper).

**Main claim:** for content auditing, fusing voice, lips and music evidence catches violations that each expert alone misses, especially in hard cases (music over speech, noise, dubbed audio).

### 1. Hard-case dataset

A pipeline that builds a dataset with controlled hard cases and **automatic per-moment labels** (we make each change, so we know the answer):

- Music playing over speech, at controlled volumes
- Background noise
- Dubbed audio (voice and lips disagree)
- Banned words spoken

Labels per moment: words, music presence and loudness, voice-lips agreement, violation. The shareable version is built only on sources that allow it (GRID, MUSAN, suitably licensed FMA tracks). LRS2/LRS3 cannot be redistributed, so for those only a rebuild script is released.

### 2. Evidence-sharing fusion model

A small model trained on the **frozen experts' saved features** (so it trains cheaply on a laptop GPU). It uses voice-lips **disagreement** and **music presence** as signals for how much to trust each expert, and gives **one verdict per moment**.

To be convincing it must beat: each expert alone, rule fusion, plain concatenation, GMU and TMC, with tests that remove each signal and show the result drops, plus some testing on real videos.

### 3. Improved experts (supporting)

Each expert starts from an open model rebuilt layer by layer (verified identical), then gets a small change for our use case. Example: the music detector fine-tuned for music under speech and quiet music beats the original PANNs on our test mixes.

### Literature check (December 2026)

Each piece exists separately; the combination was not found:

- Lips helping under music noise: AV-HuBERT robust (arXiv 2201.01763)
- Trusting lips when audio is bad: Router-gated AVSR (2508.18734), Whisper-Flamingo (2406.10082)
- Voice-lips mismatch detection: LAV-DF (2204.06228), AV-Deepfake1M (2311.15308). Dubbing detection itself is **not** claimed as new.
- Video moderation: HateMM (2305.03915)
- Speech + music over time: AVA-Speech (1808.00606)
- Fusion baselines: GMU (1702.01992), TMC (2102.02051)
- Freezing and caching frozen layers: Egeria (2201.06227), AutoFreeze (2102.01386). Caching with data augmentation is covered for vision (2508.15033); whether it carries over to audio is open.
- Whisper hallucinating on non-speech (e.g. music): Calm-Whisper (2505.12969)

### Voice expert notes

- Whisper (2212.04356) uses a plain, off-the-shelf design, no data augmentation, and fixed 30-second audio chunks. So it is a baseline, not tuned for our job, which leaves room for the small changes in part 3.
- **Risk: freezing may hurt at base size.** A Pashto fine-tuning study (2604.06507) found a frozen whisper-base encoder much worse than full fine-tuning (14.76 WER points). Pashto is not in Whisper's training data, so this may not hold for English, but we should measure it early.
- **Risk: fusion can lose to audio alone.** One reported result showed audio + video fusion doing worse on GRID. Test early that the fusion model beats each expert alone.
- The record needs a 0 to 1 confidence, so fused verdicts should be checked for calibration (does 0.8 mean right 80% of the time?).

### Training approach: freezing and caching

Experts stay frozen and their features are cached, so only the fusion model trains. This is a design choice that keeps training cheap, **not** a claimed novelty (Egeria and AutoFreeze already cache frozen layers).

## Roadmap

| Chunk | Scope |
|---|---|
| C1 | Standard record format and labels |
| C2 | Repository setup |
| C3 to C6 | The three expert models (voice, lips, music) |
| C7 to C12 | Cross-modal model and cross-modal freezing |
| C13 to C15 | Dataset pipeline |
| C16 to C17 | Policy profile and application |

## Open questions

- Final tech stack (all choices above are suggestions)
- Record schema details and violation taxonomy
- Which platforms beyond YouTube get policy profiles first
- Evaluation metrics and baselines for the freezing method
