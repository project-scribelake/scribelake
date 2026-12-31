# Music expert (issue #4)

Part of **ScribeLake v2**, a content auditing platform with two main features:
**uploaded videos** and **live streams**.

## Goal in one line

For any video or live stream, find **when music plays**, find **which song it is**
when we can, label it **free to use**, **risky** or **unknown**, and **suggest a
free replacement**.

## Architecture

```
            video file  /  live stream (chunks of a few seconds)
                               |
                               v
                 +----------------------------+
                 |  audio loader (ffmpeg)     |   mono, 32 kHz
                 +----------------------------+
                               |
                               v
   +-----------------------------------------------------------+
   | 1. MUSIC DETECTOR  (foundation model)                     |
   |    PANNs CNN14, rebuilt layer by layer, open weights,     |
   |    fine-tuned by us.                                      |
   |    Answer for every moment: music | speech | both | none  |
   |    -> music segments with start / end time + confidence   |
   |    -> music features (numbers that describe the sound)    |
   +-----------------------------------------------------------+
            | only music segments go on
            v
   +-------------------------------+
   | 2. SPLITTER  (Demucs)         |   removes the talking, used only
   |    music without the voice    |   when the answer was "both"
   +-------------------------------+
            |
            v
   +-----------------------------------------------------------+
   | 3. SONG MATCHER  (fingerprints, no training)              |
   |    a) our FREE list: free music libraries (FMA, etc.)     |
   |    b) OPEN database: AcoustID fingerprints + MusicBrainz  |
   |       (song name, artist, record label)                   |
   |    -> song name, or "no match"                            |
   +-----------------------------------------------------------+
            |
            v
   +-----------------------------------------------------------+
   | 4. RISK LABEL  (rules + platform policy profile)          |
   |    in FREE list, licence allows use  -> FREE              |
   |    matched a song with a record label -> RISKY            |
   |    music but no match                -> UNKNOWN (warn)    |
   +-----------------------------------------------------------+
            |
            v
   +-----------------------------------------------------------+
   | 5. ALTERNATIVE FINDER                                     |
   |    compare music features (block 1) with the FREE list    |
   |    -> "try Song Y (free)"                                 |
   +-----------------------------------------------------------+
            |
            v
     records in the shared format (#1), for example:
     0:12 - 0:40  music  RISKY  "Song X - Artist"  try "Song Y"
```

**Uploaded video:** run all 5 blocks and show a list of every music part.
**Live stream:** run blocks 1 to 4 on each chunk and warn the streamer at once.
(How we take in the stream is decided later.)

Block 1 already runs on any audio or video file: see [INFERENCE.md](INFERENCE.md). Tested on real TV audio:
[results/openbmat](results/openbmat/evaluation_report.md). Blocks 3 to 5 are not built yet.

## The blocks, simply

| # | Block | Starting point (open source) | Our own work |
|---|---|---|---|
| 1 | Music detector | PANNs CNN14 (trained on AudioSet, YouTube sounds) | Rebuild it, check it matches, fine-tune it for our job |
| 2 | Splitter | Demucs | Use it only when speech is over music |
| 3 | Song matcher | Fingerprinting (audfprint / Chromaprint), AcoustID database dumps, MusicBrainz | Build the FREE list, load the open database, test on clips with speech |
| 4 | Risk label | Simple rules | Map results to each platform's policy |
| 5 | Alternative finder | Block 1 features (or the CLAP model) | Pick the closest free song |

## Where songs and licences come from

We store **fingerprints**, not songs. A fingerprint is a small summary of a song,
much smaller than the audio.

| Source | What it gives | Licence of the data |
|---|---|---|
| **FMA** (Free Music Archive) | 106,574 Creative Commons tracks | each track under the artist's licence |
| **AcoustID database dumps** | user-submitted fingerprints of many songs, linked to MusicBrainz IDs | CC BY-SA 3.0 (the mapping is CC0) |
| **MusicBrainz** | song name, artist, record label | open |

Licence rule: a song is FREE only if it is in our FREE list **and** its licence
allows the use. Some Creative Commons licences forbid commercial use, so we
check each one.

## How we make the foundation model better (our novelty)

PANNs was trained to name general YouTube sounds. Our job is different, so we
fine-tune it for:

1. **Music under loud speech.** We use mixes of speech and music at different volumes
   (the voice expert already has code to make these).
2. **Very quiet background music.** This still counts for copyright.
3. **Four clear answers** (music, speech, both, none) instead of 527 sound labels.
4. **Live mode.** Short chunks (2 to 5 s) that give fast, steady answers.

## How we measure (one number per block)

| Block | Number | Test data |
|---|---|---|
| Detector | timeline F1 (0 to 100, higher is better) + false alarms on speech-only clips | OpenBMAT (real TV audio, labelled by hand) + our mixes |
| Matcher | % of songs found at the right time | our mixes with speech on top |
| Alternatives | do people agree it fits | small manual check |

To show we reach SOTA on our job, one table compares:
PANNs (original), AST and BEATs (newer, stronger open models), and **PANNs (our
fine-tune)**. If a newer model, fine-tuned the same way, beats ours, we switch
to it. The rest of the pipeline does not change.

## Hardware: is a laptop RTX 4080 (12 GB) enough?

Yes. We **fine-tune**, not train from zero (the training on 2 million clips is
already done). CNN14 is about the same size as Whisper base.en, so batches of
16 to 32 ten-second clips should fit in 12 GB. A 20-step test run
checks memory before each long run. Blocks 2 to 5 need no training.

## Order of work

| Step | What | Done when |
|---|---|---|
| 0 | Set up this folder like `experts/voice` | tests run |
| 1 | Rebuild PANNs CNN14 layer by layer, load open weights | same output as the original |
| 2 | Baseline on OpenBMAT and our mixes | first F1 and false-alarm numbers |
| 3 | Fine-tune (on the 4080) | better F1, fewer false alarms than baseline |
| 4 | Live mode | speed and steadiness measured |
| 5 | Splitter + song matcher (FREE list, AcoustID) | songs found under speech |
| 6 | Risk label + alternative finder | output like the example above |
| 7 | Shared record format, saved features | matches the voice expert's records |

## Honest limits

- **Chromaprint (AcoustID) is built for whole files and long streams**, not short
  noisy pieces. Its README says it "trades precision and robustness for search
  performance". Removing the voice first (block 2) should help. Step 5 measures
  how well it really works.
- AcoustID only knows songs that users have submitted. A song it doesn't know
  becomes UNKNOWN, never FREE.
- FREE is only as good as our checked list.

## Planned layout

```
experts/music/
  README.md  pyproject.toml
  scripts/                      # download scripts (weights, FMA, OpenBMAT)
  src/scribelake_music/
    model/                      # PANNs CNN14 rebuilt layer by layer
    train/                      # fine-tuning and evaluation
    inference/                  # block 1 on any file: music and speech with times
    match/                      # fingerprints, FREE list, AcoustID
    risk.py                     # risk label rules
  tests/
  data/                         # not committed
```

## References

- PANNs: https://github.com/qiuqiangkong/audioset_tagging_cnn (weights: https://zenodo.org/record/3987831)
- AcoustID database: https://acoustid.org/database, dumps: https://data.acoustid.org/
- Chromaprint: https://github.com/acoustid/chromaprint
- FMA: https://github.com/mdeff/fma
- Demucs: https://github.com/facebookresearch/demucs
