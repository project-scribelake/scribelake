# Finding music and speech in a file

`scribelake_music.inference` runs the fine-tuned detector (issue #7) on one audio or video file
and says **when music is playing and when somebody is talking**. It needs the checkpoint, but
not the training code or the datasets.

It does **not** know which song it is, who owns it, or whether it may be used. That is the job of
blocks 3 and 4 in [README.md](README.md), which are not built yet.

## Read this first: what you can trust

Use the checkpoint `runs/ft2/best.pt` (second version, 2026-12-28).

**Music: it finds most of it, but on real TV it also hears music where people only talk.** Measured on
1,647 recordings of TV audio (OpenBMAT, 27.4 hours, 2026-12-31):

| | this model | original PANNs |
|---|---|---|
| Music found | **89.7%** of the time | 80.2% |
| Quiet music in the background, found | **93.3%** | 74.4% |
| No music, but marked as music | **15.2%** of the time | 6.9% |
| Music F1 | 87.6 | 85.8 |
| Music F1 in talk shows | **71.4** | 82.2 |

So treat a piece of music that it reports as "please check", not as proof. In 341 of the 410 recordings
without any music it reported some. All numbers: [the report](results/openbmat/evaluation_report.md).

**Speech: trust it, except in songs with singing.** There it is wrong about half of the time:

| Validation songs playing alone, 10 s each: marked as speech | this model | first model (`runs/ft1`) | original PANNs |
|---|---|---|---|
| 18 songs without singing | **9.5%** of the time | 88.4% | 0.5% |
| 45 songs with singing | **54.5%** | 93.5% | 7.8% |
| the songs without singing, plus background noise 10-25 dB below them | 9.0% | 1.6% | 5.3% |

It marks 99.6-100.0% of these clean songs as music. The errors without singing are not spread evenly:
11 of the 18 songs have none, and 2 songs have 70% of them.

- Do not use the speech answer alone to decide where the Voice Expert should listen: songs with
  singing would be sent there too.
- `--speech-threshold 0.9` helps only in part: speech on clean songs drops from 9.5% to 3.0% without
  singing and from 54.5% to 37.6% with singing. But it then finds only 86.3-91.9% of the real speech
  instead of 96.8-98.1%.
- The first model needed a silent background to work well on speech. This one does not: with steady
  noise 10-25 dB below the voice it finds 96.8% of the speech (first model: 90.5%), and 97.2% when music
  plays as well (first model: 86.1%).

Test results and how the model was chosen: [TRAINING_DESIGN.md](TRAINING_DESIGN.md), section 8.

## Install

You need Python 3.10+. In PowerShell, from `experts\music`:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python -m pip install -e .
winget install Gyan.FFmpeg
```

- The second line installs PyTorch for an NVIDIA GPU. Without one, use `pip install torch`.
- ffmpeg is needed for MP3, OGG, M4A and videos, not for WAV, FLAC and AIFF. Open a new terminal
  after installing it.
- The checkpoint `runs/ft2/best.pt` (323 MB) is not in git. Get it from whoever trained it. To check it,
  `Get-FileHash runs\ft2\best.pt` must show
  `E748EE4CAF60347B9DE9FBEF2F3EAAB9AF015155390331E3B30885EE59C7C20F`.

## Use it from the command line

```powershell
.\.venv\Scripts\python -m scribelake_music.inference.cli "D:\videos\talk.mp4" --checkpoint runs/ft2/best.pt --out talk.json
```

The GPU is used if there is one. Without `--out` the JSON is printed. To save it, use `--out` and not
`>`: Windows PowerShell can write such files in an encoding that JSON readers refuse.

| Option | Meaning |
|---|---|
| `--device cpu` | do not use the GPU |
| `--batch-size 4` | score fewer 10 s windows at once, if GPU memory is short (default 8) |
| `--music-threshold`, `--speech-threshold` | replace the thresholds stored in the checkpoint |
| `--min-duration 0` | keep every change; by default, changes under 0.5 s are ignored |
| `--steps` | also list the model's two probabilities for every 0.32 s |

## Use it from Python

```python
from scribelake_music.inference import MusicSpeechPredictor, predict_audio

result = predict_audio("talk.mp4", checkpoint="runs/ft2/best.pt")

predictor = MusicSpeechPredictor("runs/ft2/best.pt", device="cuda", batch_size=8)
results = [predictor.predict(path) for path in ("a.mp4", "b.wav")]
```

`predict_audio` keeps the model in memory for the next call with the same settings. If the
environment variable `SCRIBELAKE_MUSIC_CHECKPOINT` holds the path, `predict_audio("talk.mp4")` is enough.

Errors have a message that says what to do: `FileNotFoundError` (no such file), `AudioError` (the
file has no usable sound, or needs ffmpeg), `CheckpointError` (not our checkpoint), `RuntimeError`
(no GPU, or too little GPU memory).

## What you get

The real answer for a 10 s validation clip, in which music plays from 1.8 to 5.9 s:

```json
{
  "audio_duration": 10.0,
  "sample_rate": 32000,
  "thresholds": {"music": 0.5267909169197084, "speech": 0.5360912084579468},
  "predictions": [
    {"start_time": 0.0, "end_time": 1.6, "music_probability": 0.0145, "speech_probability": 0.9045, "condition": "speech_only"},
    {"start_time": 1.6, "end_time": 6.08, "music_probability": 0.9413, "speech_probability": 0.9936, "condition": "music_and_speech"},
    {"start_time": 6.08, "end_time": 10.0, "music_probability": 0.0196, "speech_probability": 0.9889, "condition": "speech_only"}
  ]
}
```

- Times are seconds from the start of the file. The segments cover all of it, without gaps.
- The probabilities are averages over the segment. `condition` is `neither`, `music_only`,
  `speech_only` or `music_and_speech`.
- `sample_rate` is what the model hears, not the rate of your file.

## How it works

1. **Read** the first sound track, piece by piece, so long files need no more memory than short ones.
2. **Prepare it as in training**: average the channels and resample to 32 kHz with scipy. The
   loudness is not changed, because training did not change it either.
3. **Cut** it into windows of 10 s, one every 9.92 s. The last one ends exactly at the end of the
   file, so nothing is left out. A file under 10 s is mirrored to fill the window, and only the real
   part gets an answer.
4. **Score** each window with the fine-tuned CNN14. It gives one probability for music and one for speech
   for every 0.32 s. Decision k of a window covers its start + 0.32 k to its start + 0.32 (k + 1) seconds.
5. **Decide**: music is on from 0.5268 and speech from 0.5361. These values were chosen on the
   validation clips and are stored in the checkpoint.
6. **Join**: gaps and then sounds under 0.5 s are ignored, except at the start and end of the file.
   Neighbours with the same condition become one segment.

**How exact are the times?** The model decides in steps of 0.32 s. On the validation clips it finds 493 of
500 music parts. 93.5% of their starts and 93.1% of their ends are within 0.5 s of the truth, without a
shift to one side.

## Speed and memory

Measured on a laptop with an RTX 4050 (6 GB), with the first model already loaded
(the second one is the same network with other weights). Starting the program
takes longer than this, so a server should keep one `MusicSpeechPredictor` and use it again.

| | time | GPU memory |
|---|---|---|
| 30 minutes of WAV, GPU | 3.0 s | 1.25 GiB |
| the same with `--batch-size 1` | 5.6 s | 1.15 GiB |
| 30 minutes of MP3 (44.1 kHz stereo), GPU | 13.0 s | 1.25 GiB |
| 1 minute of WAV, CPU only | 1.8 s | - |

If the GPU has too little free memory, the batch is halved and tried again.

## Other limits

- **On real TV it is worse than on our own mixes**, above all in false alarms on speech (top of this
  page). The numbers about speech there are from our own mixes, because OpenBMAT has no speech labels.
- **In meetings, speeches in parliament and at dinner parties**, recorded in real rooms without music, it marks
  12.0% of the time as music (original PANNs 1.7%). It finds the speech there about as well as the original: F1 97.6
  against 98.1. More: [TRAINING_DESIGN.md](TRAINING_DESIGN.md), section 10.
- **Singing is often marked as speech** (see the top of this page), and so are pauses in the talking while
  music plays: 63% of that time in our validation mixes, but measured on only 35 s.
- **It works on files.** Pieces of a stream can be sent one by one, but every piece starts again at 0 s.
- The training sounds had nothing above 8 kHz, so the model has never heard what is there.

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests/test_inference.py -q
```

Expected: 92 passed. Without the checkpoint, the validation clips or ffmpeg, the tests that
need them are skipped.
