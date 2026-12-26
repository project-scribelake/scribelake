# Finding music and speech in a file

`scribelake_music.inference` runs the fine-tuned detector (issue #7) on one audio or video file
and says **when music is playing and when somebody is talking**. It needs the checkpoint, but
not the training code or the datasets.

It does **not** know which song it is, who owns it, or whether it may be used. That is the job of
blocks 3 and 4 in [README.md](README.md), which are not built yet.

## Read this first: clean music is also marked as speech

With the checkpoint `runs/ft1/best.pt`, **trust the music answer, but not the speech answer
where music plays.** A song file or an intro usually comes out as `music_and_speech`, even when
nobody talks or sings:

| Validation songs playing alone, 10 s each | marked as music | marked as speech |
|---|---|---|
| 18 songs without singing | 99.6% of the time | **88.4%** |
| 45 songs with singing | 99.6% | **93.5%** |
| the songs without singing, plus background noise 10-25 dB below them | 99.6% | 1.6% |
| the songs without singing, original PANNs model | 100.0% | 0.7% |

The reason is the training data. Clips without speech always had a steady background noise that is
easy to hear, 10-25 dB below the sound. In clips with speech it was almost silent, 40-55 dB below, and
only 3 in 10 of them got extra noise. So the model learned "clean background = speech". It also
works the other way round: with steady noise 10-25 dB below the voice, the model finds 90.5% of the
speech instead of 98.2%, and 86.1% instead of 98.6% when music plays as well. The speech F1 of 97.8 on
our test clips does not show the problem, because it leaves out the moments with music and no speech.

Until the model is trained again on better mixes:

- Do not use the speech answer to decide where the Voice Expert should listen.
- `--speech-threshold 0.9` helps in part: speech on clean songs without singing drops from
  88.4% to 14.7% of the time (with singing: from 93.5% to 56.4%). But it then finds only
  89.3-91.9% of the real speech instead of 98.2-99.1%.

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
- The checkpoint `runs/ft1/best.pt` (323 MB) is not in git. Get it from whoever trained it. To check it,
  `Get-FileHash runs\ft1\best.pt` must show
  `DFB38844404DD37A2882A7C2C6DDDE78B820A57456699D8DB7429223BCABF4BB`.

## Use it from the command line

```powershell
.\.venv\Scripts\python -m scribelake_music.inference.cli "D:\videos\talk.mp4" --checkpoint runs/ft1/best.pt --out talk.json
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

result = predict_audio("talk.mp4", checkpoint="runs/ft1/best.pt")

predictor = MusicSpeechPredictor("runs/ft1/best.pt", device="cuda", batch_size=8)
results = [predictor.predict(path) for path in ("a.mp4", "b.wav")]
```

`predict_audio` keeps the model in memory for the next call with the same settings. If the
environment variable `SCRIBELAKE_MUSIC_CHECKPOINT` holds the path, `predict_audio("talk.mp4")` is enough.

Errors have a message that says what to do: `FileNotFoundError` (no such file), `AudioError` (the
file has no usable sound, or needs ffmpeg), `CheckpointError` (not our checkpoint), `RuntimeError`
(no GPU, or too little GPU memory).

## What you get

The real answer for a 10 s validation clip, in which music plays from 4.4 to 9.1 s:

```json
{
  "audio_duration": 10.0,
  "sample_rate": 32000,
  "thresholds": {"music": 0.6153884530067444, "speech": 0.35751181840896606},
  "predictions": [
    {"start_time": 0.0, "end_time": 0.32, "music_probability": 0.0036, "speech_probability": 0.0655, "condition": "neither"},
    {"start_time": 0.32, "end_time": 4.48, "music_probability": 0.0547, "speech_probability": 0.9792, "condition": "speech_only"},
    {"start_time": 4.48, "end_time": 9.6, "music_probability": 0.946, "speech_probability": 0.858, "condition": "music_and_speech"},
    {"start_time": 9.6, "end_time": 10.0, "music_probability": 0.2424, "speech_probability": 0.9983, "condition": "speech_only"}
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
5. **Decide**: music is on from 0.6154 and speech from 0.3575. Training chose these values on the
   validation clips and stored them in the checkpoint.
6. **Join**: gaps and then sounds under 0.5 s are ignored, except at the start and end of the file.
   Neighbours with the same condition become one segment.

**How exact are the times?** The model decides in steps of 0.32 s. On the validation clips it finds 394 of
400 music parts. 94.2% of their starts and 93.5% of their ends are within 0.5 s of the truth, without a
shift to one side.

## Speed and memory

Measured on a laptop with an RTX 4050 (6 GB), with the model already loaded. Starting the program
takes longer than this, so a server should keep one `MusicSpeechPredictor` and use it again.

| | time | GPU memory |
|---|---|---|
| 30 minutes of WAV, GPU | 3.0 s | 1.25 GiB |
| the same with `--batch-size 1` | 5.6 s | 1.15 GiB |
| 30 minutes of MP3 (44.1 kHz stereo), GPU | 13.0 s | 1.25 GiB |
| 1 minute of WAV, CPU only | 1.8 s | - |

If the GPU has too little free memory, the batch is halved and tried again.

## Other limits

- **Real broadcasts are not tested yet.** All numbers are from our own mixes. OpenBMAT will be the test
  on real TV audio.
- **Singing is often marked as speech**, and so are pauses between words while music plays.
- **It works on files.** Pieces of a stream can be sent one by one, but every piece starts again at 0 s.
- The training sounds had nothing above 8 kHz, so the model has never heard what is there.

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests/test_inference.py -q
```

Expected: 91 passed, 1 xfailed. The expected failure (`xfailed`) is the clean music problem from the
top of this page. When a new checkpoint solves it, pytest reports that test as failed, with `XPASS`:
then remove its `xfail` mark. Without the checkpoint, the validation clips or ffmpeg, the tests that
need them are skipped.
