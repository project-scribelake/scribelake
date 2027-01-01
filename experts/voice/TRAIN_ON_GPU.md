# Training our Whisper on a GPU: instructions

You need: a computer with an NVIDIA GPU, Python 3.10+, `ffmpeg` on the PATH, ~60 GB free disk (less if you only use `train-clean-100`), and this project folder (`experts/voice`).

**What we are doing.** We take OpenAI's Whisper `base.en` (re-implemented in our code), teach it a bit more using LibriSpeech speech with music and noise mixed in, and measure whether it makes fewer mistakes. The only score is **WER** = wrong words per 100 spoken words (lower is better). We run several variants and compare them with the original. The results so far are in [README.md](README.md).

## 0. Get the code

```bash
git clone https://github.com/project-scribelake/scribelake.git
cd scribelake
git checkout a1-voice-whisper-architecture-docs
cd experts/voice
```

## 1. Set up (once)

Open a terminal in `experts/voice`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate        Linux/Mac: source .venv/bin/activate

# 1) Install PyTorch with CUDA FIRST. Pick the command for your CUDA version at https://pytorch.org/get-started/locally/
#    e.g. (CUDA 12.1):
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 2) Then our package and extras
pip install -e ".[dev]"

# 3) Check the GPU is seen (should print True)
python -c "import torch; print(torch.cuda.is_available())"
```

Get the OpenAI base.en weights (the reference package downloads them for us, ~140 MB):

```bash
python -c "import whisper; whisper.load_model('base.en', device='cpu', download_root='data/weights')"
```
This creates `data/weights/base.en.pt`.

Get LibriSpeech (the script checks file sizes and resumes if interrupted):

```bash
python scripts/download_librispeech.py dev-clean test-clean train-clean-100
```
(`train-clean-360` is bigger (~23 GB) and optional.) Data lands in `data/librispeech/LibriSpeech/<subset>`.

**Music and noise (recommended).** Use sounds you are allowed to use, for example [MUSAN](https://openslr.org/17) (10.3 GiB, CC BY 4.0). Split them by artist into separate folders, so no song or artist is in two of them:

| Folder | Used for |
|---|---|
| `data/music-train`, `data/noise-train` | mixing into the training speech |
| `data/music-val`, `data/noise-val` | the validation loss, and choosing settings |
| `data/music-test`, `data/noise-test` | the final scores only |

Without them, crude built-in sounds are used, which is much weaker. Then leave out the sound options below, in every run.

## 2. Quick check (2 minutes)

```bash
python -m pytest tests/test_train.py -q
```

## 3. The training runs

PowerShell, from `experts/voice`:

```powershell
$LS = "data/librispeech/LibriSpeech"
$ALL = "--train-root $LS/train-clean-100 --val-root $LS/dev-clean --music-dir data/music-train --noise-dir data/noise-train --val-music-dir data/music-val --val-noise-dir data/noise-val --val-batches 32 --batch-size 1 --grad-accum 16 --amp bf16".Split(" ")

# First a 20-step test with the longest clips. Read peak_gpu_memory_gb in runs/test/metrics.json
python -m scribelake_voice.train.finetune @ALL --out runs/test --length-mode variable --length-range 50 60 --max-steps 20

# Run A (control): noise and music, the normal 30 s windows
python -m scribelake_voice.train.finetune @ALL --out runs/A --length-mode fixed30 --max-steps 4000
# Run B: A plus variable length, 2 to 60 s, no padding
python -m scribelake_voice.train.finetune @ALL --out runs/B --length-mode variable --length-range 2 60 --max-steps 4000
# Run C: B with the first 2 encoder layers frozen
python -m scribelake_voice.train.finetune @ALL --out runs/C --length-mode variable --length-range 2 60 --freeze-encoder-layers 2 --max-steps 4000
```

**Use 4000 steps.** After 1000 steps B was still learning: it could not read clips longer than 30 s in one pass (60 s: WER 187), after 4000 steps it was much better (WER 23, both without `--loop-guard`). That first B also had 4 encoder tensors frozen by mistake, so not all of the difference has to come from the steps. Our own A and C had only 1000 steps, so do not compare them with the others.

The runs that add one improvement at a time to B, and G with those that helped:

```powershell
$VAR = "--length-mode variable --length-range 2 60 --max-steps 4000".Split(" ")
$F = "--tag-weight 0.1 --partial-background --background-only-prob 0.1".Split(" ")

# Run D: B with rotary positions. Much worse on short clips (clean: WER 9.0, B 3.4), so G leaves it out
python -m scribelake_voice.train.finetune @ALL @VAR --out runs/D --positions rope
# Run E: B with the CTC head for word times
python -m scribelake_voice.train.finetune @ALL @VAR --out runs/E --ctc-weight 0.3
# Run F: B with the speech/music/noise tags. The other two options are needed too: without
# them a clip has no part without music or noise, and none without speech, to learn from
python -m scribelake_voice.train.finetune @ALL @VAR --out runs/F @F
# Run G: word times and tags together
python -m scribelake_voice.train.finetune @ALL @VAR --out runs/G --ctc-weight 0.3 @F
```

F and G are checked on other validation clips than B (some without speech), so do not compare their validation losses with B's. Compare the runs with `evaluate`, below. For E, compare its `text_loss` with B's `loss`.

Linux/Mac: write `ALL="--train-root ..."` and use `$ALL` instead of `@ALL`. Use `--amp fp16` if the GPU does not support bf16.

**Use exactly the same `--batch-size` and `--grad-accum` in every run you compare.** The clips are chosen per batch, so 2 x 8 trains on other clips than 1 x 16, even with the same seed.

Measured on an RTX 4050 Laptop (6 GB) with these settings, in 20-step tests:

| Run | Peak memory | Held on the card | Per step |
|---|---|---|---|
| 50 to 60 s clips | 2.14 GB | 2.5 GB | 3.2 s |
| A | 1.73 GB | 2.2 GB | 2.4 s |
| B | 2.10 GB | 2.6 GB | 2.6 to 2.7 s |
| C | 1.89 GB | 2.3 GB | 2.4 s |

The full runs B, D, E, F and G (4000 steps) took 3.0 to 3.1 hours each, with a peak of 2.2 GB.

The GPU does not repeat a run exactly: two identical B tests differed by about 0.001 in loss. Laptops get hot on long runs: keep it plugged in, switch off sleep and use a hard surface.

**If a run stops** (crash, reboot, Ctrl+C), run exactly the same command again with `--resume` added. It continues from the last save (every `--eval-every` steps, 100 by default) and trains on the same clips as a run that never stopped, so the result is the same up to GPU rounding. Starting again in the same folder without `--resume` is refused, so a run is never overwritten by accident.

**Memory:** read `peak_gpu_memory_gb` (used by the training) and `peak_gpu_reserved_gb` (held on the card) in each `metrics.json`. On Windows, going over the card's memory may not crash: it can spill into normal memory and become very slow instead, so compare the reserved number with your card.

**Keep training, validation and test sounds apart.** Use one folder of songs for `--music-dir`, a second for `--val-music-dir`, and a third only for the final `evaluate` command (`--noise-dir` and `--val-noise-dir` work the same way). If you leave out the `--val-` options, validation reuses the training sounds.

## 4. Compare everything

```powershell
python -m scribelake_voice.train.evaluate --checkpoint runs/B/model.pt --checkpoint runs/E/model.pt --checkpoint runs/F/model.pt --checkpoint runs/G/model.pt --root data/librispeech/LibriSpeech/test-clean --n 500 --length-minutes 75 --music-dir data/music-test --noise-dir data/noise-test --loop-guard --out runs/eval.json
```

To choose settings, use `dev-clean`, `data/music-val` and `data/noise-val` instead. Look at `test-clean` only for the final numbers.

The original `base.en` is added automatically as the first column ("baseline"). Columns are labelled by the checkpoint's folder name. Two things to know when reading the table:

- **Short clips:** compare each model in the way it was trained. `base.en` and A expect clips padded to 30 s; without padding `base.en` often repeats itself.
- **Long clips:** the fair number to beat is `base.en` in the row "OpenAI long method". It moves a 30 s window along the audio, as OpenAI's own package does. Our result is the row "in 30s pieces". This row cuts exactly every 30 s. For a real recording use `VoiceExpert`, which cuts in pauses: F and G sometimes write nothing for a piece that starts inside a sentence, most of all when it is full to the end. The row "length 60s" reads the clip in one pass, which was worse in all our runs. Ignore "OpenAI long method" for the fine-tuned models: it needs time marks, which we do not train, so they often repeat themselves there.

Add `--short-mode variable` for a second table where the noisy short clips are also read at their real length. All transcripts are saved next to the scores.

**Stuck text:** in loud noise a model sometimes repeats one phrase again and again, and a few such clips can decide a whole row. `--loop-guard` cuts the text there, for every model, and prints how many texts were cut. OpenAI's long method then uses its own random retries instead. Show the table with and without it (two runs).

## 5. Make the model ready to use

`VoiceExpert` (`transcribe.py`) corrects the confidence and the word times with a few numbers. They belong to one model file, so measure them again after every training, on `dev-clean`. The first command needs the reference word times: save the zip of [these alignments](https://zenodo.org/records/2619474) (623 MB, CC BY 4.0) as `data/alignments/librispeech_alignments.zip`.

```powershell
# How late or early the word times are on average (needs a CTC head for the good word times)
python -m scribelake_voice.train.evaluate_timing --checkpoint runs/G/model.pt --root data/librispeech/LibriSpeech/dev-clean --alignments data/alignments/librispeech_alignments.zip --music-dir data/music-val --noise-dir data/noise-val --estimate-shift runs/G-shift.json --out runs/G-timing.json

# Scale and shift of the word confidence. The small network it also trains is not used, so 200 training clips are enough
python -m scribelake_voice.train.confidence --checkpoint runs/G/model.pt --out runs/G-conf --n-train 200 --allow-silence --train-root data/librispeech/LibriSpeech/train-clean-100 --music-dir data/music-train --noise-dir data/noise-train --val-root data/librispeech/LibriSpeech/dev-clean --val-music-dir data/music-val --val-noise-dir data/noise-val

# Both into runs/G/voice.json, beside model.pt
python -m scribelake_voice.transcribe settings --checkpoint runs/G/model.pt --confidence runs/G-conf/head.pt --shift runs/G-shift.json
```

Always share `model.pt` and `voice.json` together. A `voice.json` of another model file is refused.

**For real videos** we let `base.en` write the text and G give the tags and word times (README, "Two models together"). `base.en` needs its own folder with a `voice.json`, made once:

```powershell
mkdir runs/base -Force; copy data/weights/base.en.pt runs/base/model.pt
python -m scribelake_voice.train.confidence --checkpoint runs/base/model.pt --out runs/base-conf --n-train 200 --allow-silence --train-root data/librispeech/LibriSpeech/train-clean-100 --music-dir data/music-train --noise-dir data/noise-train --val-root data/librispeech/LibriSpeech/dev-clean --val-music-dir data/music-val --val-noise-dir data/noise-val
# G's shift file also holds base.en
python -m scribelake_voice.transcribe settings --checkpoint runs/base/model.pt --confidence runs/base-conf/head.pt --shift runs/G-shift.json --name whisper-base.en
python -m scribelake_voice.transcribe read my_video.mp4 --checkpoint runs/base/model.pt --helper runs/G/model.pt --out my_video.json
```

As the writer, the averaged model G25 was better than `base.en` on audiobook speech with music or noise, but not on real videos. This makes it:

```powershell
python -m scribelake_voice.train.mix --checkpoint runs/G/model.pt --share 25 --out runs/G25
```

Then run the first three commands of this section with `runs/G25` instead of `runs/G` (it needs its own shift file), and use it in place of `runs/base`.

## 6. Send back

- `model.pt` (about 290 MB) and `metrics.json` of every run, and `voice.json` of the one you use
- `runs/eval.json` (and the table printed in your terminal, copy-pasted)
- The GPU model name and anything that went wrong.
