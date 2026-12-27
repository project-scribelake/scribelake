# Training our Whisper on a GPU: instructions

You need: a computer with an NVIDIA GPU, Python 3.10+, `ffmpeg` on the PATH, ~60 GB free disk (less if you only use `train-clean-100`), and this project folder (`experts/voice`).

**What we are doing.** We take OpenAI's Whisper `base.en` (re-implemented in our code), teach it a bit more using LibriSpeech speech with music and noise mixed in, and measure whether it makes fewer mistakes. The only score is **WER** = wrong words per 100 spoken words (lower is better). We run three variants and compare them with the original.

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
pip install -e ".[dev,reference]"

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
python -m scribelake_voice.train.finetune @ALL --out runs/A --length-mode fixed30 --max-steps 1000
# Run B: A plus variable length, 2 to 60 s, no padding
python -m scribelake_voice.train.finetune @ALL --out runs/B --length-mode variable --length-range 2 60 --max-steps 1000
# Run C: B with the first 2 encoder layers frozen
python -m scribelake_voice.train.finetune @ALL --out runs/C --length-mode variable --length-range 2 60 --freeze-encoder-layers 2 --max-steps 1000
```

The runs that add one improvement at a time to B, and G with all of them (**not trained yet**, one after another, after A, B and C are scored):

```powershell
$VAR = "--length-mode variable --length-range 2 60 --max-steps 1000".Split(" ")
$F = "--tag-weight 0.1 --partial-background --background-only-prob 0.1".Split(" ")

# Run D: B with rotary positions
python -m scribelake_voice.train.finetune @ALL @VAR --out runs/D --positions rope
# Run E: B with the CTC head for word times
python -m scribelake_voice.train.finetune @ALL @VAR --out runs/E --ctc-weight 0.3
# Run F: B with the speech/music/noise tags. The other two options are needed too: without
# them a clip has no part without music or noise, and none without speech, to learn from
python -m scribelake_voice.train.finetune @ALL @VAR --out runs/F @F
# Run G: everything
python -m scribelake_voice.train.finetune @ALL @VAR --out runs/G --positions rope --ctc-weight 0.3 @F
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

The GPU does not repeat a run exactly: two identical B tests differed by about 0.001 in loss. Laptops get hot on long runs: keep it plugged in, switch off sleep and use a hard surface.

**If a run stops** (crash, reboot, Ctrl+C), run exactly the same command again with `--resume` added. It continues from the last save (every `--eval-every` steps, 100 by default) and trains on the same clips as a run that never stopped, so the result is the same up to GPU rounding. Starting again in the same folder without `--resume` is refused, so a run is never overwritten by accident.

**Memory:** read `peak_gpu_memory_gb` (used by the training) and `peak_gpu_reserved_gb` (held on the card) in each `metrics.json`. On Windows, going over the card's memory may not crash: it can spill into normal memory and become very slow instead, so compare the reserved number with your card.

**Keep training, validation and test sounds apart.** Use one folder of songs for `--music-dir`, a second for `--val-music-dir`, and a third only for the final `evaluate` command (`--noise-dir` and `--val-noise-dir` work the same way). If you leave out the `--val-` options, validation reuses the training sounds.

## 4. Compare everything

```powershell
python -m scribelake_voice.train.evaluate --checkpoint runs/A/model.pt --checkpoint runs/B/model.pt --checkpoint runs/C/model.pt --root data/librispeech/LibriSpeech/test-clean --n 200 --length-minutes 30 --music-dir data/music-test --noise-dir data/noise-test --out runs/eval.json
```

To choose settings, use `dev-clean`, `data/music-val` and `data/noise-val` instead. Look at `test-clean` only for the final numbers.

The original `base.en` is added automatically as the first column ("baseline"). Columns are labelled by the checkpoint's folder name. Two things to know when reading the table:

- **Short clips:** compare each model in the way it was trained. `base.en` and A expect clips padded to 30 s; without padding `base.en` often repeats itself.
- **Long clips:** the fair number to beat is `base.en` in the row "OpenAI long method". It moves a 30 s window along the audio, as OpenAI's own package does. Our result is the row that reads the clip in one pass ("length 60s"). "In 30s pieces" shows what the same model does without long passes, so the difference between those two rows is what reading in one pass adds. Ignore "OpenAI long method" for the fine-tuned models: it needs time marks, which we do not train, so they often repeat themselves there.

Add `--short-mode variable` for a second table where the noisy short clips are also read at their real length. All transcripts are saved next to the scores.

**Stuck text:** in loud noise a model sometimes repeats one phrase again and again, and a few such clips can decide a whole row. `--loop-guard` cuts the text there, for every model, and prints how many texts were cut. OpenAI's long method then uses its own random retries instead. Show the table with and without it.

## 5. Send back

- `runs/A/model.pt`, `runs/B/model.pt`, `runs/C/model.pt` (about 290 MB each)
- `runs/A/metrics.json`, `runs/B/metrics.json`, `runs/C/metrics.json`
- `runs/eval.json` (and the table printed in your terminal, copy-pasted)
- The GPU model name and anything that went wrong.
