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

**Music (recommended).** Put music files (`.wav .flac .ogg .mp3`, any length) in a folder, e.g. `data/music/`. Use music that is legal to use for this (e.g. the free FMA or MUSAN music sets). If you have none, leave out `--music-dir`: a crude built-in synthetic "music" is used instead, which is much weaker. Optionally the same for non-music noise: `--noise-dir data/noise` (otherwise built-in white/pink/brown/babble noise is used).

## 2. Quick check (2 minutes)

```bash
python -m pytest tests/test_train.py -q
```

## 3. The three training runs

Common settings: 1000 steps is a first try; raise `--max-steps` if time allows. If you run out of GPU memory, halve `--batch-size` and double `--grad-accum`. Always add `--music-dir data/music` if you have music.

```bash
TR=data/librispeech/LibriSpeech/train-clean-100
VA=data/librispeech/LibriSpeech/dev-clean

# Run A (CONTROL): noise + music, the normal fixed 30-second windows
python -m scribelake_voice.train.finetune --train-root $TR --val-root $VA --out runs/A \
  --length-mode fixed30 --batch-size 16 --max-steps 1000 --amp bf16 --music-dir data/music

# Run B: same, plus VARIABLE-LENGTH inputs (2 to 60 s, no padding)
python -m scribelake_voice.train.finetune --train-root $TR --val-root $VA --out runs/B \
  --length-mode variable --length-range 2 60 --batch-size 8 --max-steps 1000 --amp bf16 --music-dir data/music

# Run C: like B, but the first 2 encoder layers are frozen
python -m scribelake_voice.train.finetune --train-root $TR --val-root $VA --out runs/C \
  --length-mode variable --length-range 2 60 --freeze-encoder-layers 2 --batch-size 8 --max-steps 1000 --amp bf16 --music-dir data/music
```
(Use `--amp fp16` if the GPU does not support bf16. Each run prints loss every 10 steps and writes `runs/<X>/model.pt` and `runs/<X>/metrics.json`; it also records `peak_gpu_memory_gb` there.)

**If a run stops** (crash, reboot, Ctrl+C), run exactly the same command again with `--resume` added. It continues from the last save (every `--eval-every` steps, 100 by default) and gives the same result as a run that never stopped. Starting again in the same folder without `--resume` is refused, so a run is never overwritten by accident.

**Memory:** read `peak_gpu_memory_gb` (used by the training) and `peak_gpu_reserved_gb` (held on the card) in each `metrics.json`. On Windows, going over the card's memory may not crash: it can spill into normal memory and become very slow instead, so compare the reserved number with your card.

**Keep training, validation and test sounds apart.** Use one folder of songs for `--music-dir`, a second for `--val-music-dir`, and a third only for the final `evaluate` command (`--noise-dir` and `--val-noise-dir` work the same way). If you leave out the `--val-` options, validation reuses the training sounds.

### Windows (PowerShell) and laptop GPUs with about 12 GB

The commands above are for Linux/Mac. On Windows use these instead. They also use smaller batches for a laptop GPU such as an RTX 4080 Laptop (12 GB). `--grad-accum 2` keeps the effective batch the same as above.

**First do a 20-step test run** to check that memory fits. Look at `peak_gpu_memory_gb` in `runs/test/metrics.json`. If it is far below your GPU memory, you can raise `--batch-size`. If it crashes with "out of memory", halve `--batch-size` and double `--grad-accum`.

```powershell
$TR = "data/librispeech/LibriSpeech/train-clean-100"
$VA = "data/librispeech/LibriSpeech/dev-clean"

# Test run (a few minutes): checks memory with the biggest inputs (60 s)
python -m scribelake_voice.train.finetune --train-root $TR --val-root $VA --out runs/test `
  --length-mode variable --length-range 50 60 --batch-size 4 --grad-accum 2 --max-steps 20 --amp bf16 --music-dir data/music

# Run A (CONTROL)
python -m scribelake_voice.train.finetune --train-root $TR --val-root $VA --out runs/A `
  --length-mode fixed30 --batch-size 8 --grad-accum 2 --max-steps 1000 --amp bf16 --music-dir data/music

# Run B (variable length)
python -m scribelake_voice.train.finetune --train-root $TR --val-root $VA --out runs/B `
  --length-mode variable --length-range 2 60 --batch-size 4 --grad-accum 2 --max-steps 1000 --amp bf16 --music-dir data/music

# Run C (variable length, first 2 encoder layers frozen)
python -m scribelake_voice.train.finetune --train-root $TR --val-root $VA --out runs/C `
  --length-mode variable --length-range 2 60 --freeze-encoder-layers 2 --batch-size 4 --grad-accum 2 --max-steps 1000 --amp bf16 --music-dir data/music
```

Leave out `--music-dir data/music` if you have no music folder. Laptops get hot on long runs: keep it plugged in and on a hard surface.

## 4. Compare everything

```bash
python -m scribelake_voice.train.evaluate \
  --checkpoint runs/A/model.pt --checkpoint runs/B/model.pt --checkpoint runs/C/model.pt \
  --root data/librispeech/LibriSpeech/test-clean --n 200 --music-dir data/music --out runs/eval.json
```

Windows (PowerShell): the same command on one line, or with a backtick `` ` `` instead of `\` at the line ends.
The original `base.en` is added automatically as the first column ("baseline"). Columns are labelled by the checkpoint's folder name (A, B, C). Rows: clean, music at 10 dB and 0 dB, noise at 10 dB and 0 dB, "long ~45s" (decoded in one pass), the baseline's "long, 30s window" contrast row, and speed in seconds per minute of audio. Add `--short-mode variable` for a second run where short clips are fed at their real length instead of padded to 30 s (the variable-length runs B/C may like that better).

## 5. Send back

- `runs/A/model.pt`, `runs/B/model.pt`, `runs/C/model.pt` (about 290 MB each)
- `runs/A/metrics.json`, `runs/B/metrics.json`, `runs/C/metrics.json`
- `runs/eval.json` (and the table printed in your terminal, copy-pasted)
- The GPU model name and anything that went wrong.
