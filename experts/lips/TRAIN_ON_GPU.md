# Lips phase 2: training on the GPU laptop (RTX 4050, 4 GB)

Settings are made for 4 GB of GPU memory; they also work on 6 GB. Tell us which you have.

This is a step-by-step guide. Read it once to the end before you start.

## What we are training, in one paragraph

The lips model (our exact rebuild of Auto-AVSR) reads well when the mouth is close and
clear. It breaks when the face is far away or the mouth is partly hidden. We added three
small parts to the model (98,190 numbers, 0.04% of it):
- a **size-aware layer** after each ResNet stage;
- **attention pooling**;
- a **visibility score** that turns down bad frames in the Conformer.

They start switched off, so the model first gives exactly the original output. We
**freeze the 250 M original numbers** and train only the new parts. The training method
is **self-distillation**:
- the original model reads the **clean** clip once, and its answers are saved;
- the new parts then learn to give the same answers from a **damaged** copy (smaller
  face, covered mouth, blur, dropped frames).

No transcripts are needed for this. For the paper we also train a **plain** run: the
same data, damage, steps and seed, but no new layers. In that run, instead of new parts,
93,696 of the original numbers train (the encoder LayerNorms). That run shows whether
our new layers help, or the damaged data alone does the work.

## 0. Get the code and set up (once)

1. **Get the code:**
   ```
   git clone https://github.com/project-scribelake/scribelake.git
   cd scribelake
   git checkout a2-lips
   cd experts/lips
   ```
   If the phase 2 files (`src/scribelake_lips/train/`, `model_ext/`, `stress/`) are
   missing, ask Hrithik to push them first.
2. **Make the Python environment** (Python 3.12):
   ```
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install --upgrade pip
   .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   .venv\Scripts\python -m pip install -e ".[dev,reference]"
   ```
   - The `torch` line installs the **CUDA** build. If your NVIDIA driver is old, choose
     another CUDA version on https://pytorch.org/get-started/locally/ (Windows, Pip,
     CUDA) and use the index URL it shows.
   - Do not let `pip install -e` replace torch with the CPU build. Check with:
     ```
     .venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
     ```
     It must print `True` and your RTX 4050.
3. **Download the model weights** (1 GB; checked by MD5):
   ```
   .venv\Scripts\python scripts\download_weights.py
   ```
   - If Google Drive says "quota exceeded", download `vsr_trlrs2lrs3vox2avsp_base.pth`
     in the browser (link inside the script) and put it in `data\weights\`.
4. **Check the install** (about 2 minutes):
   ```
   .venv\Scripts\python -m pytest -q tests\test_train.py tests\test_model_ext.py
   ```
   Everything should pass. A few tests are skipped if the GRID test videos are not there.

## 1. Fit test FIRST (about 10 minutes, no data needed)

```
.venv\Scripts\python scripts\gpu_fit_test.py
.venv\Scripts\python scripts\gpu_fit_test.py --mode plain
```

- It trains a few steps on random pictures. Memory and speed are the same as with real
  data.
- It tries several sizes, from 2 chunks × 6 s down to 1 × 2 s, and prints one JSON line
  per size: `peak_mb` (GPU memory used) and `sec_per_step`.
- The last line says the largest size that fitted, for example
  `"largest_that_fitted": {"batch_size": 1, "max_chunk_frames": 100}`.
- **Send all printed lines to Hrithik.** We have NOT measured the GPU yet. The only number
  we have is from a CPU (no GPU): about 2.75 s per step for one 4 s chunk in robust mode
  and 2.2 s in plain mode. The GPU should be much faster, but we don't know by how much.
- If even the smallest size runs out of memory:
  1. Close the browser and other GPU programs.
  2. Run again with `--frames 50`.
  3. If it still fails, tell Hrithik.

Then put the largest fitting `batch_size` and `max_chunk_frames` into
`configs\train_4gb.json`.

## 2. Training data

Follow [docs/TRAIN_DATA.md](docs/TRAIN_DATA.md). It covers what to download (Seamless
Interaction, AMI, GRID), the licences, and the held-out rules. It ends with one manifest
file, for example `data\train_manifest.jsonl`.

- **Start small:** Seamless 1-2 shards (checked, works) plus ONE AMI meeting as a check
  (AMI video download is not tested yet). Post the AMI face check, then add 8-16 AMI
  train meetings. Same order as docs/TRAIN_DATA.md.
- If the cache step logs `FAILED`, those clips are listed in `data\train_cache\failed.txt`
  and are NOT marked done: fix the cause and rerun, they are retried.

- Only lines with `"split": "train"` are used. Held-out lines are skipped automatically.
- Clips with other frame rates (30 or 50 fps) are converted to the model's 25 fps
  automatically.
- **Never add these:**
  - the GRID test speakers s1, s2, s3, s4, s5, s14, s20, s22, s23;
  - our NASA test videos (`data\real`, `data\real2`);
  - LRS-VoxMM.

## 3. Prepare the data (once; resumable)

```
.venv\Scripts\python scripts\precompute_teacher.py --source data\train_manifest.jsonl --cache-dir data\train_cache
```

It runs two stages. If it stops, run the same command again and it continues.
1. **cache:** finds the face in every clip on the CPU (MediaPipe) and saves grey 96×96
   mouth pictures in 4 s chunks.
   - This is the slow part: about real time or slower per clip on a laptop CPU.
   - Disk use measured on 4 GRID clips: about 0.5 MB per 3 s chunk (grey), so roughly
     12 GB per 20 hours of video.
2. **teacher:** the original model reads every clean chunk on the GPU. It saves the
   encoder output and the top-32 CTC guesses, about 0.13 MB per chunk.

At the end it prints the number of chunks and hours. Send that line to Hrithik.

## 4. Train: robust first, then plain, with the same seed

```
.venv\Scripts\python scripts\train_robust.py --config configs\train_4gb.json --mode robust --out runs\robust_s0 --seed 0
.venv\Scripts\python scripts\train_robust.py --config configs\train_4gb.json --mode plain  --out runs\plain_s0  --seed 0
```

- Both runs see exactly the **same damaged samples in the same order** (the damage seed
  depends only on seed, epoch and sample).
- **Progress:** every 20 steps a line goes to the screen and to `runs\<name>\log.jsonl`,
  with the loss parts, learning rate, `sec_per_step` and `peak_mb`.
  - Every 1000 steps there is also a validation line, measured on held-out speakers.
- **Losses:** `enc_mse`, `enc_cos` and `ctc_kl` should go down.
  - `vis_bce` (robust only) should go down too.
  - `vis_gates_abs_mean` should grow above 0. That means the visibility score has
    started to be used.
- **Stopping and resuming:** you can stop at any time (Ctrl+C). A checkpoint is saved every
  500 steps (`last.pt` and `step_XXXXXX.pt`). To continue, run **the same command** again
  and it resumes from `last.pt`. `--fresh` starts over.
- **Time:** UNKNOWN until the fit test.
  - Total time ≈ `max_steps` × `grad_accum` × `sec_per_step` (per chunk).
  - The config starts with `max_steps` 20000 and `grad_accum` 8. That is probably too much
    for a laptop. Agree a number with Hrithik after the fit test.
- **If it runs out of memory mid-run:** lower `max_chunk_frames` in the config and resume.
- **Settings to leave alone:**
  - `fp16` and `checkpointing` are on to save memory. Don't turn them off on 4 GB.
  - `num_workers: 2` loads data in the background. If Windows complains, use
    `--num-workers 0`.

## 5. What to send back

For each run (`runs\robust_s0`, `runs\plain_s0`):
- `config.json`
- `log.jsonl`
- `last.pt`: small, because it contains only the trained ~98 k numbers plus the
  optimiser state, not the 1 GB model.

Also send:
- the fit-test output;
- the `precompute_teacher.py` summary line;
- your GPU name, driver, `torch.__version__` and `torch.version.cuda`.

Don't commit `runs\` or `data\` to git (both are ignored).

## 6. How we test the result (Hrithik's laptop or yours)

```
.venv\Scripts\python scripts\eval_student.py --checkpoint runs\robust_s0\last.pt --source data\real2_540\manifest.jsonl
```

- It damages the **raw video frames** and runs the face finder again. That's the same
  damage as the stress test, and different from the training damage on purpose.
- It then reads each clip with the original and with the trained model, and writes word
  error rates and agreement with the original's clean reading.
- Use clips that were **not** in training.

## Known limits

- **The training damage is applied to the cached mouth crop, not to the raw frame.** So it
  has no face-finder failures. The landmark errors of far faces are only imitated (a
  random shift). Testing on raw-frame damage checks whether the model generalises past
  that.
- **The cache is grey by default** (`--store grey`; one channel, 3× smaller). The original
  pipeline makes the grey picture from colour with weights that sum to 0.9999, and the
  cache rounds the values, so the input is not bit-identical to colour crops. The teacher
  is computed from the same cached pictures, so teacher and student always match. Use
  `--store rgb` for exact crops (3× more disk).
- **The teacher's CTC is stored as the top 32 tokens plus an "everything else" bucket,**
  not the full 5049.
- **Nothing here has been run on a GPU yet.** The code paths for CUDA, fp16 and the
  GradScaler were written but only run on CPU (fp16 off).
