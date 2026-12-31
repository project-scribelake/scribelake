# Fine-tuning the music detector on the RTX 4080 (issue #7, Part B)

For whoever runs the training. Finish Part A of issue #7 first (all tests pass, none
skipped, and torch sees the GPU). Run everything in PowerShell from `experts\music`,
on branch `a3-music`. Why things are done this way: [TRAINING_DESIGN.md](TRAINING_DESIGN.md).

You need about 45 GB of free disk. All steps have run on a laptop with an RTX 4050 (6 GB), where the
training took 40 minutes with `--workers 8`. They have not run on the 4080 yet, so please report any error
with its full message.

```powershell
git pull
.\.venv\Scripts\python -m pip install -e ".[dev,reference]"
.\.venv\Scripts\python -m pytest -q      # expected: 434 passed, 17 skipped (no trained model yet). Without ffmpeg: 429 and 22
```

## 1. Data (once)

```powershell
.\.venv\Scripts\python scripts\download_musan.py         # 11.1 GB
.\.venv\Scripts\python scripts\download_librispeech.py   # 7.1 GB
.\.venv\Scripts\python -m scribelake_music.train.splits  # opens every file once: about 10 minutes
```

An interrupted download continues when you run it again. The last line of the third command
should show a hash starting with `6f8240784497`. If it differs, stop and report it.

## 2. Freeze the validation and test clips (once)

```powershell
.\.venv\Scripts\python -m scribelake_music.train.mix freeze --split val  --out data/frozen2/val
.\.venv\Scripts\python -m scribelake_music.train.mix freeze --split test --out data/frozen2/test
```

Never make these again after step 3, or before and after cannot be compared.

## 3. Baseline: the original model, before any training

```powershell
$W = "data/weights/Cnn14_DecisionLevelMax_mAP=0.385.pth"
.\.venv\Scripts\python -m scribelake_music.train.evaluate --checkpoint $W --val data/frozen2/val --test data/frozen2/test --out runs/baseline2.json
```

## 4. Memory test: 20 steps

```powershell
.\.venv\Scripts\python -m scribelake_music.train.finetune --out runs/mem16 --max-steps 20 --no-val --batch-size 16
```

If it runs out of memory, or says the memory is almost full, use this instead:

```powershell
.\.venv\Scripts\python -m scribelake_music.train.finetune --out runs/mem8 --max-steps 20 --no-val --batch-size 8 --grad-accum 2
```

**Stop here and report** the peak memory, the time per step and the waiting time for data.
Full training takes about 6,000 x the time per step, plus 13 validations.
If the wait for data is more than about 10%, try `--workers 6` or `8` in a new 20-step test.

## 5. Training (only after the maintainer's OK)

```powershell
.\.venv\Scripts\python -m scribelake_music.train.finetune --out runs/ft2 --batch-size 16
```

Use `--batch-size 8 --grad-accum 2` if step 4 needed it. After an interruption, run the same
command with `--resume` added. Keep the laptop plugged in and switch off sleep mode.

## 6. The same test again, once

```powershell
.\.venv\Scripts\python -m scribelake_music.train.evaluate --checkpoint runs/ft2/best.pt --val data/frozen2/val --test data/frozen2/test --baseline-json runs/baseline2.json --out runs/ft2_test.json
```

This prints the before and after table. If there is no `best.pt`, no checkpoint kept false
alarms as low as the original. That is a result too: report it, and do not test other checkpoints.
This happened on 2026-12-28; [TRAINING_DESIGN.md](TRAINING_DESIGN.md), section 8, says how `runs/ft2/best.pt` was made then.

## 7. Real TV audio: OpenBMAT, once (needs approved access)

Ask for access on [Zenodo](https://zenodo.org/records/3381249). Unpack it so that
`data\openbmat` holds the folders `annotations` and `audio`. Then, from the same folder as before:

```powershell
.\.venv\Scripts\python -m scribelake_music.train.openbmat --data data/openbmat --before runs/baseline2.json --after runs/ft2_test.json --out runs/ft2_openbmat.json
```

It scores both models and prints the full table with the OpenBMAT line filled in: about 10 minutes
on an RTX 4050. It first checks the labels against the numbers in the dataset paper. If it stops
with an error, report the message and do not work around it. Never use OpenBMAT for training or for choosing
anything, and never share its files.

For a detailed report on the whole inference pipeline (about 17 minutes; it reads the zip, no unpacking):

```powershell
.\.venv\Scripts\python scripts\evaluate_openbmat.py --data data/OpenBMAT.zip --checkpoint runs/ft2/best.pt --compare runs/baseline2.json
```

The results go to `results/openbmat`. Do not share `per_file_results.json`: it holds the labels.

## 8. Talk that sounds more like TV (validation, may be repeated)

```powershell
.\.venv\Scripts\python scripts\download_tv_sources.py                                 # 4.5 GB
.\.venv\Scripts\python -m scribelake_music.train.tvlike --out data/frozen_tv1/val     # 2.1 GB
.\.venv\Scripts\python -m scribelake_music.train.evaluate_tvlike --set data/frozen_tv1/val --before runs/baseline2.json --after runs/ft2_test.json --out runs/ft2_tv1.json
```

After the download, building takes about 4 minutes and scoring about 2 minutes on an RTX 4050. The second command
should end with a set hash starting with `bb175ce1b5ae`; if it differs, report it. What is in the set, why, and our
results: [TRAINING_DESIGN.md](TRAINING_DESIGN.md), section 10. Its people and rooms never go into training.

## Send back

`runs/baseline2.json`, `runs/mem16/metrics.json`, `runs/ft2/metrics.json`, `runs/ft2_test.json`, `runs/ft2_openbmat.json`, `runs/ft2_tv1.json`,
the printed tables and any errors. Share `runs/ft2/best.pt` by Google Drive. Never commit `data/` or `runs/`.
