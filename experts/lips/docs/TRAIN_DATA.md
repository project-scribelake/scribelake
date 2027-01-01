# Lips phase 2: training data (for the GPU machine)

What this is for: training the small new layers (`model_ext/`) by **self-distillation**. The frozen
original model reads the **clean** clip, and the new layers read a **damaged** copy of it (far away,
covered, blurred) and learn to give the same answer. So we only need clean talking-face video.
Transcripts are optional. They are used only to measure word error rate on the held-out part.

Checked on 2026-12-30. Each number gives its sample size (n). Anything not measured is
marked **UNTESTED**.

## 0. Rules (do not break these)

1. **Never train on test data.** The test sets are:
   - `data/grid/` (GRID talkers s1 s2 s3 s4 s5 s14 s20 s22 s23)
   - `data/real/` and `data/real2/` (NASA)
   - LRS-VoxMM

   The scripts refuse GRID test talkers, and the manifest builder stops if a test path appears.
2. **Train only on the `train` split** of the manifest. `heldout` rows are for checking.
3. **Never download from YouTube.** Use only the sources below.
4. **Licences:** keep each source's `SOURCE.txt`, and credit it in the paper (texts in section 6).
   Seamless is **non-commercial only**.
5. **Be gentle with servers.** AMI asks downloaders to limit bandwidth, so `download_ami.py` caps at
   2000 KB/s by default. Download one file at a time.

## 1. Sources, in order of use

| # | Source | Licence | What we get | Size to download | Clean speech clips (1–6 s) |
|---|---|---|---|---|---|
| 1 | **Seamless Interaction** (Meta) | CC BY-NC 4.0 | One person per video, close and frontal, English, word times | ~1 GB per shard; take ~40 GB | est. ~0.19 h per GB → ~7.7 h per 40 GB (from 1 shard, n=4 files, rough) |
| 2 | **AMI Meeting Corpus** | CC BY 4.0 | Meeting close-up cameras (4 people), human word times | ~400 MB per meeting (low-size, all cameras, per the AMI page) | **43.34 h** in the 98 train meetings (counted from the annotations) |
| 3 | **GRID**, 24 training talkers | CC BY 4.0 | Lab clips, frontal, fixed 6-word sentences | high quality ~2.24 GB per talker (~54 GB); normal ~0.42 GB (~10 GB) | 22 train talkers × 1000 × 3 s ≈ 18.3 h (+2 held-out talkers) |
| 4 | Lombard GRID (optional) | CC BY 4.0 | 54 talkers, **front and side** view (head-pose source) | front 837,239,327 B + side 992,617,582 B | 5,400 utterances (from the Zenodo record) |
| 5 | LRS2 (BBC), later | non-commercial academic | Real TV sentences | 50 GB | **needs a signed BBC R&D Data Sharing agreement** (Hrithik/college). Not requested yet |

Recommended first run on the 4 GB GPU: **Seamless 1–2 shards plus AMI 8–16 train meetings**. That
is realistic faces, and only a few GB. Add GRID later if needed. GRID is easy to overfit: 51 words,
one sentence pattern, the same room.

**Frame rates differ. The model needs 25 fps, so the loader must resample:**
- Seamless: 30 fps (one file 29.98)
- GRID normal: 50 fps
- GRID high and AMI: 25 fps (AMI not checked yet)

## 2. Exact commands (run from `scribelake/experts/lips`)

```bash
# Seamless: list, then download about 20 GB of naturalistic/train and extract mp4 + json
.venv/Scripts/python scripts/download_seamless.py --list --label naturalistic --split train
.venv/Scripts/python scripts/download_seamless.py --label naturalistic --split train --max-gb 20 --extract

# AMI: annotations (22 MB) first, then ONE meeting to check, then more train meetings
.venv/Scripts/python scripts/download_ami.py --annotations
.venv/Scripts/python scripts/download_ami.py --meetings ES2002a
.venv/Scripts/python scripts/download_ami.py --split train --limit 16

# GRID training talkers (refuses test talkers). High quality matches our test clips.
.venv/Scripts/python scripts/download_grid_full.py --talkers all --quality high --max-kbps 4000
# optional: Lombard GRID front + side (MD5 checked)
.venv/Scripts/python scripts/download_grid_full.py --lombard

# Build the training manifest (one jsonl line per utterance)
.venv/Scripts/python scripts/build_train_manifest.py \
    --seamless-root data/seamless/naturalistic/train \
    --ami-root data/ami --grid-root data/grid_train \
    --probe-faces 3 --single-face --out data/train_manifest.jsonl
```

The manifest builder prints utterances and hours per source and split. `--probe-faces 3` opens 3
frames per utterance and records `eye_px` (eye distance in pixels, which tells near from far) and
the number of faces. `--single-face` drops clips where the camera shows no face or several faces.

All downloads resume after a break. Sheffield, AMI and Hugging Face support resuming partway.
Zenodo files restart from zero but are MD5-checked.

## 3. Disk needed (estimates)

| Plan | Disk |
|---|---|
| Small first run: Seamless 20 GB + AMI 16 meetings (~6.4 GB) | ~30 GB |
| Plus GRID normal (24 talkers) | +10 GB |
| Plus GRID high instead | +54 GB |
| Plus Lombard GRID | +2.5 GB |

## 4. Train / held-out split rules (fixed before any training)

| Source | train | heldout |
|---|---|---|
| AMI | official **scenario-only** partition, SA (98 meetings) | SB dev (20) + SC test (20). Non-scenario meetings (EN/IB/IN) are **left out**, because they share people with SB/SC |
| Seamless | `split=train` folders only | `dev` / `test` folders |
| GRID | 22 talkers | s32, s33 (validation) |
| GRID test talkers s1–s5, s14, s20, s22, s23 | **never** | (they are our stress test) |

AMI people check, from the annotations: 100 speakers in train and 40 in held-out, with **0 shared**.

## 5. What was measured on samples here (2026-12-30)

**Seamless.** Sample: 1 shard `improvised/dev/0000/0052.tar` (312,780,800 bytes; the smallest shard
of that batch) = 4 participant files.
- Each participant file holds `.mp4`, `.wav`, `.json` and `.npz`.
- Video: 1080×1920 (portrait), 30 fps (3 files) and 29.98 fps (1 file), 110–228 s long.
- Transcripts: English in 4 of 4 files. `metadata:transcript` is a list of utterances, each with
  words carrying start, end and a `score`. These look like automatic word alignments, not checked
  by a human; unclear, check the Seamless paper.
- Faces: our MediaPipe detector found a face in 100% of 80 sampled frames (20 per file). Median
  eye distance per file: 85.2 / 71.9 / 69.1 / 71.6 px (minimum 62.1). There was 1 face per frame,
  so these are **near** faces: good clean sources to shrink for "distance" damage.
- Manifest: 67 utterances of 1–6 s from the 4 files (0.06 h, median 2.84 s). All 67 passed
  `--single-face` (median eye_px 73.2, minimum 63.1).
- Layout: `naturalistic/train` batch 0000 = 40 shards, 41.1 GB. `improvised/train` batch 0000 =
  42 shards, 43.2 GB. The whole dataset is ~25.6 TB, so take a few shards only.
- The sample was a **dev** shard, so it is held out, not used for training.

**AMI.**
- Annotations `ami_public_manual_1.6.2.zip` (22,887,865 bytes), parsed:
  - `corpusResources/meetings.xml` gives agent → camera → person for each meeting, e.g. IS1000a:
    A = Closeup1 = FIE081.
  - `words/<meeting>.<agent>.words.xml` gives each word's start and end time.
  - Meetings per split from our table: train 98, dev 20, test 20, matching the official counts.
  - Utterances (1–6 s, gap ≤ 0.5 s): **train 45,023 = 43.34 h**; held-out 19,378 = 18.70 h.
- **UNTESTED: the video.** The AMI server (groups.inf.ed.ac.uk) refused connections from here on
  2026-12-30. The annotations were fetched through the Internet Archive copy of the official
  link. So:
  - the video file names come from the AMI documentation (`<meeting>.<camera>.avi`, `Closeup1-4`;
    full resolution adds `_orig`);
  - the room-view camera names are **guesses** (the script tries them and skips any that 404);
  - face size on AMI close-ups is **not measured**. The low-size video is 350×280 and the
    original 720×576 (per the AMI signals page).
- **First step on the GPU machine:** `download_ami.py --meetings ES2002a`, then the manifest
  builder with `--probe-faces 3` to see eye_px. If the faces are tiny at 350×280, use `--hires`.

**GRID.**
- Talker s6 at normal quality (`s6.mpg_vcd.zip`, 422,664,162 bytes) gave 1000 `.mpg` + 1000
  `.align` files.
- Video: 360×288 at **50 fps** (ffprobe), unlike the high quality (720×576, 25 fps) of our test
  clips. So **high quality is recommended** for training.
- Manifest: 1000 utterances (0.83 h at 3 s each).
- The guards work: `--talkers s14` is refused, and a manifest pointing at `data/grid` stops with
  "stress-TEST talker".
- High-quality sizes, from HTTP headers: s6 part1 1,108,389,376 B + part2 1,131,006,464 B.

**Lombard GRID.**
- Zenodo record 3736464, licence `cc-by-4.0`.
- Files and MD5 sums from the Zenodo API: front 837,239,327 B, side 992,617,582 B, alignment
  2,532,345 B, audio 652,614,041 B.
- **Not downloaded here.**

## 6. Attribution texts (put in the paper and keep in SOURCE.txt)

- **AMI:** J. Carletta et al., "The AMI Meeting Corpus", 2005. CC BY 4.0.
- **GRID:** M. Cooke, J. Barker, S. Cunningham, X. Shao, "An audio-visual corpus for speech
  perception and automatic speech recognition", JASA 2006. CC BY 4.0 (Zenodo 3625687).
- **Lombard GRID:** N. Alghamdi, S. Maddock, R. Marxer, J. Barker, G. Brown, JASA 2018. CC BY 4.0
  (Zenodo 3736464).
- **Seamless Interaction:** Meta, huggingface.co/datasets/facebook/seamless-interaction,
  CC BY-NC 4.0 (non-commercial).
- **LRS2:** under the BBC R&D agreement only, once signed.

## 7. Files

- `scripts/_dl.py`: shared downloader (resume, bandwidth cap, size and MD5 checks, generic
  User-Agent)
- `scripts/download_seamless.py`, `scripts/download_ami.py`, `scripts/download_grid_full.py`
- `scripts/build_train_manifest.py`: the manifest builder; the training reads its jsonl
- Samples here (git-ignored): `data/train_sample/` (Seamless 4 files, AMI annotations, GRID s6
  normal, and the manifests `manifest_seamless.jsonl`, `manifest_grid.jsonl`,
  `manifest_ami_plan.jsonl`, where the AMI rows have no video yet)
