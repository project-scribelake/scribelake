# ScribeLake lips expert (issue #3)

**What it does:** it reads the words a person says from the movement of their
lips in a video, with no sound (lip reading, also called visual speech
recognition). Video in, text out.

**How:** our own PyTorch rebuild of the **Auto-AVSR visual-only model**
(Ma et al., ICASSP 2023, https://github.com/mpc001/auto_avsr). We load the
authors' trained weights `vsr_trlrs2lrs3vox2avsp_base.pth` (about 250 M
weights, 20.3 % word error rate on LRS3). The steps are:

1. `preprocess/`: find the face in every frame (MediaPipe), line it up with
   an average face, cut out a 96 x 96 mouth patch, then the centre 88 x 88,
   grey, normalised.
2. `model/`: a 3D-conv + ResNet front-end turns each frame into numbers,
   a Conformer encoder looks at the whole clip, and a Transformer decoder plus
   CTC, with beam search, write the words (5000 SentencePiece word pieces).

Step 0 ran the ORIGINAL code on a few GRID videos and saved every
in-between result in `data/reference_outputs/`. `tests/test_parity_reference.py`
proves our rebuild gives **exactly the same numbers** (difference 0.0 at every
stage: face points, mouth crops, encoder, CTC, decoder; same text on 5/5 clips).

## Use it

```python
from scribelake_lips.expert import LipsExpert
expert = LipsExpert.load("data/weights/vsr_trlrs2lrs3vox2avsp_base.pth")
reading = expert.read("talk.mp4", track="main", scene_cuts=True)   # YouTube-style video
reading.text                    # the words read from the lips
reading.records("talk")         # shared records (#1): one per word + one per no-face stretch
reading.save_features("talk.npz")   # encoder output [T, 768] + times, for the core model
```

Command line: `python -m scribelake_lips read talk.mp4 --out talk.json --features talk.npz --track main --scene-cuts`

- **Long videos** are cut into pieces of at most 16 s (Auto-AVSR's training clip
  length), at the moment the mouth moves least, and at stretches with no face.
- **Word times** come from aligning the words to the model's CTC scores (40 ms
  steps). On GRID they start ~0.11 s late and end ~0.18 s early (12 words; rough).
- **Confidence** per word is the CTC probability of its pieces. Not calibrated yet.
- **No face** never crashes: that stretch becomes a `no_face` record.
- **`track`**: `"reference"` (default) = the original recipe. Note: the original
  keeps the LAST face MediaPipe lists, not the biggest (a bug in its
  detector.py: the "biggest so far" is reset inside the loop). `"main"` follows
  one person (biggest and longest on screen). **`scene_cuts=True`** never fills
  face gaps across a shot change. Slow fades are not detected as cuts.

## Scoring

- `scripts/eval_grid.py`: WER on the 10 GRID clips with a 95% range.
- `scripts/eval_voxmm.py --data <LRS-VoxMM folder>`: the real test; resumes if
  stopped. See `docs/LRS_VOXMM.md` (format, protocol, published baselines).
- `scripts/real_video_check.py`: small check on public-domain NASA videos, see
  `docs/REAL_VIDEO_CHECK.md`.

| Test | Result |
|---|---|
| Ours vs original Auto-AVSR (5 GRID clips) | identical (0.0) |
| GRID s14, 10 clips, beam | WER 0.833 (95% range 0.717-0.950); out of domain, a pipeline check only |
| 6 NASA video segments (132 words) | WER 0.144; may overlap the training data (YouTube), smoke test only |
| LRS-VoxMM test (2,146 clips) | waiting for data access. Published Auto-AVSR result: 55.15 |

## Licences

| Part | Licence |
|---|---|
| Auto-AVSR code (we rebuild it) | Apache-2.0 |
| Trained weights | Not stated. The README says they "may have their own licenses ... derived from the dataset used for training": LRS2, LRS3, VoxCeleb2, AVSpeech, which are all research-only. **So: non-commercial research only.** |
| GRID corpus (pipeline check) | CC BY 4.0, https://zenodo.org/records/3625687 (cite Cooke et al., 2006). Our copy: first 10 s14 videos from https://spandh.dcs.shef.ac.uk/gridcorpus/ (Zenodo kept dropping the download) |
| NASA videos (real-video check) | public domain, Wikimedia Commons (see docs/REAL_VIDEO_CHECK.md) |
| LRS-VoxMM (test) | CC BY 4.0, research; access by request |

## Install and download

```
cd experts/lips
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -e .[dev,reference]
.venv/Scripts/python scripts/download_weights.py   # checkpoint -> data/weights/ (Google Drive; if it says
                                                  # "quota exceeded", download it in a browser into data/weights/)
.venv/Scripts/python scripts/download_grid.py      # 10 GRID videos -> data/grid/s14/
.venv/Scripts/python -m pytest -q
```

The `reference` extra is only needed for Step 0 and the parity tests (it runs
the original code, cloned into `data/reference/auto_avsr`, see
`data/reference/COMMIT.txt`). MediaPipe is pinned to 0.10.21, the newest
version that still has the face detector the original code uses.

## Test sets

- **GRID** (a few videos): only checks the whole chain runs. GRID is a tiny lab
  set with a fixed 6-word grammar, and the model was never trained on it, so
  its score there means little.
- **LRS-VoxMM test set** (arXiv 2604.27866): the real score. 2,146 clips of
  real YouTube conversations, ~113 speakers, 1.8 h. Access by request:
  https://cn01.mmai.io/keyreq/voxmm
