# Lips expert, phase 2: start here (handover for GPU training)

For: the teammate who runs the training on the RTX 4050 laptop (4 GB VRAM).
Issue #3, branch `a2-lips`, folder `experts/lips/`.

Read this page first. The exact commands are in two other files:
- [TRAIN_ON_GPU.md](TRAIN_ON_GPU.md): setup, fit test, training, what to send back
- [docs/TRAIN_DATA.md](docs/TRAIN_DATA.md): which videos, download commands, licences, split rules

---

## 1. What the lips expert is

It reads speech from mouth movement only (no audio). In ScribeLake it sits next to the voice
and music experts; all three feed a fusion model later.

## 2. Phase 1 (done, commit d80d5dc)

- Base model: Auto-AVSR visual-only, checkpoint `vsr_trlrs2lrs3vox2avsp_base.pth`,
  250,383,410 parameters, rebuilt by us layer by layer.
- Proven equal to the original code: max difference 0.0 at every layer, same text on 5/5 clips.
- Flow: 88x88 grey mouth crops at 25 fps -> 3D conv + ResNet-18 (512 per frame) ->
  Linear 768 -> 12 Conformer blocks -> CTC head (word times) + 6-block decoder -> beam search.
- `LipsExpert`: video in -> timed words, `no_face` records, confidence, features for fusion.
- Options for real video: `track="main"`, `scene_cuts=True`, `detector="small_faces"`.

## 3. Why phase 2

YouTube and live video break the model in two ways:
1. **Distance**: the face is far, the mouth is tiny.
2. **Visibility**: the mouth is partly hidden (hand, mic, mask), blurred, or missing for some frames.

A better face finder alone does not fix it: at a 10-15 px mouth the model reads nonsense even
when the face is found (see [docs/FAR_FACES.md](docs/FAR_FACES.md)). The model needs small new parts.

The measured gaps of the original model are in [docs/STRESS_TEST.md](docs/STRESS_TEST.md)
(distance x visibility damage test, 61 clips: GRID 34, NASA 6, NASA real2 21; greedy decoding;
"change" = how much the reading differs from the model's own clean reading, as word error rate):

| Limit | What breaks (real2 NASA clips, face finder on) |
|---|---|
| Distance | fine at a 25 px mouth (change 0.324), failing at 15 px (0.824), broken at 10 px (2.260) |
| Finder vs model | at 15 px: 0.824 with the face finder, 0.293 with clean face points, so most of the distance loss is bad face points; the rest is the model |
| Covering | passes 0.5 at about half the mouth covered (block 0.547, blob 0.596); a model problem, not a finder problem |
| Hidden mouth | the model still writes text when the lower face is fully covered |
| Dropped frames | bursts hurt more than random drops at the same share (30%: 0.638 vs 0.426) |
| Compression | very heavy H.264 (CRF 45) breaks reading; mild blur / JPEG barely matter |
| Several faces | multi-face shots read the wrong face (clean WER 1.212 vs 0.223, n 4 vs 17) |

What each new part targets: FiLM + `small_faces` -> distance; attention pooling + visibility
score/gates -> covering and hidden mouths (the score lets fusion know "not readable");
missing-frame mask -> frame bursts; compression is handled by training damage, not a layer.
Small samples and synthetic damage: indicative, not final.

## 4. The new parts (built, switched off until trained)

| New part | Fixes | Where | Parameters |
|---|---|---|---|
| Size-aware FiLM | distance | after ResNet stages 1-4, input = face size (eye distance px) | 63,744 |
| Attention pooling | visibility | replaces the average pool at the end of the front end | 513 |
| Visibility score + 12 gates | visibility, trust for fusion | front end -> every Conformer attention (`+ gate * log(q)`) | 33,933 |
| Missing-frame mask | face lost for a few frames | Conformer attention | 0 |
| **Total** | | | **98,190 (0.039%)** |

All of them start switched off (zero start), so the model gives bit-identical output to the
original until training changes them. Code: `src/scribelake_lips/model_ext/`.
Plan: [docs/ARCHITECTURE_PLAN.md](docs/ARCHITECTURE_PLAN.md).

## 5. How training works (self-distillation, no transcripts needed)

1. Cut clean talking-face clips into 4 s chunks; save mouth crops + face size once (no face finder during training).
2. The frozen original reads each clean chunk once; its encoder output and top-32 CTC guesses are saved (the teacher).
3. Each training step damages the chunk with known amounts: smaller face, 10-100% covered
   (block or hand-like blob, whole clip or a short window), blur, JPEG, frames dropped
   (random and in bursts).
4. The student (original, frozen, + new parts) sees the damaged chunk and learns to give the
   teacher's answer for the clean chunk. Losses: encoder MSE + cosine, CTC KL, and visibility
   score vs the true visible fraction (labels for free).
5. Only the new parameters change. The original 250 M stay frozen; BatchNorm stays in test mode.
   Only the new weights are saved (a small file loaded on top of the original).

**Comparison the paper needs:** run `--mode plain` too: no new layers, instead 93,696 of the
original's own numbers train (encoder LayerNorm weights), same data, damage, steps and seed.
Three rows in the paper: original, plain, ours.

## 6. Fitting into 4 GB

Original frozen, decoder (64 M) not loaded, fp16, batch 1 chunk of 4 s, gradient accumulation,
gradient checkpointing, teacher outputs precomputed. Settings: `configs/train_4gb.json`.

**First run on the GPU laptop: `scripts/gpu_fit_test.py`** (about 10 minutes, no data needed).
It reports peak VRAM and seconds per step. Training time is unknown until this runs.
The GPU code paths have only been tested on CPU so far.

## 7. Training data (legal, never YouTube)

| Source | Amount | Licence | Note |
|---|---|---|---|
| AMI meetings | 43.34 h train (100 speakers), 18.70 h held out (40 other speakers) | CC BY 4.0 | video untested: download ONE meeting first and check faces |
| GRID, 22 training talkers | about 18.3 h | CC BY 4.0 | high quality only; test talkers are refused by the script |
| Seamless Interaction | about 0.19 h of clips per GB | CC BY-NC 4.0 | English, near frontal faces |
| Lombard GRID | side views | CC BY 4.0 | optional |
| LRS2 | | BBC agreement | later, if the college signs |

Never train on: GRID test talkers s1, s2, s3, s4, s5, s14, s20, s22, s23; the NASA clips
(`data/real`, `data/real2`); LRS-VoxMM.

## 8. Order of work on the GPU laptop

1. Pull branch `a2-lips`, set up (TRAIN_ON_GPU.md section 0).
2. `gpu_fit_test.py`, send the output.
3. Download one AMI meeting + the annotations, check faces (TRAIN_DATA.md section 2).
4. Download the rest, build the manifest, precompute the teacher.
5. Train `--mode robust`, then `--mode plain`, same seed.
6. Send back: fit-test output, JSON training logs (loss, step time, peak memory), the small
   checkpoint files (new weights only), the config used.

## 9. Open points

- Learning rate and loss weights are starting values, not tuned; 20,000 steps is probably too many for a laptop.
- Training damage is applied to the mouth crop; the test damages the full frame (also tests the face finder). This is on purpose.
- LRS-VoxMM (the YouTube-like test set) is still waiting for access from KAIST.
