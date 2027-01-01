# Lips model: candidate new layers for distance and visibility (PLANNED)

Status: **PLANNED / BUILT as switched-off code, NOT trained.** Which modules we keep
depends on the stress test (docs/STRESS_TEST.md, worker A). Code:
`src/scribelake_lips/model_ext/`, tests: `tests/test_model_ext.py`.

## 1. The two limits

- **Distance**: a far face gives a small, blurry mouth that is stretched to 88x88.
  The network cannot tell "small mouth, upscaled" from "big mouth".
- **Visibility**: part of the mouth is covered (hand, mic, mask), turned away,
  blurred, or missing for some frames. The original treats every pixel and every
  frame as equally trustworthy.

## 2. Where each module plugs in

```
mouth crops [B, T, 1, 88, 88]          + per frame: face_px, yaw, missing (all optional)
  A1-A3  3D stem (conv 5x7x7, BN, Swish, max-pool)        original
  A4     ResNet layer1  (64)   -> FiLM_1(face_px, yaw)    NEW  [use_film]
  A5     ResNet layer2  (128)  -> FiLM_2                  NEW
  A6     ResNet layer3  (256)  -> FiLM_3                  NEW
  A7     ResNet layer4  (512)  -> FiLM_4                  NEW
  A8     pool 3x3 -> 512       average  |  AttentionPool  NEW  [use_attn_pool]
           front-end features [B, T, 512] ──► VisibilityHead -> q [B, T]   NEW [use_visibility]
  B      Linear 512 -> 768                                original
  C      12 Conformer blocks                              original
           C1 half FF | C2 rel-pos attention (+ gate_i * log q_j on keys,
           and missing frames removed from keys) | C3 conv module | C4 half FF | C5 LN
  D      CTC head 768 -> 5049                             original
  E      Transformer decoder (6 blocks)                   original
  F      joint CTC/attention beam search                  original code
outputs: text, word times (CTC), features [T, 768], and NEW q [T] (lips trust per frame)
```

| Module | File | Plugs in | Switched off because | New params (measured) |
|---|---|---|---|---|
| FiLM per stage (distance) | film.py | after A4, A5, A6, A7 | last MLP layer = 0, so scale = 1, shift = 0 | 63,744 |
| Attention pooling (visibility) | attn_pool.py | replaces A8 | 1x1 score conv = 0, out = avg + (softmax(s) - uniform)·x = avg exactly | 513 |
| Visibility head + key bias | visibility.py | after A8, bias in every C2 | per-block gates = 0, bias = 0·log q = 0 | 33,933 |
| Missing-frame mask | robust_model.py | C2 keys | only used when `missing` is passed | 0 |
| All three | | | | 98,190 (0.039% of 250,383,410) |

Size input: the face detector keeps 4 key points (right eye, left eye, nose tip,
mouth centre), not mouth corners, so the FiLM input is a face scale in raw pixels
(e.g. eye-to-mouth distance), log-scaled against 64 px. Yaw is optional (0 if unknown).

## 3. Proof they start switched off (measured, this laptop, CPU)

- Random weights (2 encoder + 1 decoder blocks), each module alone and all together,
  with face_px and yaw given: encoder output, CTC scores and decoder logits are
  **bit-identical** to the original model (`torch.equal`, max diff 0.0).
- Real checkpoint `vsr_trlrs2lrs3vox2avsp_base.pth` (767 keys all loaded, new keys
  only `ext_*`), GRID reference clip bbad9n, all modules on: encoder output
  bit-identical to the original modules' path; < 1e-4 from the ORIGINAL code's saved
  output; same decoder logits; same greedy text.
- Missing-frame mask = exactly the original's own padding-mask behaviour.
- Gradients reach the new layers (FiLM last layer, pool scores, gates, head);
  `freeze_base` leaves only `ext_*` trainable; no gradient in the original weights.
- Lips suite: 134 passed, 1 skipped (`./.venv/Scripts/python -m pytest -q`).

Note: the FiLM first layers and the visibility head (through the bias) get zero
gradient on the very first step (the zero layer / zero gate in front of them);
they start learning once the last layer / gate moves. The visibility head also
gets a direct loss (below), so it learns from step 1.

## 4. Training plan (PLANNED; GPU on the friend's laptop)

1. **Freeze the base** (`freeze_base` + `set_base_eval`: BatchNorm statistics kept,
   no dropout in the base). Train only `ext_*` (98k params): small, fast, low risk
   of forgetting.
2. **Synthetic damage on clean clips, labels for free** (same damage code as the
   stress test): shrink the face to a target size -> true face_px; cover x % of the
   mouth -> true visible fraction; blur / compression / frame drops; per-frame,
   sometimes only a 1 s window.
3. **Losses**: the original CTC + attention loss (same weighting as Auto-AVSR
   training, ctc weight 0.1) on the damaged clip's text, plus a visibility loss:
   BCE or regression of q against the true visible fraction (optionally scaled by
   size). Possibly a consistency loss: damaged-clip encoder features close to the
   clean-clip features (teacher = the frozen original on the clean clip).
4. **Checks before keeping a module** (rule written before results): it must
   improve the stress-test boundary (self-agreement and WER at the damaged levels)
   without hurting the clean level beyond its 95% range; ablate each module alone.
5. Optional later step: unfreeze the last Conformer blocks with a small learning rate.

## 5. Data needed

- Clean, transcribed talking-face clips for training (damage is added by us).
  Open: LRS3 can no longer be downloaded; LRS-VoxMM is test-only. Candidates to
  check for licence/access: VoxCeleb2 (no transcripts), LRS2 (BBC licence),
  GRID (lab, fixed grammar, CC BY 4.0), public-domain government/NASA video.
- A test set that the training never sees (LRS-VoxMM test when access arrives).

## 6. Open questions

- Which modules does the stress test justify? (worker A's boundary results)
- Face size signal: eye-to-mouth distance vs face-box width; what if the face is
  not found at all (no landmarks -> no face_px)?
- Is yaw estimable well enough from 4 key points?
- Should q also feed the CTC word confidence in records, and how to calibrate it?
- The Conformer convolution (C3) still mixes masked frames with neighbours.
- Training data source (section 5) is the main blocker.
