# Lips stress test: distance x visibility (baseline, unchanged model)

Status: BASELINE MEASURED on 2026-12-29 to 2027-01-01, CPU laptop, greedy decoding for the full grid
plus a beam-search check on a subset. No model change and no training: this is the
"before" line that every new layer has to beat. Numbers below are copied from
`data/results/stress_*.json` (git-ignored); nothing is rounded beyond 3 decimals.

## Results in one page

Setup: unchanged Auto-AVSR VSR checkpoint (`vsr_trlrs2lrs3vox2avsp_base.pth`), CPU, greedy CTC/attention
decoding for every cell, beam 40 (CTC weight 0.1) on a subset. 61 clips: GRID 34, NASA 6, real2 21
(960x540 copies, see "Deviations"). 2,714 greedy rows + 70 beam rows; summed model time 17,466 s greedy,
1,685 s beam. Full tables: `data/results/stress_baseline_tables.md`; ladders: `stress_baseline_analysis.txt`;
merged summary: `stress_baseline_merged.json` (all git-ignored; rebuilt by `scripts/stress_merge.py`).

"sd" = self-disagreement (damaged text vs the model's own clean text; 0 = unchanged, above 1 = more
inserted words than clean words). Sums over clips, then one ratio. Bootstrap 95% ranges are in the tables.

### 1. Distance (shrink the whole frame; mouth width in source px, eye distance in brackets)

| dataset | route | clean | 40 px (53) | 25 px (33) | 15 px (20) | 10 px (13) |
|---|---|---|---|---|---|---|
| GRID (34) | detector | sd 0 / WER 0.789 | 0.409 / 0.833 | 0.670 / 0.877 | 0.960 / 0.990 | 1.011 / 1.000 (face found 0.012) |
| GRID | oracle | 0 / 0.789 | 0.369 / 0.824 | 0.392 / 0.819 | 0.602 / 0.877 | 0.653 / 0.877 |
| NASA (6) | detector | 0 / 0.252 | 0.103 / 0.132 (n 4) | 0.083 / 0.272 | 0.326 / 0.450 | 1.639 / 1.563 (face found 0.293) |
| NASA | oracle | 0 / 0.252 | 0.043 / 0.175 (n 4) | 0.056 / 0.258 | 0.056 / 0.252 | 0.153 / 0.278 |
| real2 (21) | detector | 0 / 0.403 | 0.151 / 0.217 (n 10) | 0.324 / 0.362 (n 17) | 0.824 / 0.849 | 2.260 / 2.276 (face found 0.439) |
| real2 | oracle | 0 / 0.403 | 0.036 / 0.205 (n 10) | 0.054 / 0.243 (n 17) | 0.293 / 0.453 | 0.448 / 0.514 |

(n < all: clips whose clean mouth was already at or below the target are skipped for that level.)

**Boundaries (detector route = the real pipeline):**
- sd crosses 0.5: GRID between 40 and 25 px mouth; real2 between 25 and 15 px; NASA between 15 and 10 px.
- WER doubles vs clean: real2 (0.403 -> 0.806) between 25 px (0.362) and 15 px (0.849); NASA (0.252 -> 0.504)
  between 15 px (0.450) and 10 px (1.563). GRID cannot double (clean 0.789; ceiling reached at 10 px).
- Working rule for real video: **reliable down to a ~25 px mouth (~33 px eye distance); failing at 15 px
  (~20 px eyes); broken at 10 px.**

**Detector failure vs model failure.** The oracle route (clean face points, moved with the damage) is the
best a perfect face finder could do. At 15 px the detector route loses much more than the oracle:
real2 0.824 vs 0.293, NASA 0.326 vs 0.056, GRID 0.960 vs 0.602. At 10 px the default detector finds a
face in 1.2% (GRID), 29.3% (NASA), 43.9% (real2) of frames. So **most of the distance loss on real video is
bad or missing face points**; the rest (oracle real2 0.293 at 15 px, 0.448 at 10 px; GRID 0.602 / 0.653) is
the model itself reading tiny mouths. Worker G's opt-in `detector="small_faces"` was NOT used in this run
(default detector only); measuring it on the same ladder is the obvious next check.

### 2. Visibility (share of the estimated mouth box covered; detector / oracle sd)

| damage | GRID | NASA | real2 |
|---|---|---|---|
| block from left 25% | 0.489 / 0.494 | 0.222 / 0.132 | not run |
| block from left 50% | 0.591 / 0.585 | 0.250 / 0.979 * | 0.547 / 0.797 |
| block from left 75% | 0.852 / 0.824 | 0.424 / 0.382 | 0.788 / 0.892 |
| block from left 90% | 0.960 / 0.915 | 0.438 / 1.069 * | not run |
| block from bottom 50 / 75% | 0.858 / 0.949 (det.) | 0.417 / 0.444 (det.) | not run |
| hand-like blob 25% | 0.597 / 0.619 | 0.125 / 0.104 | not run |
| blob 50% | 0.852 / 0.881 | 0.479 / 0.368 | 0.596 / 0.792 |
| blob 75% | 0.960 / 0.938 | 0.910 / 0.396 | 1.020 / 0.976 |
| blob 90% | 1.017 / 1.011 | 0.479 / 0.431 | not run |
| 1 s hand pass, 75% / 100% | 0.801 / 0.864 (det.) | 0.014 / 0.132 (det.) | 100%: 0.371 / 0.342 |
| control: whole box covered | 1.074 | 0.479 | not run |
| control: big block (whole lower face) | 1.324 | 1.042 | not run |

\* NASA oracle rows with very wide ranges (0.979: 0.097-2.725; 1.069: 0.153-3.336) are driven by one or two
clips producing many inserted words; not explained yet, treat as noise (n = 6 clips).

**Boundaries:** on real video sd passes 0.5 **at about half the mouth covered** (real2 block 50%: 0.547,
blob 50%: 0.596; NASA blob between 50% 0.479 and 75% 0.910). Occlusion is **a model failure, not a
detector failure**: detector and oracle routes are close on GRID and face found stays ~1.0.
**The model does not go quiet when it cannot see**: with the whole lower face covered it writes MORE
words than on the clean clip (sd 1.324 GRID, 1.042 NASA). NASA's "whole box covered" (0.479) shows the
estimated box is smaller than the real lips (see CLAIM-RISK).

### 3. Frozen frames (stream stalls): random vs burst, same share (detector sd)

| | 10% random | 10% burst | 30% random | 30% burst | one 1 s freeze |
|---|---|---|---|---|---|
| GRID | 0.472 | 0.608 | 0.705 | 0.875 | 1.239 |
| NASA | 0.097 | 0.104 | 0.243 | 0.312 | 0.254 |
| real2 | not run | not run | 0.426 | 0.638 | not run |

**Bursts hurt more than the same share of random drops** on every dataset (matches prior work, arXiv 2312.10088).

### 4. Picture quality (detector sd)

| | blur 0.05 / 0.1 / 0.2 | JPEG q20 / q10 | H.264 CRF 35 / 45 |
|---|---|---|---|
| GRID | 0.585 / 0.597 / 0.625 | 0.602 / 0.847 | 0.818 / 1.312 |
| NASA | 0.056 / 0.069 / 0.215 | 0.069 / 0.236 | 0.264 / 0.840 |
| real2 | not run | not run | CRF 45: 1.212 |

Mild blur and JPEG q20 barely matter on real video; **heavy stream compression (CRF 45) breaks reading**.
GRID reacts to everything because its clean reading is already unstable (clean confidence 0.450, WER 0.789).

### 5. Several faces on screen (real2, default single-face route)

Multi-face segments (multi_face_frac >= 0.5, n = 4): clean WER **1.212** vs 0.223 for the 17 single-face
segments. The default route reads the wrong face (it keeps the original pipeline's face choice). This is
the single biggest real-video loss and is not a distance/visibility effect; `track="main"` (worker C) was
not used in this run.

### 6. Does the model know when it is failing?

Per clip-and-condition, the mean CTC confidence and the encoder cosine both fall as self-disagreement
rises: Spearman rho(confidence, sd) = -0.885 real2 (406 rows), -0.873 NASA (311), -0.564 GRID (1,796);
rho(cosine, sd) = -0.812 / -0.817 / -0.577. So a usable "I can't see" signal exists in the model already,
but it is not calibrated and its level differs per clip (e.g. NASA whole-box cover: confidence 0.543 while
48% of the words changed). Clean confidence: GRID 0.450, NASA 0.789, real2 0.645.

### 7. Greedy vs beam (same clips and conditions, detector route)

- GRID s14 (10 clips x 5 conditions, 50 pairs): texts identical in 20 of 50 (0.400); mean sd moves the same
  way: 25 px beam 0.809 vs greedy 0.765; 15 px 1.030 vs 1.039; block 50% 0.800 vs 0.718; block 75% 0.830 vs 0.893.
- real2 (4 clips, 18 pairs): texts identical in 1 of 18; **beam is clearly more robust on real video**:
  15 px 0.528 vs 1.082; block 50% 0.591 vs 0.928; block 75% 1.020 vs 1.463. Beam WER on the 4 clean clips
  0.619 vs greedy 0.543 (one of the 4, R5_010, is a multi-face shot).
- So greedy shows the same ORDER of conditions but exaggerates real-video fragility; boundary numbers from
  the greedy grid are conservative (the beam model breaks a little later). n = 4 real2 clips: indicative only.

### Ranked gaps and which planned part targets each

| rank | gap (real video) | size of the loss | failure of | planned fix |
|---|---|---|---|---|
| 1 | several faces, wrong face read | clean WER 1.212 vs 0.223 (n 4 vs 17) | face choice | existing `track="main"` (measure it); not a new layer |
| 2 | far faces, mouth <= 15 px | real2 sd 0.824 (15 px), 2.260 (10 px) | mostly face points; rest model | `detector="small_faces"` (exists) for the points; **size-aware FiLM** for the model part (oracle 0.293 / 0.448) |
| 3 | half or more of the mouth covered | real2 sd 0.547 (block 50%), 0.596 (blob 50%), 0.788-1.020 at 75% | model | **attention pooling** (read the visible part) + **visibility score + attention gates** |
| 4 | fully hidden mouth still produces text | sd 1.042-1.324 with the lower face covered | model | **visibility score** to silence / down-weight, and pass "lips not readable" to fusion |
| 5 | frozen frames in bursts / stalls | real2 burst 30% 0.638 vs random 0.426; GRID 1 s freeze 1.239 | model | **missing-frame mask** (needs a frozen-frame detector in preprocessing) + visibility score |
| 6 | heavy compression | sd 0.840-1.312 at CRF 45 | model | no planned layer: compression augmentation in training |
| 7 | mild blur / JPEG | NASA sd <= 0.236 | model | low priority |

Not tested: head turn / side view (cannot be faked from a front view), real (not simulated) far shots,
low light, motion blur.

## Deviations and run notes (read before quoting numbers)

- **real2 resized to 960x540.** The NASA 2025-2026 clips are 1080p; one clip plus its damaged copy needed
  about 3 GB RAM and crashed runs. The 21 selected segments were re-encoded to 960x540 (`scale=960:540:
  flags=area`, libx264 CRF 12, same 247 frames at 25 fps for R3_000) into `data/real2_540/` with their own
  manifest; dataset name `real2_540`. The "clean" condition is this 540p copy, so its mouths are half the
  1080p size (median 39 px before the distance ladder), and several 40 px (and some 25 px) cells are skipped.
- **real2 selection** (written in `data/results/real2_selection.json` before any real2 run): every 4th of
  the 82 segments in sorted id order = 21 segments (4 medium-distance, 4 multi-face). An earlier 34-clip rule
  was replaced before running, for CPU time; both are recorded there. 13 conditions only (no 25% levels,
  no blur/JPEG, no 1 s freeze) for the same reason.
- **GRID**: 34 clips = all 10 of s14 + the first 3 clips of s1, s2, s3, s4, s5, s20, s22, s23
  (`--per-speaker 3`). All 35 conditions; the two "control" conditions were added after the first 20 clips
  and were then run on all clips.
- **NASA S1-S6** (854x480): the original 33 conditions + the 2 controls; S5 has no caption (self-agreement only).
- **Shards.** The run was split into shard files (`stress_greedy_grid_<speaker>.jsonl`,
  `stress_greedy_real2_{a,b,c}.jsonl`, `stress_beam_subset{,_real2}.jsonl`); two shards crashed out of
  memory and were resumed from their saved rows (the script skips finished rows). Merged with
  `scripts/stress_merge.py` (dedupe on clip + condition + route).

## CLAIM-RISK

- Small n: 6 NASA clips (151 words), 21 real2 clips (most from one NASA briefing, 3 main speakers),
  4 real2 clips in the beam check. Ranges are wide (see tables).
- All damage is synthetic: shrinking is not a real far camera (no real lens blur, noise or compression on the
  small face); blocks and blobs are not real hands.
- "Share covered" is of an ESTIMATED mouth box from the 4 detector points + mean face; the real lips are
  somewhat larger (NASA whole-box control sd 0.479), so true covered shares are lower than the labels.
- GRID's clean WER is 0.789 (grammar never seen), so GRID only supports self-disagreement, not WER.
- NASA captions contain some errors ("crude" for crewed, etc.), inflating WER a little; self-disagreement is
  unaffected.
- Greedy decoding for the full grid; beam shows the same order but smaller real-video losses.
- The NASA/real2 clips may overlap the model's training sources in style (YouTube-like briefings); not known.


## How it works

Code: `src/scribelake_lips/stress/` (damage.py, metrics.py), `scripts/stress_test.py`, `scripts/stress_merge.py` (merge shards + tables),
`scripts/make_damaged_set.py`, tests in `tests/test_stress_damage.py`.

1. Every clip is decoded at 25 fps. On the CLEAN frames we run the pipeline's own
   face detector (MediaPipe, 4 points: both eyes, nose tip, mouth centre), fill gaps
   and smooth exactly like the pipeline.
2. **Where the mouth is.** The detector has no mouth-corner points. We map the mean
   face's 20 lip points (`20words_mean_face.npy`, points 48-67) into the frame with
   the similarity transform fitted on the 4 points (OpenCV LMEDS, the same estimator
   the pipeline uses to straighten the face, run from the mean face to the frame).
   - **eye distance** (px between the two smoothed eye points) is the directly measured
     face size. It is reported for every condition.
   - **mouth width** = 45.03 px x the scale of that transform (45.03 px = mean-face
     mouth corner distance, points 48-54). It is the number of source pixels the
     model's mouth crop is made from. It is not exactly 0.8293 x eye distance (the
     mean-face ratio 45.03 / 54.29) because the fit also uses the nose and mouth
     points. Measured ratio mouth width / eye distance: GRID s14 bbad9n 75.6 / 101.5
     = 0.745; NASA S1 43.2 / 57.8 = 0.747; NASA S2 43.4 / 57.5 = 0.755.
   - **mouth box** = the box around those 20 mapped lip points. Looking at the preview
     sheets (`data/stress/previews/`), the real lips of the GRID s14 speaker reach a
     little past the box at the corners, so "share covered" is the share of the
     ESTIMATED box, and the real lip area covered is somewhat lower (CLAIM-RISK below).
   - In the straightened picture the model's crop is cut from, every mouth is 45.03 px
     wide. A source mouth narrower than about 45 px is therefore stretched UP.
3. The damage is applied to the RAW frames, before face detection (stress/damage.py):

   | family | levels | what it does |
   |---|---|---|
   | distance | mouth 40, 25, 15, 10 px | shrink the whole frame (INTER_AREA) so the median mouth width is that size, paste it centred on a flat canvas (median border colour) of the original size; skipped if the clean mouth is already at or below the target |
   | block_left | 25, 50, 75, 90 % | dark (30,30,30) block over that share of the mouth box, from the left |
   | block_bottom | 50, 75 % | same, from the bottom |
   | blob | 25, 50, 75, 90 % | skin-coloured (median colour at the nose tip), soft-edged tilted ellipse entering from the bottom right, sized by bisection to cover that share of the box (hand-like) |
   | window | 75, 100 % | block_left, but only for 1 s in the middle of the clip (a hand passing) |
   | blur | sigma 0.05, 0.1, 0.2 x mouth width | Gaussian blur of the mouth box grown by 50 %, soft edge |
   | jpeg | quality 20, 10 | every frame through JPEG |
   | h264 | CRF 35, 45 | whole clip through libx264 yuv420p preset medium |
   | drop | 10, 30 % random | frames frozen (previous frame repeated) at random |
   | burst | 10, 30 % | frozen in runs of 5 frames (0.2 s), placed at random |
   | gap1s | one 1 s freeze | in the middle of the clip (a stalled stream) |
   | combo | 25 / 15 px x block_left 50 / 75 % | distance, then block |

   Every random choice uses a fixed seed per (clip, condition). `make_damaged_set.py`
   writes the per-frame labels (eye px, mouth px, visible share, frozen, clean face
   present, settings, seed) to `data/stress/labels/`, a preview sheet per clip to
   `data/stress/previews/`, and the videos only with `--save-video` (lossless, large).
   `stress_test.py` rebuilds the same frames in memory.
4. Every damaged clip is read twice:
   - **detector route**: the normal pipeline (the face detector runs on the damaged frames);
   - **oracle route**: the clean clip's face points, moved with the damage (no detector).
   The gap between the two = what the face detector loses. The oracle route is run for
   distance, block, blob, window and combo; the other families are detector only.
   The in-memory route gives exactly the pipeline's mouths on a clean clip (test).
5. Scores per condition (sums over clips, then one ratio):
   - **WER** vs the true text (digits kept; digits->words next to it), 95% bootstrap over clips;
   - **self-disagreement**: WER of the damaged text against the model's OWN clean text
     (digits->words normaliser). 0 = same words as on the clean clip. Needs no transcript.
     This is the main robustness measure, because GRID's clean WER is already very high;
   - **face found**: share of frames where the detector saw a face;
   - **confidence**: mean CTC probability of the written tokens (not calibrated);
   - **cosine**: mean over frames of cos(encoder feature damaged, clean), 768-d features.

## Data used

- GRID (University of Sheffield, CC BY 4.0): speaker s14 (10 clips) and the first 3 clips
  of s1, s2, s3, s4, s5, s20, s22, s23 (24 clips) = 34 clips, 6 words each, studio video
  720 x 576, mouths about 75-79 px wide. Clean WER is very high (the model never saw
  GRID's grammar), so only self-disagreement and cosine are meaningful there.
- NASA (public domain, docs/REAL_VIDEO_CHECK.md): segments S1, S2, S3, S4, S6 with captions,
  S5 without (self-agreement only), 854 x 480, mouths 26-68 px wide.
- real2 (NASA Image and Video Library, 2025-2026, public domain; `data/real2/`, worker B): 21 of 82
  segments by the fixed rule above, tested as 960x540 copies (`data/real2_540/`).
- Head turn / side view is NOT simulated: a convincing side view cannot be made from a
  front view. It is an untested gap.
