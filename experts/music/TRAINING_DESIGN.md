# Music detector fine-tuning: design (issue #7)

Status: approved by the maintainer on 2026-12-25, with MUSAN as the only music source.
Full-band music (such as FMA) is a possible next experiment, not part of this one.

**Second version, 2026-12-28.** The first model (`runs/ft1`) marked clean music as speech, because in
our mixes only clips with speech had a clean background. Changed: one background rule for all clips,
more normal music alone (also in val and test), false speech in music is scored, and a new
best-checkpoint rule. The new clips are in `data/frozen2`. Results of the two versions are measured on
different clips, so they cannot be compared directly. Section 8 has both versions on the same clips.

Goal: answer "is music playing?" and "is speech playing?" over time, better than
the original PANNs on music under speech and on very quiet music, with no more
false alarms on speech-only clips.

## 1. Files and owners

| File (under `experts/music/`) | Owner |
|---|---|
| `scripts/download_musan.py`, `scripts/download_librispeech.py` | A |
| `src/scribelake_music/train/splits.py`, `train/mix.py` | A |
| `tests/test_splits.py`, `tests/test_mix.py` | A |
| `src/scribelake_music/train/metrics.py`, `train/evaluate.py` | B |
| `tests/test_metrics.py`, `tests/test_evaluate.py` | B |
| `src/scribelake_music/train/detector.py`, `train/finetune.py` | C |
| `tests/test_detector.py`, `tests/test_finetune.py` | C |
| `train/__init__.py`, `pyproject.toml` (adds `scipy`), `TRAIN_ON_GPU.md`, this file | Lead |
| nothing (read-only review) | D |

A and B run in parallel. C starts when their interfaces pass tests. Nothing under
`model/` changes, so the parity tests keep their meaning.

## 2. Interfaces

```python
# splits.py
build_splits(musan: Path, librispeech: Path, seed: int) -> dict   # {"train"|"val"|"test": {"music"|"speech"|"noise": [Source]}}
save_splits(splits, path); load_splits(path); check_disjoint(splits)  # raises on any overlap
# Source: path, kind, group (artist / speaker / file), has_vocals (music only), corpus

# mix.py
CONDITIONS: dict[str, Recipe]
make_clip(splits, split: str, condition: str, seed: int, index: int) -> Clip   # pure function of its arguments
class TrainMix(torch.utils.data.Dataset)      # draws the condition by weight, then make_clip
freeze_set(splits, split, n_per_condition, seed, out: Path)       # float WAVs + set.json with SHA-256 of every file
load_frozen(out: Path) -> list[FrozenClip]    # refuses to load if any hash differs
# Clip: audio float32 [320000]; frames bool [1001, 2]; steps float32 [31, 2]; loss_mask float32 [31, 2]; meta dict

# FrozenClip: path, condition, frames bool [1001, 2], music_group (str or None), meta dict, audio() -> float32 [320000]
# Column order everywhere: 0 = music, 1 = speech. Frame t is centred on t * 10 ms.
# The four music conditions: "music_louder", "music_equal", "music_much_quieter", "music_quiet_alone".
# Others: "music_normal_alone", "speech_only", "noise_only"; training only: "music_quieter".

# metrics.py
f1(tp, fp, fn) -> float                       # 0-100; nan if the condition has no music at all
counts(scores, labels, threshold) -> (tp, fp, fn, tn)
choose_threshold(scores_by_condition, labels_by_condition) -> float
bootstrap_ci(per_clip_counts, groups, seed) -> (low, high)

# detector.py
class MusicSpeechDetector(Cnn14DecisionLevelMax):  # n_classes=2, column 0 = music, 1 = speech
    from_panns(path) -> MusicSpeechDetector
    step_logits(audio) -> Tensor              # [B, 31, 2]
load_detector(path, device) -> nn.Module      # original PANNs (527 outputs) or our checkpoint; .scores(audio [B, 320000]) -> [B, 1001, 2]
```

```
python -m scribelake_music.train.mix      freeze --split val|test --out data/frozen2/<split>
python -m scribelake_music.train.finetune --out runs/<name> --batch-size 16 --grad-accum 1 --amp bf16 [--max-steps N] [--resume]
python -m scribelake_music.train.evaluate --checkpoint <file> --val data/frozen2/val --test data/frozen2/test --out runs/<name>.json
```

## 3. Model

- `Cnn14DecisionLevelMax` with a 2-output head. Head rows are copied from PANNs
  rows **137 (Music)** and **0 (Speech)**. So before training it must give exactly
  the original's two scores. This is a test, and it makes "step 0" the baseline.
- Loss: binary cross-entropy with logits on the 31 steps of 320 ms, per output,
  averaged over unmasked steps. Step `k` covers 10 ms frames `32k` to `32k + 31`.
- **The log-mel frontend always runs in float32.** Its floor is 1e-10, which rounds
  to 0 in fp16, so quiet audio would become `log10(0)` = -inf. That is exactly
  the case we want to improve.
- **BatchNorm running statistics are frozen** (all BatchNorm layers stay in eval
  mode). The scale and shift weights still train. Why: the stored statistics come
  from about 2 million varied clips, ours would come from 16 synthetic ones, and
  very quiet clips would pull the per-band input statistics around. It also makes
  batch 8 with 2-step accumulation equivalent to batch 16, which is not true when
  BatchNorm uses batch statistics.
- SpecAugment: frequency stripes as in PANNs. Time stripes are cut from 64 to 16
  frames, because a 64-frame stripe can blank a whole labelled step.

## 4. Data

| Split | Speech | Music and noise |
|---|---|---|
| train | LibriSpeech train-clean-100 + MUSAN speech | 80% of MUSAN |
| val | LibriSpeech dev-clean | 10% of MUSAN |
| test | LibriSpeech test-clean | 10% of MUSAN |

- LibriSpeech subsets have different speakers. We check this again by speaker ID.
- MUSAN music is grouped by **artist**, so one artist is never in two splits.
  Noise is grouped by file; three known pairs of duplicate recordings stay together. Splitting happens before any mixing.
- **Leak to avoid:** part of MUSAN speech and all of LibriSpeech come from LibriVox.
  MUSAN speech is used for training only. Files whose reader matches a dev-clean or
  test-clean speaker name, or whose reader is unknown, are dropped. The real files name no
  readers, so all of MUSAN's LibriVox speech is dropped and only its `us-gov` part is used.
- Downloads: MUSAN 11.1 GB, LibriSpeech 7.1 GB (train-clean-100, dev-clean, test-clean).

**Sample rate limit.** Both sets are 16 kHz, so after resampling to 32 kHz there
is nothing above 8 kHz. PANNs listens up to 14 kHz and real TV audio fills that
range. We train on band-limited sound, so gains on our mixes may not carry over to
full-band audio. OpenBMAT is 22,050 Hz, so it can show this up to about 11 kHz. Above
that we would need a full-band music source.

### Clips and labels

10 s, 32 kHz mono. Levels are RMS over the active parts of a source (50 ms windows
within 40 dB of its loudest window), so pauses do not distort ratios.
"dB" below is the music level minus the level of the speech that plays under it.

| Condition | Training range | Val and test range | Training share |
|---|---|---|---:|
| music louder than speech | +3 to +12 dB | +5 to +10 dB | 13% |
| equal | -3 to +3 dB | -1 to +1 dB | 13% |
| quieter (training only) | -10 to -3 dB | - | 9% |
| much quieter | -25 to -10 dB | -20 to -10 dB | 18% |
| very quiet music alone | -60 to -40 dBFS | -55 to -40 dBFS | 10% |
| normal music alone | -35 to -10 dBFS | -30 to -12 dBFS | 12% |
| speech only | - | - | 15% |
| noise only | -60 to -20 dBFS | -60 to -20 dBFS | 10% |

- Speech sits at -30 to -18 dBFS. Every clip gets a steady noise floor, so the model
  cannot learn that "not digital silence" means music. It is 10-60 dB below the **quietest**
  source: from easy to hear to almost silent.
- **The background must not say what is in the clip.** A clip with one source (speech, music or
  noise alone) therefore draws a music-to-speech ratio too, and gets the background of a mix with
  that ratio. A test checks that the background looks alike in all kinds of clips. (Before, it was
  40-55 dB below speech, but 10-25 dB below music or noise without speech. This gave speech away.)
- Training clips also get MUSAN noise 30% of the time, 0-20 dB below the quietest source, by the
  same rule.
- If a mix would clip, the **whole** mix is turned down, which keeps the ratio.
- **Music starts or stops mid-clip in every val and test music clip** (playing for
  30-70% of the time), and in half of the training ones. Without music-free time, a
  detector that always says "music" would score F1 = 100.
- Labels come from the clean sources before mixing. Music is on between its start and
  stop; crops with silent stretches are redrawn. Speech uses an energy check,
  with pauses under 0.5 s filled in. A step is positive if at least half of it is.
- Where a song has vocals and nobody is talking, the speech loss is masked,
  because "is singing speech?" has no clear answer here.

## 5. Metrics

- **Music F1** (0-100) per condition: true and false positives pooled over all 10 ms
  frames of its clips. Labels are exact to 10 ms, so the 320 ms steps cost both models equally.
- **False alarms**: % of speech-only frames marked as music. Noise-only is reported too.
- Raw thresholded scores, no smoothing, the same for both models.
- **Threshold:** for each model, the value that maximises the average music F1 over the
  four music conditions on **validation**. Stored in the result file, then applied to test.
- 95% intervals come from resampling by music file, because MUSAN's 10% test share holds
  few distinct songs.
- **Music marked as speech**: % of the time that songs without singing, playing alone, are marked as
  speech. Songs with singing are reported separately. Speech F1 counts these mistakes too, except
  in songs with singing.
- Extra rows, not in your table: speech F1, and music F1 with the fine-tuned threshold
  raised until its validation false alarms match the original's. This shows whether a gain
  is real or only a looser threshold.
- OpenBMAT: "not available" in this table; it has its own result (section 9). Testing only. Rules below.

Frozen sets (7 conditions): 200 clips per condition for test, 100 for val, stored as files with
hashes. The evaluator refuses changed files.

### OpenBMAT (rules fixed on 2026-12-25, before anyone here had seen the data)

- 1,647 files of real TV audio, about 60 s each, labelled by three people. It has no speech
  labels, so it only tests music.
- **Nothing is chosen on it.** `openbmat.py` takes both checkpoints and thresholds from the saved
  result files, and does not open the frozen sets again.
- **Number for the table:** music F1 over all 10 ms frames, where music means that at least two of
  the three annotators heard it. Intervals resample files.
- Also reported: false alarms (% of the time without music), F1 where all three agree, and the mean
  F1 over the three annotators, which is how the dataset paper counts.
- Files are cut into 10 s windows, the length used for training and for choosing thresholds.
- Frames without a clear label from all three are left out and counted. Above 1% it stops.
- **Check on our reading of the labels:** they must give the paper's own numbers to within 0.5
  points (94.78% full agreement; 48.94, 50.02 and 50.34% without music) before a model runs.
- The file layout came from the paper and from two public projects that read the real files. On
  2026-12-31 we checked it on the files themselves: 1,647 readable recordings (27.4 hours), no moment
  without three labels, 94.78% full agreement, and 48.94, 50.02 and 50.34% without music, as in the paper.

## 6. Training

- AdamW, learning rate 2e-5 for the pretrained layers and 1e-4 for the 2-output head,
  5% warm-up, cosine decay, gradient clipping at 1.0, seed 0. These are starting
  values and may only be changed using validation results.
- 6,000 steps at batch 16, bf16. Validate every 500 steps.
- **Best checkpoint:** highest average validation music F1 among checkpoints whose
  validation speech-only false alarms are no higher, and speech F1 no lower, than at step 0
  (the original). If none qualifies, we report that and do not lower the bar. In the second version
  none did; section 8 says what we did then.
- Each run saves arguments, seed, commit, split hash, loss, step time and peak memory.
  Resume restores model, optimizer, schedule, random state and step.

## 7. Pass conditions

| Agent | Tests |
|---|---|
| A | dB ratios within 0.1 dB of the request; label edges within one 10 ms frame; no shared file, artist or speaker; same seed gives identical bytes; changed frozen file is refused |
| B | F1, false alarms and threshold match hand-worked examples; no-music and all-music cases; full command runs with a stand-in detector |
| C | step 0 equals PANNs within 1e-6; silent and very quiet input gives finite loss under autocast; BatchNorm statistics unchanged after a step; `load_detector` returns PANNs columns 137 and 0 in the right order; loss falls on one tiny batch; interrupted + resumed run equals an uninterrupted one |
| D | written findings with file, line and evidence |

All 23 existing tests must still pass. New tests use small generated audio, on CPU, without downloads.

## 8. Result of the second version (2026-12-28)

**The rule of section 6 chose no checkpoint.** All 12 had more false alarms on validation speech than the
original (1.62-2.71% against 1.21%), each at the threshold with its best music F1. At the last
one, all false alarms were in 4 of the 100 speech-only clips.

**We then changed how the music threshold is chosen, after seeing these validation results.** The
maintainer approved it before the test clips were scored. We took the weights of the last step (6,000)
and raised the music threshold from 0.3599 to 0.5268, the lowest value with no more validation false
alarms than the original (1.20%). `evaluate.py` had this calculation from the start, as its "matched
false alarms" rows. The limits on false alarms and speech F1 stayed the same. The cost is 0.17 points
of validation music F1 (95.09 to 94.92). The result is `runs/ft2/best.pt`.

Test clips (`data/frozen2/test`), scored once for each model:

| | original PANNs | first model (`ft1`) | second model (`ft2`) |
|---|---:|---:|---:|
| Music louder than speech, F1 | 93.8 | 97.0 | **97.3** |
| Music equal to speech, F1 | 93.7 | 96.4 | **96.5** |
| Music much quieter than speech, F1 | 83.5 | 93.3 | **92.9** |
| Very quiet music alone, F1 | 92.7 | 98.2 | **97.8** |
| Mean of these four | 90.9 | 96.2 | **96.1** |
| False alarms, speech only | 1.1% | 0.5% | **0.2%** |
| False alarms, noise only | 8.5% | 4.2% | **1.6%** |
| Speech F1 | 91.3 | 93.7 | **96.4** |
| Music without singing, alone, marked as speech | 5.6% | 20.4% | **2.7%** |
| Songs with singing, alone, marked as speech | 36.6% | 55.0% | **44.8%** |

- The last column uses the raised music threshold. The other two use their best music F1 on validation.
  With the same raising, `ft1` has a mean of 96.3, and 0.1% and 3.3% false alarms.
- **Better than `ft1`:** speech, and music no longer taken for speech. **Not better:** music F1, which is
  the same within the uncertainty of the test.
- **Still open:** singing is often marked as speech. In training, the speech answer is not scored where a
  song with singing plays and nobody talks, so the model was never told what singing is. Pauses in the
  talking while music plays are often marked as speech too (63.1% of only 35 s in the validation mixes;
  `ft1` 74.5%, original 70.2%). OpenBMAT: section 9.

## 9. Result on OpenBMAT, real TV audio (2026-12-31)

`openbmat.py`, with the rules of section 5, on all 1,647 recordings. Saved in `runs/ft2_openbmat.json`:

| | original PANNs | `ft2`, best music F1 | `ft2`, raised threshold (the one in `best.pt`) |
|---|---:|---:|---:|
| Music F1, at least two of three annotators | 85.6 | 85.7 | **87.3** |
| Change (95% interval) | | +0.1 (-0.8 to +1.0) | **+1.7 (+1.0 to +2.4)** |
| False alarms, % of the time without music | 7.3% | 23.0% | **15.9%** |

**The gain on our own mixes carries over only in small part, and the promise about false alarms does not
hold.** On our test clips, F1 rose by 5 points and false alarms on speech were 0.2%. On real TV, false
alarms are twice those of the original. Our validation clips did not show this, so they do not stand for real TV.

`scripts/evaluate_openbmat.py` tests the whole inference pipeline on the same recordings and gives the
details: [the report](results/openbmat/evaluation_report.md). Its F1 is 87.6 and its false alarms 15.2%. The two
differ because the pipeline ignores changes under 0.5 s and does not use the GPU's faster rounding.

## 10. A validation set that sounds more like TV (2026-12-31)

**Why.** Our validation clips did not warn us about false alarms on real TV (section 9): the speech in them
is audiobooks. OpenBMAT stays a test, so we may not choose anything with it. This set has people talking
in real rooms, and we may choose with it. It is `data/frozen_tv1/val`: 1,700 clips of 10 s, made by
`train/tvlike.py` and scored by `train/evaluate_tvlike.py`. Commands: [TRAIN_ON_GPU.md](TRAIN_ON_GPU.md), step 8.

| Talk from | Licence | Pieces | People | Rooms |
|---|---|---:|---:|---:|
| NOTSOFAR-1, test part: office meetings, conference device in the room | CC BY 4.0 | 100 | 12 | 9 |
| AMI, validation part: meetings, half headsets, half room microphone | CC BY 4.0 | 100 | 21 | 3 |
| VoxPopuli: speeches in the European Parliament, 16 languages | CC0 | 100 | 100 | not known |
| DiPCo: dinner parties, half close microphones, half one far microphone | CDLA-Permissive 1.0 | 100 | 32 | 1 |

- **Talk without music:** these 400 pieces. Time marked as music here is a false alarm.
- **The same talk with a song:** each piece three more times, with one of our 63 validation songs, at the
  three levels under speech of section 4. Only the song is different, so nothing else gives the music away.
- **Real music in the room:** 100 other pieces of DiPCo, from after the music was switched on. Nobody noted
  where it can be heard, so this part is reported on its own and nothing is chosen with it.

Rules, fixed before any model was scored on these clips:

- Somebody talks for at least 80% of a piece, at least 10 dB louder than the background of that recording.
  Recordings take turns, and pieces do not overlap.
- No piece is picked by what a model says about it. But both models had run on samples of all four collections
  before: 52 of the 100 DiPCo pieces and 6 of the 100 AMI pieces are from recordings in those samples.
- The song is never quieter than the background of the recording. Otherwise we would label music that
  nobody can hear.
- Talk labels come from the word times of AMI and NOTSOFAR-1, the sentence times of DiPCo, and the energy check
  of section 4 for VoxPopuli.
- **The people and rooms of this set stay out of training.** `set.json` lists them. That is why we use the test
  part of NOTSOFAR-1: the people and rooms of its validation part are in its training part too. The training part
  shares nobody and no room with this set, so we may train on it. All rooms of AMI and DiPCo are in this set.

**Result.** Each model was scored once, with the music threshold that the old validation clips chose: original 0.0119,
`ft1` 0.5663, `ft2` 0.5268 (for our two models the raised one). Saved in `runs/ft1_tv1.json` and `runs/ft2_tv1.json`:

| | original PANNs | first model (`ft1`) | second model (`ft2`) |
|---|---:|---:|---:|
| False alarms in all talk without music | 1.7% | 4.1% | 12.0% |
| - office meetings (NOTSOFAR-1) | 0.7% | 4.1% | 11.6% |
| - meetings, headsets (AMI) | 0.7% | 3.2% | 9.9% |
| - meetings, room microphone (AMI) | 5.5% | 2.5% | 11.7% |
| - parliament (VoxPopuli) | 0.6% | 0.8% | 5.3% |
| - dinner parties, close microphones (DiPCo) | 0.6% | 1.7% | 6.8% |
| - dinner parties, far microphone (DiPCo) | 4.3% | 15.5% | 34.0% |
| The same talk, music louder, F1 | 93.8 | 94.8 | 91.3 |
| The same talk, music equal, F1 | 93.3 | 93.4 | 89.5 |
| The same talk, music much quieter, F1 | 79.6 | 89.1 | 87.6 |
| Mean of these three | 88.9 | 92.4 | 89.5 |
| Real music in the room, time marked as music | 34.0% | 47.6% | 56.1% |
| Speech F1 in the talk without music | 98.1 | 98.2 | 97.6 |

- **This set shows the problem that our old clips missed.** The second model marks 12.0% of the talk as music
  (95% interval 8.9 to 16.2), the original 1.7% (1.0 to 2.4). On real TV it was 15.9% against 7.3%.
- **The second model does worse here than the first.** Where music is louder than speech or equal to it, it
  is also worse than the original. With thresholds chosen the same way on this set (next point), the two are
  alike: 1.7% false alarms and a mean F1 of 92.7 and 92.5.
- **Much of this is the threshold.** The old clips chose 0.5268. Asked for no more false alarms than the
  original, this set would choose 0.8706: 1.7% false alarms and a mean F1 of 92.5 (original 88.9). That is a
  little too kind, because the same clips chose the threshold. Chosen on three collections and measured on the
  fourth, the average is 2.1% false alarms (original 1.7%) and F1 92.1 (original 88.9). DiPCo is the
  weak one: 5.5% false alarms against 2.4%.
- **What 0.8706 would cost:** on the old validation clips, the mean F1 of section 5 falls from 94.9 to 93.0 (original
  89.6). Most of it is lost where music is much quieter than speech (91.6 to 85.8).
- **Real music in the room:** with 0.8706, the second model marks 36.8% of the time, the original 34.0%. The
  difference (-0.7 to +8.1 points) can be chance, so this part shows no clear gain.
- Nothing was changed: `best.pt` and the pipeline still use 0.5268.

**Limits**

- "No music" is what the makers of the recordings say. Nobody has listened to all pieces.
- TV also has crowds, streets, jingles and films. This set has none, so few false alarms here do not
  promise few on TV.
- Nothing above 8 kHz, as in our other clips. Three of the four collections are in English.
- Few people and rooms outside VoxPopuli, so the numbers for one collection are rough.
