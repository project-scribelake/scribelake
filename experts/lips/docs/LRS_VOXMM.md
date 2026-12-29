# LRS-VoxMM: what we know, and how we will score on it

LRS-VoxMM is the test set we plan to use in the paper because it is cut from
real YouTube conversations (news, debates, vlogs, ...), much closer to the
videos ScribeLake audits than GRID or LRS3 (TED talks).

**Status (2026-12-29): we do NOT have the data yet.** Access must be requested
at https://cn01.mmai.io/keyreq/voxmm (the user does this; no request was made
by the worker). Everything below was checked on public pages only.

Legend: **[V]** = verified, I opened the page or code myself and read it.
**[I]** = inferred (my best guess from the sources, not confirmed).
**[?]** = unknown until we see the real download.

## 1. Sources

| What | URL |
|---|---|
| Paper: Kwak, Choi, Lee, Chung, *LRS-VoxMM: A benchmark for in-the-wild audio-visual speech recognition*, arXiv 2604.27866v1, 30 Apr 2026 | https://arxiv.org/abs/2604.27866 (HTML: https://arxiv.org/html/2604.27866v1) |
| Project page (VoxMM + LRS-VoxMM, licence, version log, access link) | https://mm.kaist.ac.kr/projects/voxmm/ |
| Official preprocessing code (used to build LRS-VoxMM) | https://github.com/kaistmm/VoxMM (files read: `configs/AV-ASR.yaml`, `tools/asr_preprocessor.py`, `utils/script_utils.py`, `utils/common_utils.py`, `utils/video_utils.py`, `tools/segment_selector.py`) |
| Parent dataset paper: Kwak et al., *VoxMM: Rich transcription of conversations in the wild*, ICASSP 2024 | cited on the project page |

## 2. Size and splits

**[V] Correction to our earlier notes:** "42 videos, 374 speakers, ~7.7 h" is
the test split of the *parent* dataset **VoxMM** v1.0.0 (project page table:
Test = 462 min, 42 videos, 374 speakers, 84k words, 6.5k vocabulary).
**LRS-VoxMM** keeps only the clean, single-speaker, on-screen parts of it, so
it is much smaller. Paper, Table 1:

| LRS-VoxMM split | speakers | utterances | word instances | vocabulary | hours |
|---|---|---|---|---|---|
| Dev  | ~698 | 27k   | 273k | 14k   | 23.5 |
| Test | ~113 | 2,146 | 22k  | 3,062 | 1.8  |

- [V] Evaluation only: there is no training split (paper Table 1 text).
- [V] VoxMM test and dev share no videos (project page).
- [V] Selection rules (paper Sec. 2): 1-25 s long, 2-60 words; no uncertain
  words, overlapping speech, singing; no partly visible / off-screen face, no
  scene change; then a manual check that removed side views, head turns and
  bad audio-video sync. The GitHub config (`AV-ASR.yaml`) says 1-30 s and 2-80
  words, plus "additional manual filtering is needed to produce the final
  LRS-VoxMM": the paper's numbers are the final ones.
- [V] Also released: distorted-audio copies of the sets (noise, reverberation,
  bandwidth limit). These change only the audio, so they do not matter for our
  visual-only lip reader **[I]**.
- [I] Mean utterance length = 1.8 h / 2,146 = **~3.0 s**, ~10.3 words each
  (22k / 2,146). Same length as a GRID clip, but about 1.7x more words.
- [?] Folder name of each split inside the download (the code writes
  `<output_dir>/test/...` and `<output_dir>/train/...`; the paper calls them
  dev/test).

## 3. How the data is shipped (file layout)

- [V] "preprocessed in an LRS-style format **including video files**"
  (project page). The parent VoxMM does *not* include video (only YouTube
  URLs in its metadata); LRS-VoxMM does. So: **pre-cut clips, not YouTube IDs
  to download** [V for "includes video", I for "pre-cut"; the paper's
  "directory structure follows LRS2/3" strongly implies one clip per file].
- [V] Video: 25 fps, **224 x 224 face-track crops** (paper Sec. 2,
  `track_size: 224`, `track_framerate: 25` in `AV-ASR.yaml`). Face tracks use
  LRS-style bounding boxes (project page version log v1.1.0). Audio 16 kHz.
- [V] Layout written by the official code with `dataset_style: lrs3`
  (`common_utils.output_destination`):
  ```
  <split>/<video file name>/<segment index, 5 digits>.mp4
  <split>/<video file name>/<segment index, 5 digits>.txt
  ```
  and the paper: "each sample keeps the original segment index from VoxMM"
  (so speaker id etc. can be looked up in the VoxMM metadata).
- [V] The code writes the label file as one line `Text:  <TRANSCRIPT>` (two
  spaces). [I] The release adds LRS-style extra lines (paper: "Following the
  LRS2/3 label format, we additionally provide SyncNet confidence scores and
  word-level timestamps", word timings from wav2vec 2.0 LARGE forced
  alignment, plus alignment confidence). Our loader reads only the `Text:`
  line, so extra lines do not matter.
- [?] Whether mp4 files carry audio (the code can mux it; we ignore audio).

## 4. Transcript format

From `configs/AV-ASR.yaml` + `utils/script_utils.py` [V] and paper Sec. 2 [V]:
- **UPPER CASE** (`capitalize: True`).
- **Apostrophes kept** (`apostrophe: True`): `I'M`, `DON'T`.
- **Hyphens -> space** (`hypen: False`).
- **Numbers written as spoken words** (`numeric_format: pronunciation`;
  paper: "2026 to twenty twenty six").
- Other punctuation is not kept (the tokeniser regex keeps only letters,
  digits, `'` and `.`) [V for the code; [?] whether any `.` survives, e.g. in
  abbreviations; our normaliser removes it anyway].
- Abbreviations written without spaces (`space_on_abbreviation: False`).
- Disfluencies (stutters, false starts): utterances that have them are
  **removed** (paper); unclear words: utterances removed (paper).
- Fillers / interjections: **dropped**, except these kept as plain words:
  `yeah, oh, aha, wow, boom, whoa, hmm, huh, bam, ooh` (paper + config).
- Overlapping speech: such utterances are removed (paper, `no_overlap`).

## 5. Evaluation protocol in the paper

- [V] Metric: WER (%) per split, Table 2. Visual-only (V) rows use
  "publicly available official checkpoints under their original training
  configurations".
- [V] The paper does **not** state the WER text normalisation, beam size, or
  whether a language model was used. It only says transcripts follow LRS2/3
  conventions "since differences in transcript conventions can introduce
  mismatches in evaluation".
- [V] Auto-AVSR's own test code (`lightning.py`, `test_step` +
  `compute_word_level_distance`, our local copy in `data/reference/auto_avsr`)
  scores with: beam search (beam 40, CTC weight 0.1, no LM), then
  `ref.lower().split()` vs `hyp.lower().split()` edit distance, summed over
  the set and divided by total reference words. No punctuation or digit
  handling (the reference text goes through its tokenizer and back first).
  [I] The paper most likely used exactly this ("original configurations").
  Since LRS-VoxMM references are already upper case without punctuation, our
  normaliser gives the same counts except where the model writes digits or
  punctuation (we turn digits into words; Auto-AVSR counts "82" as one wrong
  word). We save both numbers; `with_digits_kept` is the one closest to the
  paper's protocol.

### Baseline numbers (paper Table 2, WER %, LRS-VoxMM cells = dev / test) [V]

| Modality | Model | LRS3 | WildVSR | LRS-VoxMM dev / test |
|---|---|---|---|---|
| **V** | **Auto-AVSR** (official) | 20.61 | 38.36 | **47.36 / 55.15** |
| V | Auto-AVSR\* (reproduced, trained without LRS3) | 27.64 | 38.26 | 49.39 / 56.55 |
| V | AV-HuBERT | 27.20 | 51.67 | 59.69 / 65.80 |
| V | Llama-AVSR | 24.31 | 49.22 | 62.88 / 70.71 |
| A | Auto-AVSR | 0.99 | - | 11.07 / 13.15 |
| AV | Auto-AVSR | 0.93 | - | 8.91 / 11.03 |

- [V] The official Auto-AVSR models in the paper "are trained on LRS2, LRS3,
  VoxCeleb2, and AVSpeech" with pseudo-labels. [I] That matches our
  checkpoint `vsr_trlrs2lrs3vox2avsp_base.pth` (name = trained on LRS2 + LRS3
  + Vox2 + AVSpeech), so **55.15% test WER is the number our exact rebuild
  should reproduce** if our preprocessing and normalisation match theirs. The
  paper does not name the checkpoint file, so this is still an inference.
- [V] LRS-VoxMM is much harder than LRS3 (20.61 -> 55.15 for the same model).

## 6. Our loader and evaluator (`src/scribelake_lips/evaluate/voxmm.py`)

- `load_split(path)`:
  - a folder -> LRS-style loader: every `<video>/<segment>.mp4` with a
    matching `.txt`; text from the `Text:` line; id `"<video>/<segment>"`.
  - a `.jsonl` file -> our own small manifest interface, one JSON per line:
    `{"utterance_id", "video_path", "transcript", "start"?, "end"?, "video"?}`.
    If the real release turns out to be long videos + timestamps, we write a
    manifest and the evaluator cuts each clip with ffmpeg (`cut_clip`).
- `evaluate(...)` runs the model, scores, appends one JSON line per
  utterance to `data/results/voxmm_test.jsonl` (so a stopped run resumes
  where it stopped), and writes the summary `data/results/voxmm_test.json`.
- Script: `scripts/eval_voxmm.py --data <test folder or manifest> [--limit N]
  [--method beam|greedy] [--threads 4]`. Greedy results go to
  `voxmm_test_greedy.*` so the two methods never mix in one file.
- Normalisation (fixed now, before any LRS-VoxMM result exists; written in
  the results JSON): lower case, **digits -> words** (the references use
  spoken numbers; Auto-AVSR sometimes outputs digits such as "82"), hyphens
  -> space, punctuation removed but in-word apostrophes kept, spaces
  collapsed. The same applied to reference and model text. The
  "digits kept" score is saved next to it for transparency.
- 95% range: bootstrap over utterances (1000 resamples, seed 0), **and** over
  source videos (`wer_95_by_group`): clips from one video share speaker and
  setting, so the per-video range is the more honest one for the paper.
- Preprocessing: our usual pipeline (MediaPipe face points -> mouth crop) is
  run on the 224 x 224 face-track clips, like Auto-AVSR does on LRS3 face
  tracks [I: Auto-AVSR's LRS3 recipe works on those clips].

**Unconfirmed until we have the download:** exact folder names, whether the
`.txt` has extra lines (harmless), whether any `.` or other symbols remain in
transcripts (removed by our normaliser anyway), and which checkpoint / text
normalisation the paper used for 55.15.

## 7. How long will a full test run take?

Measured on this laptop (Intel CPU, 4 torch threads, CPU shared with other
work), GRID s14, 10 clips of 3.0 s / 6 words (`data/results/grid_s14*.json`):

| method | mean s / clip | of which: preprocess / network / decode |
|---|---|---|
| beam (40, ctc 0.1), run 1 | 12.1 (8.5-15.6) | 2.6 / 1.1 / 8.3 |
| beam, run 2 (busier CPU) | 15.6 (10.2-22.6) | 2.7 / 1.5 / 11.5 |
| greedy | 3.8 (1.7-9.4; first clip includes warm-up) | 2.2 / 1.2 / 0.4 |

Greedy is ~4x faster but changed the text on 3 of the 5 reference clips
(same GRID WER, 50/60, by chance). The paper number must use beam.

Older note (reference code, earlier runs): 15-27 s per clip with beam.

LRS-VoxMM test: 2,146 utterances of ~3.0 s but ~10 words (vs 6). Beam search
time grows with the number of output words, so expect roughly 1-2x the GRID
time per clip. Face detection is cheaper on 224 x 224 crops than on GRID's
720 x 576 frames.

| where | method | estimate for the full test set (2,146 utt.) |
|---|---|---|
| this laptop, CPU | beam | **~7-16 h** (12-27 s per utterance) |
| this laptop, CPU | greedy | **~2-4 h** (4-6 s per utterance; MediaPipe preprocessing is most of it) |
| friend's RTX 4050 6 GB | beam | **~1.5-3 h** [guess, not measured: network + beam on GPU ~1-3 s, MediaPipe stays on CPU ~1-2 s] |
| Lightning AI cloud GPU | beam | similar to the 4050 or faster; only worth it for the 27k-utterance dev set (~12x the test set) |

Because results are appended per utterance and the run resumes, the CPU run
can be split over several nights (`--limit` for a first quick look, e.g.
`--limit 100`, ~20-45 min with beam).
