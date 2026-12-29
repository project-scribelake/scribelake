# Real-video check (lips expert, issue #3)

A small first look at the lips pipeline on real, YouTube-like videos (not the
clean GRID studio clips). **This is a smoke test, not a benchmark**: only a few
short segments, so the numbers can only show big problems, not small
differences.

## 1. Choice of videos (written down BEFORE any model output was seen)

Rules for choosing: public domain or CC0, on Wikimedia Commons (no YouTube
downloads), short (under ~5 minutes), English captions on Commons, at least one
person talking to the camera, and at least one video with several people and
shot cuts. We download the 480p VP9 copy that Commons makes (smaller files,
same content).

| # | Commons file | Why chosen | Length | Licence |
|---|---|---|---|---|
| V1 | [Administrator Bridenstine- NASA is Committed to Webb Telescope.webm](https://commons.wikimedia.org/wiki/File:Administrator_Bridenstine-_NASA_is_Committed_to_Webb_Telescope.webm) | one speaker, talking head (the "easy" case) | 124.7 s | Public domain (NASA) |
| V2 | [How Do Astronauts Unwind in Space? (jsc2025m000039).webm](https://commons.wikimedia.org/wiki/File:How_Do_Astronauts_Unwind_in_Space%3F_(jsc2025m000039).webm) | several astronauts, many cuts, on the space station | 89.4 s | Public domain (NASA) |
| V3 | [NASA Picks SpaceX for Artemis Human Lunar Lander Development.webm](https://commons.wikimedia.org/wiki/File:NASA_Picks_SpaceX_for_Artemis_Human_Lunar_Lander_Development.webm) | interviews, several speakers, cuts, music (also used by the voice expert) | 266.1 s | Public domain (NASA) |

Captions: the English subtitles stored on Commons for each file
(`api.php?action=timedtext&title=File:...&lang=en&trackformat=srt`).

Segments are chosen from the captions and from looking at still frames only
(one speaker visibly talking, 3-15 s), and written in section 2 before the
lip model is run on them.

**Note found while reading captions (still before any model output):** V2 is
narrated by a voice-over; nobody on screen speaks the caption words. We keep
one V2 segment only to test face tracking and cut finding on a busy video
(several astronauts, many cuts, fades); its word error rate is NOT counted.

Files (480p VP9 copies from Commons' transcodes; downloaded 2026-12-29):

| # | Local file | Download URL | Size (bytes) | SHA-256 |
|---|---|---|---|---|
| V1 | `data/real/V1.webm` | https://upload.wikimedia.org/wikipedia/commons/transcoded/a/a4/Administrator_Bridenstine-_NASA_is_Committed_to_Webb_Telescope.webm/Administrator_Bridenstine-_NASA_is_Committed_to_Webb_Telescope.webm.480p.vp9.webm | 13060482 | `ae0513caaa390989b8506b40523579f5ceab6f3565a7fdd51f44aa4b30ff319f` |
| V2 | `data/real/V2.webm` | https://upload.wikimedia.org/wikipedia/commons/transcoded/e/e6/How_Do_Astronauts_Unwind_in_Space%3F_(jsc2025m000039).webm/How_Do_Astronauts_Unwind_in_Space%3F_(jsc2025m000039).webm.480p.vp9.webm | 9738718 | `a4a6538109ff471f3d2351fcd2654250d80e52eac671438909dd3250fe07fafc` |
| V3 | `data/real/V3.webm` | https://upload.wikimedia.org/wikipedia/commons/transcoded/a/af/NASA_Picks_SpaceX_for_Artemis_Human_Lunar_Lander_Development.webm/NASA_Picks_SpaceX_for_Artemis_Human_Lunar_Lander_Development.webm.480p.vp9.webm | 21304671 | `512dc012dad29f234a0bef1d9148782d8687c5e1d9562f17c698e5612e79f487` |

Total download: about 44 MB.  All three are 854 x 480; frame rates 59.94 (V1),
23.98 (V2), 29.97 (V3) fps, so the pipeline resamples each to 25 fps.

## 2. Segments (chosen from captions + still frames, BEFORE running the lip model)

Start/end = caption start/end times on Commons, so the caption text is exactly
what is said in that span.

| Seg | Video | Span (s) | What is on screen | Caption text |
|---|---|---|---|---|
| S1 | V1 | 0.03 - 11.22 | one speaker, talking head, the whole time (name banner at ~3 s) | Hello, as NASA Administrator I wanted to talk to the entire workforce about the status of one of our flagship missions, the James Webb Space Telescope. |
| S2 | V1 | 11.22 - 25.11 | same speaker, the whole time | As you know there have been delays in the mission's integration and testing, and NASA called an independent review board for the telescope. That review board's assessment has been completed. We have evaluated the board's findings and we |
| S3 | V1 | 101.42 - 111.78 | same speaker, the whole time | ultimately we succeed. We will get there with Webb and I thank you all for your patience and flexibility as we carry out all the great missions of this agency. |
| S4 | V3 | 32.71 - 41.84 | title card over the Moon (~5 s), fade, then speaker 1 (~4 s): hard case with a cut | The importance of landing humans back on the Moon is we're going back in a way that is totally different. |
| S5 | V3 | 52.65 - 59.72 | 4 astronauts in suits waving (~3 s), cut, then speaker 2 seated (~4 s): several faces + a cut | They've spent a lot of blood, sweat, and tears over these last couple years, getting ready for this moment. |
| S6 | V3 | 224.27 - 232.33 | speaker 2 seated, mid shot (small face), the whole time | I'd like to thank the companies for the great work this past year. We've all learned a lot. |
| S7 | V2 | 15.64 - 25.65 | 4 astronauts together, fade, astronaut with saxophone, 3 with guitars; voice-over only | (voice-over, not scored) |

Expectations written before the run: S1-S3 should give a face in ~100% of
frames and 0 cuts; S4/S5/S7 should show cuts; WER on real talk will be high
for a model trained on LRS3 (TED talks), and S4/S5 can only be partly right
because the speaker is not on screen for the whole caption.

**Mistake found after the run (reported, not hidden):** for S5 we misread the
caption time `00:01:52` as 52 s.  The caption copied in the table above belongs
to 112.65-119.72 s.  What is really said at 52.65-59.72 s is the end of caption
7 ("...With our commercial partners.") and the start of caption 8 ("We've been
working for the last year with three partners who will help us achieve the next
human mission to the Moon."); we do not know where inside the span caption 8 is
cut off, so **S5 is not scored**.  The script now has `None` for S5.

## 3. How it was run

`./.venv/Scripts/python scripts/real_video_check.py` (CPU, `torch.set_num_threads(4)`).
Each segment is cut with ffmpeg (re-encoded, libx264 crf 16, original frame
rate), then run twice through the pipeline:

- **reference** = `video_to_mouths(clip)` (defaults, exactly Auto-AVSR's recipe),
- **main+cuts** = `video_to_mouths(clip, track="main", scene_cuts=True)`,

then `load_vsr(...)`, `model.encode`, `beam_search(beam_size=40, ctc_weight=0.1)`,
`default_tokenizer().decode`.  All frames are given to the model (also the
"no face" ones, like the reference).  WER = word edit distance / caption words,
after lower-casing and removing punctuation.  Raw output: `data/real/results.json`.

**Change made because of this check:** the first cut finder compared grey
brightness histograms; on S1 it reported 2 false cuts (0.2 s, 0.4 s) during
the fade-in from black at the start of V1.  We stopped that run (before any
other segment was decoded by the model) and switched to the pixel-difference
rule now in `preprocess/scenes.py` (threshold chosen from the differences
measured on whole V2 and V3, see the scenes.py docstring).  All numbers below
come from the second, complete run.

## 4. Results (smoke test: 7 segments, 6 scorable after the S5 mistake, 1 machine)

| Seg | Mode | Frames | Face % | Cuts found (s into seg) | People used | WER (words) | Model text |
|---|---|---|---|---|---|---|---|
| S1 | reference | 279 | 98.6 | - | - | 0.000 (26) | HELLO AS NASA ADMINISTRATOR I WANTED TO TALK TO THE ENTIRE WORKFORCE ABOUT THE STATUS OF ONE OF OUR FLAGSHIP MISSIONS THE JAMES WEBB SPACE TELESCOPE |
| S1 | main+cuts | 279 | 98.6 | none | 1 | 0.000 (26) | same |
| S2 | reference | 347 | 100.0 | - | - | 0.079 (38) | AS YOU KNOW THERE HAVE BEEN DELAYS IN THE MISSION'S INTEGRATION TO TESTING AND NASA CALLED AN INDEPENDENT REVIEW BOARD FOR THE TELESCOPE THAT REVIEW BOARD'S ASSESSMENT HAS BEEN COMPLETED WE HAVE EVALUATED THE BOARD'S FINDINGS |
| S2 | main+cuts | 347 | 100.0 | none | 1 | 0.079 (38) | same |
| S3 | reference | 259 | 100.0 | - | - | 0.067 (30) | AND ULTIMATELY WE SUCCEED WE WILL GET THERE WITH WEB AND I THANK YOU ALL FOR YOUR PATIENCE AND FLEXIBILITY AS WE CARRY OUT ALL THE GREAT MISSIONS OF THIS AGENCY |
| S3 | main+cuts | 259 | 100.0 | none | 1 | 0.067 (30) | same |
| S4 | reference | 229 | 46.7 | - | - | 0.550 (20) | AND GOING BACK IN A WAY THAT IS TOTALLY DIFFERENT |
| S4 | main+cuts | 229 | 46.7 | 4.32, 4.92, 9.00 | 2 | 0.550 (20) | GOING BACK IN A WAY THAT IS TOTALLY DIFFERENT |
| S5 | reference | 176 | 100.0 | - | - | not scored | WE'VE BEEN WORKING FOR THE LAST YEAR WITH THREE PARTNERS |
| S5 | main+cuts | 176 | 99.4 | 2.92 | 2 | not scored | same |
| S6 | reference | 202 | 100.0 | - | - | 0.167 (18) | TO THANK THE COMPANIES FOR THE GREAT WORK THIS PAST YEAR WE'VE ALL HEARD A LOT |
| S6 | main+cuts | 202 | 100.0 | none | 1 | 0.167 (18) | same |
| S7 | reference | 250 | 96.8 | - | - | voice-over | AND I'LL SEE YOU IN THE NEXT VIDEO |
| S7 | main+cuts | 250 | 68.4 | 0.84, 7.88 | 3 | voice-over | same |

Pooled over the 5 scored segments (132 caption words): 19 word errors in both
modes, WER 0.144.  Without S4 (speaker off screen for half the caption):
8 errors / 112 words, WER 0.071.  (The run log's S5 WER of 0.947 compares with
the wrong caption and is meaningless.)  Time: ~0.13-0.37 s of CPU (4 threads) per frame
for the whole chain, most of it the beam search.

What the numbers say, simply:
- **Talking head (S1-S3, S6):** face found in 98.6-100% of frames, no false
  cuts, and the lip reading is very good (errors: "integration AND testing" ->
  "TO testing", "Webb" -> "WEB", "learned" -> "HEARD", missing "and we" / "I'd like").
  S1's only missing frames are the fade-in at the start.
- **S4 (title card, then speaker):** no face for the first 4.7 s (correct: only
  text over the Moon), the model reads exactly the part said while she is on
  screen ("going back in a way that is totally different").
- **S5 (astronauts, cut, speaker):** the model's text matches the real start of
  caption 8 word for word.  "main" uses one astronaut in shot 1 and the speaker
  in shot 2; the cut at 2.92 s matches the cut seen in the still frames (55.6 s).
- **The two modes give the same text on every segment.**  These clips mostly
  show one face at a time, so tracking had little to fix; it did not hurt.
- **S7 shows a real weak spot of "main" mode:** the shot change from the group
  of 4 astronauts to the saxophone player is a slow fade, so it is not found as
  a cut; both people end up in one "shot", the group astronaut wins the
  "biggest on screen" rule, and the saxophone player's 2.9 s are marked
  "no face" (68.4% vs 96.8%).  The reference mode follows whichever face is
  there, which here happens to be right.

**Possible training overlap (important):** the model was trained on LRS3, VoxCeleb2
and AVSpeech; the last two are built from YouTube videos.  NASA posts these
videos on YouTube, so some of them may be in the training data.  The near-zero
WER on S1-S3 may be partly memory, not skill.  Do not quote these numbers as
"real-world accuracy".

## 5. What the crop pictures show (looked at by eye)

`data/real/S?_<mode>_crops.png`: 16 crops per segment, evenly spaced; green
border = face found, red = "no face".
- S1-S3, S6: every crop is the speaker's mouth, centred, upright, nose tip to
  chin, steady size (S1's first crop is black: the fade-in).  S6's face is small
  in the frame but the crop is still on the mouth (a bit blurry).
- S4: first 8 crops black/red (title card), then 7 clear mouth crops of the
  speaker (the first one faded, it is in the fade-in), last one black/red
  (cut to archive film).
- S5: first 7 crops (both modes) show a helmeted astronaut's lower face, blurry,
  then the seated speaker's mouth, clear.
- S7 reference: astronaut smiling, then guitar player in profile, then the
  saxophone player's mouth on the mouthpiece, then a face looking down: all on a
  face, none very usable for lip reading (side views, instrument in mouth).
- S7 main+cuts: same, except 5.3-7.3 s shows background (cables) with red
  borders: the "no face" frames from the missed fade (above).  These frames are
  correctly marked "no face", so a caller who checks `face_present` is safe.

## 6. Limits

- Tiny sample (6 scored segments, 2 speakers, all NASA studio video, 480p).
  Only big failures would show here.
- Segments were picked as "one person visibly talking"; the hard cases for
  tracking (two people talking at once, people turning away) are covered only
  by synthetic tests, not by these clips.
- Captions are human-written subtitles and are not exact transcripts.
- Possible training-data overlap (section 4).
- Fades are not found as cuts (S7); the main-person rule is "biggest and
  longest on screen", not "the one who is talking".
