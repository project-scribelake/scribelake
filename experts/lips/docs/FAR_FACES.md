# Far (small) faces: where face finding breaks, and the opt-in fix

Worker G, 2026-12-29. Scope: the DISTANCE limit, face-finding step only.
Nothing here changes the default: `detector="reference"` is still the exact
Auto-AVSR rule, and the parity tests still pass.

## 1. What the original does

- `data/reference/auto_avsr/preparation/detectors/mediapipe/detector.py`
  (commit 182b628):
  - lines 14-15: builds two MediaPipe Face Detection (BlazeFace) models, both
    with `min_detection_confidence=0.5`. One is `model_selection=0` (short
    range, about 2 m) and one is `model_selection=1` (full range, about 5 m).
  - lines 17-21: it runs the FULL-range model on every frame first. It tries
    the short-range model only if NO frame had a face.
  - lines 40-49: landmarks are MediaPipe's 4 key points (eyes, nose tip, mouth
    centre), cut to whole pixels with `int()`.
- The original also ships a RetinaFace option
  (`preparation/detectors/retinaface/detector.py` lines 9-22). It uses the
  `ibug.face_detection` RetinaFace (resnet50, threshold 0.8) plus the
  `ibug.face_alignment` FAN landmarks, and defaults to `device="cuda:0"`.
  We did not test it: it needs the extra ibug packages and their model files,
  and it is meant for a GPU.
- Our `preprocess/face.py` already copies the full-range-first rule. So the
  idea "switch to the full-range model" is already the default.

## 2. Test setup

- **Data:**
  - GRID s14: 10 clips, every 5th frame, so n = 150 frames. Frames are
    720x576, and the clean mouth is about 75-82 px wide.
  - NASA real-video segments S1, S2, S3, S6: every 10th frame, so n = 237
    frames. S1-S3 are 1280-wide with a mouth of about 46 px; S6 is 854x480
    with a mouth of about 32 px.
- **Distance damage:** shrink the whole frame with INTER_AREA and paste it in
  the centre of a canvas the original size, filled with the mean colour. The
  face is then small inside a normal-size frame, as with a far camera.
  - Targets for mouth width: 40 / 25 / 15 / 10 px. A level is skipped if the
    clean mouth is already smaller than the target.
  - **Mouth width is an estimate:** 0.8 x the eye-to-eye distance, because
    MediaPipe face detection gives no mouth corners.
- **Measures:**
  - Face found: the share of frames with a face.
  - Point error: the median over frames of the mean distance of the 4 points
    from the clean points (scaled and shifted the same way). It is given as a
    % of the eye distance at that size.
  - The reference here is the clean MediaPipe output, not a human label.
- **Scripts:** these are scratch scripts, not in the repo:
  `C:\Users\hrith\AppData\Local\Temp\claude\s\900983899693\scratchpad\lips\far\far_faces.py`
  and `far_small.py`.

## 3. Results

Each cell is "face found % / point error % of eye distance".

**GRID s14, n = 150 frames per level**

| detector | clean | 40 px | 25 px | 15 px | 10 px |
|---|---|---|---|---|---|
| default (full range, conf 0.5) | 100 / 0.0 | 100 / 5.4 | 100 / 8.1 | **76.0 / 21.0** | **0.0 / -** |
| short range | 100 / 4.2 | 100 / 8.7 | 91.3 / 47.7 | 0.0 | 0.0 |
| full range, conf 0.2 | identical to default | | | | |
| full range, conf 0.1 | identical to default | | | | |
| whole frame upscaled 2x | 100 / 0.5 | 100 / 5.6 | 100 / 8.0 | 71.3 / 19.5 | 0.0 |
| whole frame upscaled 4x | 100 / 0.7 | 100 / 5.9 | 100 / 7.9 | 70.0 / 18.3 | 0.0 |
| crop-and-redetect around the last face | 100 / 2.1 | 100 / 3.4 | 100 / 3.4 | 78.7 / 4.0 | 0.0 |
| **small_faces (ours, opt-in)** | 100 / 0.8* | 100 / 5.0* | 100 / **4.9** | **100 / 6.2** | **100 / 8.2** |

**NASA S1, S2, S3, S6, n = 237 frames (212 at 40 px, because S6 is smaller than 40 px)**

| detector | clean | 40 px | 25 px | 15 px | 10 px |
|---|---|---|---|---|---|
| default | 100 / 0.0 | 100 / 7.5 | 100 / 9.5 | 100 / **34.2** | **20.7 / 41.5** |
| short range | 100 / 10.4 | 100 / 10.0 | 2.5 / 69.8 | 1.3 | 0.0 |
| conf 0.2 / conf 0.1 | identical to default | | | | |
| whole frame upscaled 2x | 100 / 1.1 | 100 / 7.5 | 100 / 8.8 | 100 / 37.1 | 29.5 / 38.0 |
| whole frame upscaled 4x | 100 / 1.6 | 100 / 7.3 | 100 / 9.0 | 100 / 39.3 | 30.8 / 33.7 |
| crop-and-redetect around the last face | 100 / 7.7 | 100 / 7.7 | 100 / 7.1 | 100 / 7.4 | 91.1 / 6.7 |
| **small_faces (ours, opt-in)** | 100 / 1.3* | 100 / 7.9* | 100 / 9.3 | 100 / **11.4** | **98.3 / 10.9** |

\* The small_faces rows come from a second run that rounds points to whole
pixels, like the pipeline does. In that run the plain default measured
0.8 / 5.0 / 8.7 / 21.4 / - on GRID and 1.3 / 7.9 / 10.2 / 35.0 / 41.4 on
NASA. small_faces equals the default exactly wherever the face is big enough
(see 4).

**What this means**
- **The detector breaks at a mouth of about 15 px.** GRID loses 24% of the
  faces at 15 px and all of them at 10 px. NASA keeps the face at 15 px, but
  the points move by about a third of the eye distance, so the mouth crop
  would be badly off. At 10 px only 20.7% of faces are found.
- **Lowering the confidence does nothing.** The numbers are identical, so the
  limit is not the threshold.
- **Upscaling the whole frame does nothing useful.** MediaPipe shrinks the
  whole frame to its 192x192 network input anyway, so a far face stays a few
  pixels on the network input.
- **The short-range model is worse at every distance.**
- **What works is a crop in which the face is big.** small_faces finds 100%
  of GRID and 98.3% of NASA faces at 10 px, with points within about 8-11% of
  the eye distance.
- **Speed (mean ms per frame, CPU):**

  | | clean | 25 px | 15 px | 10 px |
  |---|---|---|---|---|
  | default | 18-20 | 18-20 | 18-20 | 18-20 |
  | small_faces | 25 | 46 | 54 | 86 |

  The extra cost is paid only when faces are small.

## 4. The opt-in option

- `video_to_mouths(path, detector="small_faces")`.
- `LipsExpert.read(video, detector="small_faces")`.
- On the command line: `--detector small_faces`.
- The class is `preprocess.face.SmallFaceDetector`.

**What it does on each frame:**
1. Run the normal full-range model on the whole frame. If the face is at
   least 24 px wide on the 192-px network input, use it as is: the biggest
   face, not the reference's last-face pick.
2. Otherwise, crop a square 3x the face size around the small face just
   found, or around the face from an earlier frame. Enlarge the crop to
   256 px and detect again.
3. If there is still no face, search overlapping tiles (side = one third of
   the short frame side, half overlap). This happens at most once every 5
   frames while the face is lost. The memory of the last face is dropped
   after 25 lost frames.

**When it differs from the reference:**
- Only when the face is small on the network input. On our clean frames:
  - GRID: identical in every frame;
  - NASA S1-S3: identical;
  - NASA S6 (854x480, face about 22 px on the network input): 21 of 25
    frames differ, because they go through the crop step.

  Overall 367 of 388 clean frames were identical.
- It has no short-range fallback.
- **New info field (all modes, changes nothing):** `MouthTrack.eye_dist_px`
  is the eye-to-eye distance in source pixels per frame. It measures
  distance, and the mouth is roughly 0.8x this. It is meant for the distance
  boundary and for a later size-aware model.

## 5. Important: finding the face is NOT enough

End-to-end check on 3 GRID clips shrunk to a 15 / 10 px mouth, greedy
decoding. The truth is "bin blue at k five please" and similar.

| clip | mouth | reference detector | small_faces |
|---|---|---|---|
| bbak5p | 15 px | face 100%: "my phone had died five please" | face 100%: "people who are getting involved please" |
| bbak5p | 10 px | **no face** | face 100%: "remember where it came from" |
| bbad9n | 10 px | no face | face 100%: "but the rest is on and down" |
| bbaq8s | 10 px | no face | face 100%: "something progressed in you might soon" |

- **At 10-15 px the lip model itself reads nonsense, even with good points.**
  The 88x88 crop is made from about 10-15 real mouth pixels.
- With small_faces, a "no face" span therefore turns into **confident wrong
  text**. That is worse for an audit than an honest "no face".
- So small_faces is only safe together with a **distance-aware confidence**.
  The cross-modal model or the records should distrust lips when
  `eye_dist_px` is small. The boundary on this tiny sample is a mouth of
  about 15-25 px; worker A's stress test measures it properly.
- small_faces is still useful: tracking a far face keeps the timeline whole,
  so a speaker who walks closer is picked up without a gap, and it gives the
  size signal.

## 6. Limits

- **The sample is tiny:** 1 GRID speaker and 4 NASA segments. The distance is
  simulated by shrinking, while a real far camera adds blur, noise and
  compression. Mouth width is estimated from the eye distance.
- **The point error is measured against clean MediaPipe points,** not against
  human labels.
- **Licences and files:** MediaPipe is Apache-2.0, and its face-detection
  models ship inside the pip package (mediapipe 0.10.21). No new model files
  were downloaded. RetinaFace / FAN (ibug) were not installed or tested.
