# Music expert on OpenBMAT

Made by `scripts/evaluate_openbmat.py` on 2026-12-31, checkpoint `runs/ft2/best.pt` (SHA-256 `e748ee4caf60...`).
All percentages are 0 to 100. Brackets: 95% interval, resampled by recording.

## In short

Written by hand for checkpoint `e748ee4caf60` (`runs/ft2/best.pt`). The tables below are made by the script.

**Not ready to join the main model yet.** Two things are missing:

1. **It cannot name songs.** There is no song matcher and no library of reference songs yet, so there are no
   song names, no matching confidence and no fingerprints to pass on.
2. **It hears music where people only talk.** It marks 15.2% of the time without music as music; the original
   PANNs marks 6.9%. In 341 of the 410 recordings without any music, it reported some.

What works: it finds 89.7% of the music (original: 80.2%), and 93.3% of quiet music in the background
(original: 74.4%). Overall it is a little better than the original (F1 87.6 against 85.8), but clearly
worse in talk shows (71.4 against 82.2). Until this is fixed, use its music segments only as hints to check.

### What speech does to it

- **Missed music: little.** Under speech (estimated) it still finds 90.2% of the music; the original finds 72.8%.
- **Broken-up music: a lot.** With mostly speech over it, 45% of the pieces of music come out in several
  parts, against 10% with hardly any speech. Together with the false pieces (3,102 of the 6,380 it reported),
  this is why segment precision is only 21.1%.
- **False music: the main problem.** 17.0% of the time with speech only (estimated).
- **Wrong songs:** cannot be measured without a song matcher.

## 1. Dataset

OpenBMAT: 1,647 pieces of TV audio of about one minute, from France, Germany, Spain, United Kingdom. Mono, 16 bit, 22,050 Hz. Three people labelled each piece.

## 2. Recordings evaluated

1,647 of 1,647 (27.4 hours). Failed: 0.

## 3. What the labels can and cannot tell

| Question | In OpenBMAT? | What we do |
|---|---|---|
| Is there music, from when to when? | Yes, three people | Music = at least two of them heard it |
| How loud is it next to other sounds? | Yes, six classes | Section 4, by kind of music |
| Is somebody talking? | **No** | Estimated by two models, marked "estimated" |
| Which song is it? | **No** | Not measured |

The class "music" is read as "music with no other sound", from the dataset's README. The paper with the exact definitions could not be opened when this was written. The estimate fits this reading: speech in 6% of that class, and in 96% of the background music.

## 4. Detection: is music playing?

Every 10 ms counts once.

|  | Music expert | Original PANNs |
|---|---:|---:|
| Precision | 85.6 | 92.2 |
| Recall | 89.7 | 80.2 |
| **F1** | 87.6 (86.7 to 88.5) | 85.8 (84.9 to 86.6) |
| False positive rate (% of the time without music) | 15.2 (14.1 to 16.3) | 6.9 (6.3 to 7.5) |
| IoU of the whole timeline | 78.0 | 75.1 |
| F1 only where all three people agree | 89.2 (88.4 to 90.1) | 87.5 (86.6 to 88.3) |

Difference to the original: F1 +1.9 (+1.1 to +2.6), false positive rate +8.3 (+7.4 to +9.3).

**Music found (recall), by kind of music.** The kinds are labels; the share of speech is estimated.

| Kind | Hours | With speech | Music expert | Original PANNs |
|---|---:|---:|---:|---:|
| Music, nothing else | 2.6 | 6% | 98.1 | 99.1 |
| Music louder than the rest | 1.3 | 18% | 94.2 | 97.7 |
| About equally loud | 2.3 | 72% | 88.9 | 89.0 |
| Music in the background | 5.8 | 96% | 93.3 | 74.4 |
| Very quiet background music | 1.0 | 91% | 58.6 | 29.6 |

**By type of programme.** FPR = false positive rate.

| Programme | Music expert: F1 | Music expert: recall | Music expert: FPR | Original PANNs: F1 | Original PANNs: recall | Original PANNs: FPR |
|---|---:|---:|---:|---:|---:|---:|
| Children | 93.0 | 91.9 | 13.3 | 91.1 | 87.4 | 10.4 |
| Documentary | 90.1 | 89.5 | 14.9 | 86.0 | 78.6 | 6.6 |
| Entertainment | 90.2 | 92.2 | 15.8 | 84.2 | 77.3 | 8.1 |
| Music | 97.0 | 97.3 | 7.6 | 95.2 | 93.4 | 6.6 |
| News | 84.4 | 91.9 | 13.0 | 84.2 | 80.3 | 5.2 |
| Series Films | 90.3 | 88.5 | 10.5 | 87.8 | 82.8 | 8.0 |
| Sports | 77.4 | 77.4 | 23.5 | 74.0 | 66.2 | 13.2 |
| Talk | 71.4 | 92.1 | 16.7 | 82.2 | 77.8 | 2.9 |

**Segments and their borders.**

|  | Music expert | Original PANNs |
|---|---:|---:|
| Labelled segments | 1796 | 1796 |
| Predicted segments | 6380 | 7062 |
| Segment precision (IoU 0.5 or more) | 21.1 | 14.5 |
| Segment recall | 75.0 | 56.9 |
| Segment F1 | 33.0 | 23.1 |
| Mean IoU of matched segments | 0.85 | 0.82 |
| Start: median error, minus = too early | 0.02 s | -0.34 s |
| Start: mean absolute error | 1.55 s | 2.02 s |
| Start: within 0.5 s | 60.8% | 37.9% |
| Start: within 1 s | 74.3% | 70.9% |
| End: median error, minus = too early | -0.08 s | 0.10 s |
| End: mean absolute error | 1.79 s | 1.79 s |
| End: within 0.5 s | 47.0% | 48.2% |
| End: within 1 s | 70.3% | 70.3% |

## 5. Speech over music

**Estimated.** OpenBMAT has no speech labels. "Speech" is where both models hear it, "unclear" where only one does.

| Sound | Hours | What is measured | Music expert | Original PANNs |
|---|---:|---:|---:|---:|
| music only | 2.9 | music found | 93.5 | 96.8 |
| speech + music | 9.0 | music found | 90.2 | 72.8 |
| music, speech unclear | 1.9 | music found | 81.8 | 89.8 |
| speech only | 11.9 | false positive rate | 17.0 | 5.8 |
| other audio | 0.5 | false positive rate | 4.1 | 15.2 |
| no music, speech unclear | 1.3 | false positive rate | 3.1 | 13.5 |

**What happens to each labelled piece of music (music expert).** Shortened: one piece, under 80% of it. Fragmented: two or more pieces.

| Pieces of music | Number | Found | Shortened | Fragmented | Missed | Mean share found |
|---|---:|---:|---:|---:|---:|---:|
| all | 1796 | 53.0% | 5.6% | 38.9% | 2.5% | 87.0% |
| mostly speech over it (estimated) | 1255 | 49.1% | 4.3% | 45.0% | 1.6% | 87.8% |
| some speech (estimated) | 273 | 48.0% | 6.6% | 38.8% | 6.6% | 81.3% |
| hardly any speech (estimated) | 268 | 76.5% | 10.8% | 10.1% | 2.6% | 88.8% |

## 6. False positives

|  | Music expert | Original PANNs |
|---|---:|---:|
| Time wrongly marked as music | 125 min | 56 min |
| ... where one of the three people did hear music | 11% | 18% |
| ... in segments that are false as a whole | 90% | 78% |
| Segments that are false as a whole | 3102 | 1793 |
| Recordings where nobody heard any music | 410 | 410 |
| ... of these, with a false segment | 341 | 260 |
| ... of these, with more than 5 s of it | 213 | 74 |

**What the original PANNs hears in the false alarms** (music expert; only where none of the three people heard music). How often a sound is among PANNs' five strongest answers:

| Sound | In the false alarms | In the rest of the time without music |
|---|---:|---:|
| Music | 26% | 7% |
| Outside, urban or manmade | 46% | 31% |
| Male speech, man speaking | 71% | 61% |
| Radio | 11% | 6% |
| Chopping (food) | 8% | 5% |
| Vehicle | 15% | 12% |
| Narration, monologue | 46% | 44% |
| Car | 5% | 3% |
| Speech | 99% | 97% |
| Inside, public space | 4% | 2% |
| Hubbub, speech noise, speech babble | 2% | 0% |
| Run | 3% | 2% |

False song matches: not measured, because there is no song matcher.

## 7. Song identification

**Not measured. No accuracy is given, for two reasons:**

- OpenBMAT has no song names or reference tracks.
- The music expert has no song matcher yet: no fingerprinting code and no library of reference songs exist in the repository (block 3 in README.md is planned, not built).

## 8. Failure cases

Where the music expert goes wrong, by type of programme. Recordings are not named here, because access to OpenBMAT is restricted.

| Programme | Recordings | Wrongly marked as music | False segments | Longest one | Music missed | Pieces missed completely | Longest one |
|---|---:|---:|---:|---:|---:|---:|---:|
| Children | 73 | 2.9 min | 68 | 8.6 s | 4.1 min | 0 | - |
| Documentary | 234 | 13.4 min | 356 | 12.5 s | 15.1 min | 3 | 3.0 s |
| Entertainment | 224 | 15.4 min | 422 | 11.8 s | 9.8 min | 3 | 20.6 s |
| Music | 181 | 4.2 min | 106 | 8.5 s | 3.4 min | 1 | 0.7 s |
| News | 235 | 20.3 min | 529 | 19.8 s | 6.4 min | 4 | 2.7 s |
| Series Films | 229 | 10.1 min | 269 | 8.6 s | 15.3 min | 4 | 3.5 s |
| Sports | 234 | 26.9 min | 542 | 31.4 s | 26.9 min | 28 | 60.0 s |
| Talk | 237 | 31.5 min | 810 | 45.6 s | 3.8 min | 2 | 2.0 s |

## 9. Recommendations

**What we know about the false alarms**

- **They were invisible in our own tests:** 0.2% on our test clips with speech only, but 17.0% on real TV. Our clips use
  audiobooks, read calmly in English. TV has other languages, conversation, rooms, crowds and studio sound.
- **Sound above 8 kHz is not the cause.** None of our training audio has any, so we suspected it. But with
  everything above 8 kHz removed from 240 recordings, false alarms only went from 16.2% to 15.9%.
- **The labels explain little:** in only 11% of the wrongly marked time did one of the three people hear music.
- **A higher threshold alone will not fix it:** for 28% of the time in false segments, the average probability is over 0.8.
- **It differs by country:** 25.0% in the Spanish recordings, 11.4 to 15.7% in the others. We do not know why.
- The most likely cause is therefore the kind of speech in training. That is not proven yet.

**What to do, in this order**

1. **Build a validation set that is like real TV:** conversation, several languages, rooms and crowds, with and
   without music. Without it, the next model can fail in the same unseen way. OpenBMAT must not be used for this.
2. **Train again with such speech without music.** Accept the new model only if its false alarms on that new set are
   no higher than those of the original.
3. **Join short gaps and drop short sounds.** 75% of the gaps inside music are under 2 s, and 53% of the false
   time is in pieces under 3 s. Choose both times on the new validation set, not on OpenBMAT.
4. **Add stadium and crowd recordings with music.** Sports programmes hold 32% of all missed music, and 28 of the 45
   pieces that were missed completely.
5. **Build the song matcher (block 3)** with its reference library. Test it on our own mixes of known songs
   with speech, and count false matches on speech only. OpenBMAT cannot test it: it does not name its songs.
