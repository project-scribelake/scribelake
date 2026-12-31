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
