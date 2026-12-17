# Predictions, written before the scored run (17 December 2026)

A robot walks the same loop round a simulated room with a depth camera. While it looks elsewhere, someone moves things or
takes them away. We ask it every 5 seconds where each object is. Five ways of remembering are compared on the same frames:

| name | rule |
|---|---|
| now only | answers only for objects detected in the current frame |
| last seen | keeps the last place it saw each object, for ever |
| forget after 30 s | same, but drops a memory not refreshed for 30 s |
| not detected | drops a memory when its place is in view and the object isn't detected for 24 looks in a row (6 s) |
| seen through | drops a memory when the depth camera sees past the place where the object should be, 3 looks in a row |

Each answer is right, wrong (names a table where the object isn't) or "don't know". Saying "don't know" about an object that
has left the room counts as right. 40 episodes per setting (seeds 0-39); intervals resample episodes.

**What was already known.** The patience (24 and 3 looks) and the 3 cm depth margin were picked on ten other episodes
(seeds 1000-1009, `tune.py`), each rule getting its own best value. There, "seen through" was only about 1 point more often
right than "not detected" (87.0 against 86.0). A first version used a 10 cm margin and the same short patience for both;
the margin was too wide for flat objects and the shared patience was unfair to "not detected". Both were fixed before this file.

Predictions for the scored run:

1. "Last seen" gives the most wrong answers of the five in every setting.
2. When the detector misses 30% in 2-second runs, "seen through" is right more often than "not detected", by 0 to 3 points.
3. In that setting "seen through" gives at least a third fewer wrong answers than "last seen".
4. "Seen through" wrongly reports an object as gone less often than "not detected" in all three settings without pose error.
5. At a pose error of 5 cm and 1.5 degrees, "seen through" loses its advantage: it is right less often than "not detected".
