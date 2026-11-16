# Retest 1 (2026-11-07)

Pre-registration: `G:/state-aware/retest1/key/preregistration.json`, written before rendering and rating. Ratings: `G:/state-aware/retest1/slider.jsonl` (separate from training data). Rater notes: `G:/state-aware/retest1/notes.txt`.

## Session

- 22 shots, shuffled under neutral IDs.
  - 10 repeats drawn at random from the 20 slider1 shots.
  - 12 new shots from six never-rated films (Blade Runner 2049, Inside Out 2, The Batman, Top Gun: Maverick, Wonka, Spider-Man: Into the Spider-Verse), two random shots each.
- Seven `LOOK` levels from 1.0 to 1.6. Detail fixed at multiplier 1.0, same renderer as slider1.
  - Re-rendering slider01 with the current binary gave byte-identical files.
- Task per shot: pick a favourite level, then mark broken levels with reasons.

## Repeatability (pre-registered metric)

Metric: mean |retest pick − slider1 pick| over the repeat shots. Each pick is the `chosen_level` of the single accepted record for that shot. Marks do not enter this metric; each pick was fixed before marking began.

| Repeats included | n | Mean change | Pre-registered reading |
|---|---:|---:|---|
| All, as pre-registered | 10 | 0.090 | ≥ 0.08: exact per-shot picks not learnable |
| Excluding the one repeat the rater recognised (s15 = slider03) | 9 | 0.067 | 0.05–0.08: inconclusive |

The pre-registration had no exclusion rule. The rater reported after the session that s15 was recognised, so both rows are reported and neither is preferred. Conclusion: about ten repeats cannot establish whether exact per-shot picks are stable.

Other observations:
- Picks averaged 0.05 higher than in slider1.
- 8 of the 12 new shots were picked at 1.3.

## Marks: not usable as level labels

The task defined a marked level as broken and an unmarked level as acceptable. In 7 of the 8 marked shots, the mark is on the picked level. The rater used marks as notes about the shot, not as level rejections. Unmarked levels are therefore not evidence of acceptability, and the marks are **not** used to validate Loupe.

Clarified meanings:
- White tint means whites shift colour.
- Colour means over-saturated.

One attribution is unresolved: the rater recalls marking "other" on s15, but the log has "blacks" on s15 and "other" on s06.

The rater reported that flicker, blocks and over-detail did not occur. This session fixed the detail multiplier, so those failures were not exercised.

## What the slider measured

See the archived [director-definitions.md](../archive/research/director-definitions.md) §4. Across all 154 renders, `LOOK` changed saturation only; luminance did not move. Both slider sessions therefore measured **colour preference**. Highlight headroom is controlled by `AMP_MAX` and the per-frame budget, which no rating session has varied.

## Changes for the next session

- Repeats should be drawn from shots not seen recently. Any repeat the rater recognises is excluded, under a rule written before rating.
- Marking will be split into two inputs:
  - "issues at my pick", with too much / not enough;
  - "levels I'd reject", where nothing counts as acceptable unless it was viewed.
- If the question is HDR strength, the session must vary `AMP_MAX` and/or the budget, not `LOOK`.
