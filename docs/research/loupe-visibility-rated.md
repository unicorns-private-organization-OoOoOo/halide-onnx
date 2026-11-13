# Does anything visibly change? ColorVideoVDP on every rated pair

ColorVideoVDP 0.5.7 (`cvvdp`, default metric), assumed 55-inch 1000-nit PQ display at 2 m, dim room;
full clips, both renders as delivered. 168 pairs: all 53 v5 A/B pairs plus every within-shot
candidate pair of brightness1-3. JOD 10 = identical; >= 9.8 practically invisible.
Identity control: the same v5 mkv (calib2/pair04 A) against itself scores JOD 10.0, so the
"mean color value < 1" warnings (dark frames) do not indicate a photometry/range regression.
Data: `cmake-build-director/cvvdp-rated/{pairs,results,summary}.json`;
tools: `cmake-build-director/cvvdp-rated/run.py`, `tools/state_aware/loupe_visibility_rated.py`.

| Set | Label | >= 9.8 | 9.5-9.8 | < 9.5 |
|---|---|---|---|---|
| v5 A/B | hard pick | 9 | 17 | 3 |
| v5 A/B | tie / weak | 11 | 9 | 4 |
| brightness1 | verdicts differ | 2 | 12 | 16 |
| brightness1 | verdicts same | 5 | 2 | 8 |
| brightness2 | verdicts differ | 3 | 5 | 10 |
| brightness2 | verdicts same | 2 | 5 | 1 |
| brightness3 | verdicts differ | 9 | 6 | 5 |
| brightness3 | verdicts same | 6 | 2 | 2 |

Median JOD: v5 9.75 (range 8.83-9.98), brightness1 9.47, brightness2 9.66, brightness3 9.80.

## Reading

- **The v5 A/B corpus is mostly near-invisible differences.** Only 3 of 29 hard picks are clearly
  visible (< 9.5); 9 hard picks sit at >= 9.8. Every v5 preference model was trained and scored
  mainly on pairs the metric predicts a viewer can barely or not tell apart, which fits their
  at-chance results better than "the models are too simple".
- **Brightness usability differences are mostly visible** (brightness1: 16 of 30 differing pairs
  < 9.5), so those labels carry real perceptual contrast, but they are setting-confounded
  (see `loupe-joint-protocol.md`).
- **brightness3 contradicts the metric:** 9 pairs with different verdicts score >= 9.8. Global
  exposure changes are where standard ColorVideoVDP is known to be weak (Chen et al. 2026 use a
  tone-mapping variant), so for brightness the metric under-reports; "invisible" there is not proof
  of no difference.

## Implications

- Use JOD as a gate for *local* defects (colour, detail, banding) and for choosing which pairs to
  rate; not as a brightness-level judge.
- Future A/B rounds should only include pairs below ~9.6 JOD; v5-style near-identical pairs mostly
  add label noise.
- A pair-level tie/sensitivity analysis (pairs >= 9.8 treated as ties) is part of the joint run.
