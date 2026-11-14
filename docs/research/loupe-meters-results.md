# Loupe damage meters: results

Protocol: `loupe-meters-protocol.md` (Amendment 1). 92 definite-rated renders, 30 shots, 11 titles.
Tool: `tools/state_aware/loupe_meters.py`; data `cmake-build-director/loupe-meters/`. One detail-off
(order `V`) baseline per render; halo/CAMBI/visibility measured against it. Preflight passed all four
checks. Class counts match the frozen split: 44 usable, 44 too dim, 3 overshoot, 1 undetermined.

## 1. False alarms on the 44 usable renders (pass = 95% CI upper <= 10%)

| meter | fraction flagged | 95% CI | verdict |
|---|---|---|---|
| new_clipping | 0.045 | [0.000, 0.109] | fail (upper just over 10%) |
| shadow_crush | 0.000 | [0.000, 0.000] | pass |
| skin_hue_drift | 0.091 | [0.000, 0.205] | fail |
| skin_chroma_excess | 0.000 | [0.000, 0.000] | pass |

shadow_crush and skin_chroma_excess never false-alarm, but they also never fire on any case study
(below): clean yet silent. skin_hue_drift fires on all three v10 candidates including the two usable
ones, so it is not specific to the complained-about render. new_clipping's point estimate is low
(4.5%) but the title-bootstrap upper bound exceeds 10%.

## 2. Does a measured strength explain "too dim"? (88 renders; pass = AL-A CI below 0)

Setting-only (A) vs setting + three strength columns (AL): p99.9 luminance in stops over 203 nit,
fraction of pixels over 203 nit, frame-average / (203 x mean source luminance). Title-held-out,
same lambdas/bootstrap as the joint protocol.

| comparison | mean log-loss diff | 95% CI |
|---|---|---|
| AL - A | -0.044 | [-0.064, -0.024] |
| L - A (strength only) | +0.236 | [+0.133, +0.325] |

**Pass.** Adding measured strength to the setting significantly improves usable-vs-too-dim
prediction; strength alone is worse than the setting. The setting sets the baseline and the measured
output refines which shots fall short. Per the protocol decision rule, the scene-director can use a
measured "bright enough" target rather than the setting alone for back-off. The gain is modest
(-0.044) and estimated on 11 titles.

## 3. Unthresholded meters on usable renders (reported, not gated)

| meter | median | p90 | max | n |
|---|---|---|---|---|
| halo (PQ codes over baseline) | 7.36 | 10.46 | 14.93 | 43 |
| banding (CAMBI render-baseline) | 0.243 | 1.230 | 2.363 | 44 |
| pumping (max in-shot log-ratio step) | 0.007 | 0.079 | 0.274 | 44 |

The `visible` scope is vacuous and is not reported as a separate result: the gate is `region_p99 > 0`,
which holds for any render that differs from its detail-off baseline at all, so it equals `all` (same
n and values). That is not a perceptual visibility threshold. A meaningful gate would need a real
bound (e.g. JOD < 9.6 or a region_max cutoff from the visibility work); the protocol freezes no
threshold here, so defining one is deferred to a future protocol.

## 4. Case studies (not statistics)

| render | class | fired | halo | banding | region p99 |
|---|---|---|---|---|---|
| brightness1/b06/c02 | overshoot | none | 4.04 | 0.824 | 0.214 |
| brightness3/w01/c03 | overshoot | new_clipping | 8.30 | 0.008 | 0.322 |
| brightness3/w11/c01 | overshoot | none | 6.24 | 0.037 | 0.303 |
| brightness2/v09/c02 | undetermined | none | 8.93 | 0.824 | 0.184 |
| brightness2/v10/c01 | too dim | skin_hue_drift | 0.90 | 0.081 | 0.276 |
| brightness2/v10/c02 | usable | skin_hue_drift | 1.01 | 0.912 | 0.306 |
| brightness2/v10/c03 | usable | skin_hue_drift | 0.95 | 0.742 | 0.349 |

Silent on every case: shadow_crush, skin_chroma_excess. Two of the three overshoot rejects fire no
damage rule at all, consistent with the rejects being brightness-suitability calls rather than
damage. v10's skin rule fires on usable and rejected candidates alike.

## Decision (per protocol)

- **Strength passes analysis 2** -> a measured "bright enough" target is supported for the
  scene-director's back-off, on top of the setting prior. This is the actionable result.
- **No damage meter passes analysis 1 as a hard gate.** shadow_crush and skin_chroma_excess are clean
  but silent; new_clipping and skin_hue_drift false-alarm above the 10% bound. None is validated as a
  hard constraint by these ratings (which carry only 3 overshoot rejects and 2 issue notes).
- Halo, banding, pumping stay reported, not gated. Validating a damage meter still needs labelled
  damage (synthetic or a visible-pair rating round), a separate protocol.

## Caveats

- 11 titles, 3 overshoot rejects: the damage-meter false-alarm CIs are wide and the case studies are
  illustrative, not powered tests.
- The strength gain, while significant, is small and title-held-out on the same 11 titles; it has not
  been tested on new titles.
- skin-LOOK was off for all rated renders; these meters describe that pipeline.
