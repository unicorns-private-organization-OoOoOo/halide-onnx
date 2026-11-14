# Loupe damage meters: frozen protocol (written before any render or measurement)

Question: after the four open lint fixes, which Loupe meters are trustworthy enough to label
renders for a scene-director model? Research only; no new ratings, no converter, default or shipped
behaviour change. One reviewer throughout. Follows `loupe-lint-v1.md`, `loupe-lint-v2.md`.

## What the existing ratings can and cannot test (label-only count, made before freezing)

Definite usability verdicts in brightness1-3: 92 renders, 30 shots, 11 titles; 44 usable, 48 reject.
A reject is classed by the other candidates of the same shot, where setting a is dimmer than b when
budget factor and AMP_MAX are both <= and not both equal:

| class | rule | renders | titles |
|---|---|---|---|
| too dim | a brighter candidate of the shot is usable | 44 | 11 |
| overshoot | a dimmer candidate of the shot is usable | 3 | 3 |
| undetermined | neither | 1 | 1 |

Issue notes attached to those verdicts: 2 (one skin, one "too dim"). Lint v2 adds one corroborated
defect (v10 skin).

Consequence, fixed here so it cannot be reinterpreted later: these ratings cannot statistically
validate a damage meter (3 overshoot rejects, 3 notes). They can test false alarms on usable renders
and whether a strength meter explains "too dim". A damage meter can end this protocol as
"not contradicted", never as "validated by human judgment".

## Renders (the only new media)

- One detail-off baseline per definite-rated render: the same source window, crop, budget factor,
  AMP_MAX, LOOK and display peak, order `V` (formation only), as in `loupe-v10-hue-attribution.md`.
  Renders sharing one file share one baseline.
- Serial G: reads, BelowNormal priority, outputs on C: under `cmake-build-director/loupe-meters/`,
  baselines deleted after measurement.
- Source, render and baseline frames come from one decode each, aligned by frame index (lint v1's
  separate-seek misalignment is not repeated).

## Meters

| meter | definition | reference | threshold |
|---|---|---|---|
| new_clipping | `loupe_lint.py` rule, unchanged | source at 203 nit | frozen: 0.1% |
| shadow_crush | `loupe_lint.py` rule, unchanged | source at 203 nit | frozen: 5% |
| skin_hue_drift | lint v2 face-gated rule, unchanged | source at 203 nit | frozen: 8 deg block / 5 deg whole |
| skin_chroma_excess | lint v2 face-gated rule, unchanged | source at 203 nit | frozen: 1.45 |
| halo | `metrics.py` halo overshoot p99 (PQ codes) | detail-off baseline | none; reported |
| banding | libvmaf CAMBI, render minus baseline | detail-off baseline | none; reported |
| pumping | max render/source log mean-ratio step inside one shot | source | none; reported |
| strength | p99.9 luminance in stops over 203 nit; fraction of pixels over 203 nit; frame-average luminance / (203 x mean source luminance) | source | none; tested below |

- Pumping uses the native cut detector (`cut_probe`) on the source; frame steps where the source
  frame mean itself changes by more than 5% are excluded (subtitle / entering-object guard).
- Visibility gate for halo, banding and pumping: the ColorVideoVDP region map of render against
  baseline (`loupe_regionmap.py`, 55-inch 1000-nit PQ display at 2 m). The meter value is reported
  with the region-map p99 and max; no flag is declared in this protocol for unthresholded meters.
- The contour count stays dropped (lint v2).

## Preflight (stop and amend before measuring if any fails)

1. CAMBI accepts the 10-bit PQ renders with a PQ transfer setting; identical inputs give difference 0.
2. One shot: baseline against itself gives halo 0 and region map 0.
3. Frame alignment: source/render mean-luminance correlation over frames >= 0.98 on every clip.
4. `cut_probe` cut counts are recorded for all 30 shots before any pumping value is computed.

## Analysis (aggregates only)

1. **False alarms (thresholded meters):** fraction of the 44 usable renders flagged, per meter, with
   a title-bootstrap 95% CI. Pass: upper bound <= 10%.
2. **Strength explains "too dim":** usable versus too-dim renders (88), title-held-out logistic,
   setting-only against setting + the three strength columns, as A versus AL in
   `loupe-joint-protocol.md` (same lambdas, same bootstrap). Pass: 95% CI of the log-loss difference
   entirely below 0. Also reported: strength-only against setting-only.
3. **Unthresholded meters:** distribution on usable renders (median, p90, max) and the same values
   with the visibility gate applied. No threshold is chosen from these in this protocol.
4. **Case studies, not statistics:** the 3 overshoot rejects, the undetermined reject, the 2 noted
   renders and v10 are listed with every meter value. A meter that is silent on all of them is
   reported as such.

## Decision rules

- Thresholded meter passes 1 -> usable as a hard constraint for critic-labelled grids.
- Strength passes 2 -> the scene-director gets a measured "bright enough" target instead of a setting.
- Strength fails 2 -> the setting prior stands; no strength target is claimed.
- Halo, banding, pumping -> remain "reported, not gated" until labelled examples exist; getting
  those needs either synthetic damage or a rating round restricted to visible pairs, each a separate
  protocol.
- No threshold, meter definition or class rule changes after results are seen without a dated
  amendment that states what was seen.
