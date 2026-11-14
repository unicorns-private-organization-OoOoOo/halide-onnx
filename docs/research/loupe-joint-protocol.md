# Loupe joint model: frozen protocol (written before extraction or fitting)

Question: with every existing human judgment pooled under one utility, does any feature model beat
knowing the rendered setting, and would more labels help? Research analysis only; no shipped
behaviour, default or converter output changes. One reviewer throughout.

## Data (existing ratings only, no new review)

- v5 A/B: 53 resolved pairs, soft targets as recorded (`loupe-pixels-v5/manifest.json`).
- v5 sliders: 20 seven-level top-choice decisions (4 censored endpoints kept as top-choice).
- brightness1: 19 strict preferences (ties excluded) + usability verdicts.
- brightness2, brightness3: usability verdicts.
- Usable/reject are definite; uncertain/skipped are excluded from the likelihood and reported.

## Features (one extractor for every render)

`loupe.extract_pair` (17 source-relative features) on 12 frames (0, 12, ..., 132), 640 px wide,
against the pinned original-SDR decode of the same window. Per render: per-feature mean over
frames and max over frames (34 columns), standardized on training folds only. This replaces the
3-frame v5 sampling (b06's difference lies at frames 99-143). Masks: existing `loupe.regions`
(YuNet box, unchanged), so features are comparable to v5; the skin-LOOK mask mismatch is noted, not
corrected, in this run.

## Arm (setting) definition

Arm = the render's control tuple (look, budget factor, AMP_MAX, order, v4 fixes) as recorded in the
render key; renders without a recorded tuple share a "v5-default" arm. Arm offsets are free
parameters fitted on training titles (unseen arm in a held-out title -> offset 0).

## Joint likelihood (one utility u_r per render)

- A/B pairs: Bradley-Terry with soft targets.
- Sliders: Plackett-Luce top choice over the shot's levels.
- Usability: logistic on u_r - tau_e, one threshold tau_e per experiment (b1, b2, b3).
- Decision weights: each title contributes equal total weight per label type.

## Models compared

| ID | Utility |
|---|---|
| C | constant (tau only; pairs 0.5; sliders uniform) |
| A | arm offsets only |
| AL | arm + linear features |
| AQ | arm + linear + squared features |
| AI | arm + linear + pairwise interactions, low-rank (rank 2) |
| L | linear features, no arm |

L2 penalty chosen from {0.1, 1, 10} by inner leave-one-title-out on training titles only.

## Evaluation

Outer leave-one-title-out over the union of titles. Metric: per held-out title, mean log-loss over
its decisions; report title-macro log-loss per label type and overall. Primary comparison:
**AL vs A** (does any feature beat knowing the arm). Secondary: AQ, AI vs AL; L vs A.
Paired title bootstrap (10,000 resamples, seed 202611131) 95% CI on the macro difference.
"Feature model adds value" only if the AL-A (or AQ/AI-A) CI lies entirely below 0. A shown
alone as C-beater is not a critic result.

## Learning curve

Within each outer fold, subsample training decisions at fractions {0.25, 0.5, 0.75, 1.0}
(stratified by label type, 30 random repeats per fraction, seed 202611132), refit AL with the fold's
selected penalty, score the held-out title. Report mean and paired-bootstrap 90% CI of the held-out
macro log-loss per fraction. **"Still rising"** = the 0.75 -> 1.0 improvement CI excludes 0;
**"flat"** = that CI includes 0 and its upper bound is < 0.01 nats; otherwise **"undetermined"**.
Fractions below 0.5 are reported but not used for the verdict (too few decisions).

## Visibility (ColorVideoVDP, separate input, not a model feature)

`cmake-build-director/cvvdp-rated/`: JOD for every rated A/B pair and every within-shot brightness
pair (168), 55-inch 1000-nit display at 2 m. Reported: label agreement vs JOD bands
(>= 9.8 practically invisible, 9.5-9.8, < 9.5). Sensitivity re-run: pairs >= 9.8 treated as ties.

## Run discipline

Extraction and fitting run once each after this file is committed; results go to
`cmake-build-director/loupe-joint/`. No re-selection after seeing held-out results.

## Amendment 1 (before any real fit; only random-feature smoke tests seen)

- The 4 calib5 attention-check (credit) pairs are excluded, matching the v5 convention: 49 v5 pairs.
- Penalty: objective = (weighted NLL + lambda * ||w||^2) / total decision weight. Grid widened to
  {1, 10, 100, 1000, 10000}; the original grid with a per-decision-count penalty left random
  features 4-8x worse than the constant on held-out titles (under-regularised, not a signal test).
- Primary comparison is restricted to **arm-informative** decisions: usability verdicts plus pairs
  and sliders whose candidates have different arms (identical-arm pairs cancel the offset, where A
  degenerates to C). "Feature model adds value" = an arm-informative AL/AQ/AI - A 95% CI below 0.
  All-decision comparisons are still reported. Count: 169 of 180 decisions; 18 of 19 arms occur in
  2 or more titles.
- Title groups checked: no source file maps to two groups; trailer and film of one title share a
  group; brightness films do not overlap v5.
- Per-title overall = mean NLL over that title's decisions (as written above; code corrected).

## Amendment 2 (before any real fit)

- Learning-curve "flat" now requires the 0.75 -> 1.0 CI to include 0 and its upper bound < 0.01
  (as written above; code corrected). Per-fraction 90% CIs are emitted.
- JOD-tie sensitivity implemented: all 68 pair decisions have a JOD; the 17 at >= 9.8 become ties
  and A/AL are refit with each fold's already-selected lambda (no re-selection).

## Amendment 3 (implementation fix after the first run; results were seen)

- `arm()` silently dropped `order`, although the arm above includes it. The 10 v4review2 pairs
  (D>J>V vs D>J>F at equal look/emult) therefore had equal arms and fell out of the primary metric.
  Fixed: `order` is part of the arm (default D>J>V, the v5/brightness render order). No model, lambda
  grid, metric or gate changed. "v4 fixes" has no separate recorded field; it is implied by order.
- The full analysis is rerun once; the first run is kept as `loupe-joint/run1-order-bug/` and its
  numbers are reported alongside, so the result cannot be selected.
- `analyze` relabels arms from the inventory at load (features.json stored extraction-time arms).
  Check before the rerun: 21 arms (two D>J>F), 179/180 decisions arm-informative.
- Provenance: the stopped run's wrapper launched a stale-arm `--shards 1` pass that overwrote 6 folds
  (arrival, dune_2021, hereditary, matrix_1999, severance_s01, the_batman_2022) during the corrected
  run. All 35 fold files were checked against shard logs; the 6 were quarantined in
  `loupe-joint/contaminated/` and refit with relabelled arms (logs `redo*.out`). After the refit, all
  35 folds match their logs.
