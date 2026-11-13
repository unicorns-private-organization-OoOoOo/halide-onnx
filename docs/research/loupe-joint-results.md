# Loupe joint model: results (frozen protocol + Amendments 1-3)

Data: 180 decisions (68 pairs, 20 sliders, 92 usability), 35 leave-one-title-out folds, 354 renders,
12 frames each. Per-title NLL (lower = better; pair coin flip 0.693); 95% title-bootstrap CIs.
Output: `cmake-build-director/loupe-joint/{summary,results}.json`, `folds/`; run 1 (order dropped from
the arm, Amendment 3) is kept in `loupe-joint/run1-order-bug/`.
Models: C constant, A arm-only, AL arm + linear features, AQ + squares, AI + pairwise interactions,
L linear features without arm. Corrected run: 21 arms (20 in 2+ titles), 179/180 decisions arm-informative.

| model | macro | pair | slider | usable | run 1 macro |
|---|---|---|---|---|---|
| C | 0.946 | 0.693 | 1.946 | 0.703 | 0.946 |
| A | 1.007 | 0.927 | 1.790 | 0.524 | 1.018 |
| AL | 1.001 | 0.932 | 1.778 | 0.510 | 1.008 |
| AQ | 1.071 | 1.013 | 1.787 | 0.526 | 1.078 |
| AI | 1.015 | 0.926 | 1.782 | 0.599 | 1.034 |
| AI | 1.016 | 0.925 | 1.782 | 0.602 | 1.034 |
| L | 0.905 | 0.671 | 1.838 | 0.640 | 0.905 |

Arm-informative comparisons (primary gate = AL - A, CI entirely below 0):

| comparison | mean | 95% CI | run 1 mean |
| AL - A | -0.005 | [-0.017, +0.008] | -0.005 |
| AQ - A | +0.066 | [-0.003, +0.201] | +0.086 |
| AI - A | +0.009 | [-0.008, +0.039] | +0.020 |
| AI - A | +0.010 | [-0.006, +0.039] | +0.020 |
| L - A | -0.100 | [-0.327, +0.080] | -0.113 |
| AL - A, JOD >= 9.8 pairs as ties | -0.005 | [-0.017, +0.007] | -0.004 |
| A - C (all decisions) | +0.061 | [-0.120, +0.284] | +0.071 |

1.249 / 1.025 / 1.001 / 1.001 at 25/50/75/100%; gain 75 -> 100% = +0.000 [-0.045, +0.033]
1.247 / 1.025 / 1.000 / 1.000 at 25/50/75/100%; gain 75 -> 100% = +0.000 [-0.044, +0.033]
(verdict undetermined: the CI upper bound exceeds 0.01).

## Conclusions

- The gate fails in both runs. Linear features add about 0.005 nats over knowing the arm, within noise.
  Fixing the order arm changed no conclusion.
- More capacity does not help: squares are worse than linear, and interactions are no better.
  Linear is the ceiling for this data.
- The arm decides usability (0.51-0.52 vs a constant 0.70). On pairs, every arm model is worse than a coin
  flip (0.93-1.01). C sits at the coin flip and only L is slightly better (0.671).
  A vs C overall is a point estimate, not a significant loss.
- Treating invisible pairs as ties changes nothing.
- More labels of the same kind on the same titles are unlikely to help: the curve plateaus by 50-75% of
  training decisions. Whether more titles would help is not measured. New information is what pays off:
  visible (JOD < ~9.6) pairs, temporal features, or a second rater.
- Realistic ideal model: arm prior for usability plus at most a small, strongly regularised linear term.
  Loupe stays a guard rather than a preference predictor.
