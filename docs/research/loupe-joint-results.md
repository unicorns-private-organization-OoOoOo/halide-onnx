# Loupe joint model: results (one run under the frozen protocol + Amendments 1-2)

Data: 180 decisions (68 pairs, 20 sliders, 92 usability), 35 leave-one-title-out folds, 354 renders,
12 frames each. Per-title NLL (lower = better); 95% title-bootstrap CIs. Output:
`cmake-build-director/loupe-joint/{summary,results}.json`, `folds/`.
Models: C constant, A arm-only, AL arm + linear features, AQ + squares, AI + pairwise interactions,
L linear features without arm.

| model | macro | pair | slider | usable |
|---|---|---|---|---|
| C | 0.946 | 0.693 | 1.946 | 0.703 |
| A | 1.018 | 0.942 | 1.788 | 0.523 |
| AL | 1.008 | 0.943 | 1.774 | 0.510 |
| AQ | 1.078 | 1.023 | 1.784 | 0.525 |
| AI | 1.034 | 0.938 | 1.779 | 0.658 |
| L | 0.905 | 0.671 | 1.838 | 0.640 |

Primary gate (arm-informative, 169 decisions, 33 titles):

| comparison | mean | 95% CI |
|---|---|---|
| AL - A | -0.005 | [-0.018, +0.010] |
| AQ - A | +0.086 | [-0.004, +0.263] |
| AI - A | +0.020 | [-0.007, +0.068] |
| L - A | -0.113 | [-0.349, +0.071] |
| AL - A, JOD >= 9.8 pairs as ties | -0.004 | [-0.017, +0.009] |

Learning curve (AL, fraction of training titles): 1.245 / 1.029 / 1.008 / 1.008 at 25/50/75/100%;
gain 75 -> 100% = -0.000 [-0.045, +0.032] (verdict: undetermined, the CI upper bound exceeds 0.01).

## Conclusions

- Gate fails: no feature model beats knowing the arm. Linear features add about 0.005 nats, within noise.
- More capacity hurts: squares are worse than linear, and interactions add nothing over linear.
  Linear is the ceiling for this data.
- Arm knowledge helps usability (0.52 vs 0.70) but over-fits pair preferences (0.94 vs a constant 0.69).
  No model predicts pairs meaningfully better than chance; L's 0.671 is the best.
- The tie treatment of invisible pairs does not change the answer.
- The curve plateaus after about 50% of titles. More ratings of the same kind are unlikely to help;
  more data would only pay off as new information: visible (JOD < ~9.6) pairs, temporal features
  or a second rater.
- Realistic ideal model: arm prior for usability plus at most a small, strongly regularised linear term.
  Loupe stays a guard rather than a preference predictor.
