# M4: joint D/E rule vs fixed chains (v2 train, 66 stills across 22 titles)

## Findings (reviewed with astra)
- **Best balanced fixed chain: `Dg>E>F` (grain-preserving deband), provisionally.** Against E>F at matched detail it has the strongest contour reduction (S1 −36 to −44, S2 −209 to −270) and a small flat-noise loss (−0.12 to −0.13 of ≈1.3 PQ codes). It adds a little halo (+0.05 to +0.10) and orthogonal energy (+0.001).
- **Gaussian `D>E>F`** reduces contours less (S1 −25 to −29) and removes about half of the flat noise (−0.65), which is grain loss.
- **The joint rule J/JD did not pass the promotion criteria:**
  - J leaves contours unchanged.
  - JD reduces contours less than fixed D.
  - Both reach detail 1.4 on only 14 of 66 frames, against 27 for the fixed chains.
  - Real benefits: low-pass drift −0.02 to −0.03 nits (CIs below zero) and max channel −10 to −12 nits (CIs include zero at 1.3–1.4).
- **JDg is rejected:** halo +0.48 to +0.85 and orthogonal energy +0.003 to +0.006, both CIs excluding zero.
  - Likely cause: the hard 9-pixel E exclusion combined with band confidence. This is a spatial-control design effect, not a cap bug.
  - g_max was never reached (gain_saturated = 0 everywhere) and k̂ = 1 in all 792 joint records.
- **Reach is a sweep limit, not a metric bug:** 24–30 of 66 frames stay below the target even at fixed gain 2.5, and 9 frames have invalid detail scores (texture-mask eligibility).
- **Caveat:** the bootstrap is over frames, not titles. Cohorts differ per column.

## Decisions
- `Dg>E>F` is the frozen comparator the learned controller must beat.
- The joint rule is kept only as a diagnostic, for its drift and peak benefit.

## Next (astra-ranked)
1. Fair reach: an identity endpoint and wider bracketed sweeps; separate invalid, below-range, above-range and saturated cases; common cohorts; title-clustered CIs.
2. JDg causal ablation: confidence gate vs hard exclusion vs slope/headroom vs ceiling cap, plus fixed E after the same confidence-gated Dg.
3. Acceptance gates (halo, orthogonal, grain, drift, highlights, reach, overhead), synthetic grain/texture cases, temporal windows and visual crops before M5.

---


Δ = family − fixed-gain E>F, paired over frames reaching the target in both; 95 % bootstrap CI.

## detail_gain_s2 = 1.2

| metric | E>F | Δ D>E>F | Δ Dg>E>F | Δ J | Δ JD | Δ JDg |
|---|---|---|---|---|---|---|
| halo_overshoot_p99 | 7.81 | +3.28e-05 [-0.000392, +0.000443] n=32 | +0.0469 [-0.000113, +0.0994] n=32 | -0.158 [-0.244, -0.0926] n=27 | -0.153 [-0.241, -0.0853] n=27 | +0.479 [+0.109, +0.981] n=26 |
| flat_step_p99 | 7.055 | -0.342 [-0.549, -0.179] n=29 | -0.196 [-0.254, -0.14] n=29 | -0.000675 [-0.00647, +0.00509] n=24 | -0.0922 [-0.144, -0.0481] n=24 | -0.286 [-0.51, -0.136] n=23 |
| contour_ref_s1 | 108 | -25.1 [-43.2, -11.2] n=25 | -36.1 [-58.7, -19.1] n=25 | -0.423 [-1.2, +0.181] n=21 | -14.5 [-27.1, -5.35] n=21 | -27.6 [-54.6, -8.13] n=20 |
| contour_ref_s2 | 583.9 | -131 [-230, -53.6] n=25 | -209 [-358, -104] n=25 | -1.02 [-4.7, +2.69] n=21 | -95.4 [-182, -31.8] n=21 | -193 [-389, -53] n=20 |
| flat_noise | 1.267 | -0.651 [-0.819, -0.498] n=22 | -0.115 [-0.162, -0.079] n=22 | +7.03e-05 [-0.000131, +0.000313] n=18 | -0.0144 [-0.024, -0.00713] n=18 | -0.0031 [-0.00603, -0.000674] n=17 |
| drift_lowpass_mad_nits | 0.1196 | +1.15e-05 [-1.76e-05, +3.55e-05] n=32 | +0.000692 [-1.76e-07, +0.00184] n=32 | -0.0276 [-0.045, -0.0132] n=27 | -0.0276 [-0.0447, -0.0135] n=27 | -0.0245 [-0.0413, -0.0114] n=26 |
| detail_orthogonal_s2 | 0.04311 | +2.27e-06 [-3.05e-08, +5.12e-06] n=32 | +0.0006 [+3.63e-06, +0.0017] n=32 | -0.000656 [-0.00239, +0.000656] n=27 | -0.000591 [-0.00225, +0.00079] n=27 | +0.00337 [+0.00122, +0.00612] n=26 |
| max_channel_nits | 385.3 | +0.00915 [+0.00112, +0.0229] n=32 | +0.177 [+0.00853, +0.478] n=32 | -12 [-21.8, -2.64] n=27 | -12 [-22.2, -2.5] n=27 | -10.2 [-20.1, -1.58] n=26 |
| budget_use | 0.6423 | -2.44e-05 [-4.93e-05, -5.01e-06] n=32 | -0.000334 [-0.000827, +9.6e-05] n=32 | -0.00782 [-0.0154, -0.00287] n=27 | -0.00787 [-0.0153, -0.00283] n=27 | -0.0076 [-0.0157, -0.00192] n=26 |

## detail_gain_s2 = 1.3

| metric | E>F | Δ D>E>F | Δ Dg>E>F | Δ J | Δ JD | Δ JDg |
|---|---|---|---|---|---|---|
| halo_overshoot_p99 | 13.6 | +0.00247 [-0.000273, +0.0075] n=29 | +0.0888 [+0.0391, +0.157] n=29 | +0.0263 [-0.0334, +0.0958] n=24 | +0.0303 [-0.0298, +0.0979] n=24 | +0.849 [+0.325, +1.7] n=24 |
| flat_step_p99 | 7.455 | -0.328 [-0.56, -0.162] n=26 | -0.23 [-0.298, -0.165] n=26 | -0.000282 [-0.0117, +0.0121] n=22 | -0.138 [-0.232, -0.0604] n=22 | -0.446 [-0.785, -0.197] n=22 |
| contour_ref_s1 | 128.7 | -27.5 [-47, -12.1] n=23 | -40.6 [-63.8, -22.5] n=23 | +0.283 [-1.9, +3.3] n=19 | -21.4 [-42.4, -5.53] n=19 | -37.7 [-72.5, -10.6] n=19 |
| contour_ref_s2 | 729.3 | -145 [-255, -61.8] n=23 | -241 [-402, -125] n=23 | +0.857 [-8.85, +11.9] n=19 | -156 [-311, -42.3] n=19 | -288 [-546, -84.2] n=19 |
| flat_noise | 1.337 | -0.658 [-0.836, -0.492] n=20 | -0.125 [-0.171, -0.0869] n=20 | +0.000114 [-0.000193, +0.000511] n=16 | -0.0159 [-0.0267, -0.00709] n=16 | -0.0039 [-0.00842, -0.000367] n=16 |
| drift_lowpass_mad_nits | 0.1707 | +2.01e-05 [+8.84e-06, +3.27e-05] n=29 | +0.000838 [+1.42e-05, +0.00224] n=29 | -0.0323 [-0.0558, -0.0142] n=24 | -0.0323 [-0.0567, -0.0144] n=24 | -0.0298 [-0.0546, -0.0117] n=24 |
| detail_orthogonal_s2 | 0.06601 | +4.85e-06 [-8.54e-07, +1.35e-05] n=29 | +0.00111 [+1.44e-05, +0.00316] n=29 | +0.000374 [-0.000723, +0.00179] n=24 | +0.000396 [-0.000685, +0.0018] n=24 | +0.00619 [+0.0026, +0.0111] n=24 |
| max_channel_nits | 385.6 | +0.00663 [+0.000582, +0.017] n=29 | +0.378 [+0.00489, +1.09] n=29 | -11.9 [-26.5, +0.589] n=24 | -11.9 [-26.1, +0.31] n=24 | -11.9 [-26, +0.146] n=24 |
| budget_use | 0.6194 | -4.1e-05 [-8.08e-05, -1.02e-05] n=29 | -0.000285 [-0.00082, +0.000191] n=29 | -0.0108 [-0.0226, -0.00291] n=24 | -0.0109 [-0.0227, -0.00306] n=24 | -0.0104 [-0.0223, -0.00149] n=24 |

## detail_gain_s2 = 1.4

| metric | E>F | Δ D>E>F | Δ Dg>E>F | Δ J | Δ JD | Δ JDg |
|---|---|---|---|---|---|---|
| halo_overshoot_p99 | 19.55 | +0.00337 [-0.000814, +0.0111] n=27 | +0.0996 [+0.0392, +0.183] n=27 | +0.0259 [-0.068, +0.118] n=14 | +0.0314 [-0.0585, +0.127] n=14 | +0.562 [+0.137, +1.15] n=10 |
| flat_step_p99 | 7.786 | -0.325 [-0.565, -0.149] n=24 | -0.251 [-0.333, -0.174] n=24 | -0.00329 [-0.0196, +0.0152] n=12 | -0.133 [-0.256, -0.0328] n=12 | -0.932 [-1.98, -0.268] n=8 |
| contour_ref_s1 | 154.1 | -29.2 [-50.5, -12.5] n=21 | -43.7 [-70.1, -22.7] n=21 | +2.96 [-3.41, +12.4] n=10 | -23.5 [-42.1, -7.34] n=10 | -67.8 [-175, -6.45] n=7 |
| contour_ref_s2 | 915.6 | -158 [-280, -64.4] n=21 | -270 [-462, -145] n=21 | +9.79 [-16.7, +48] n=10 | -152 [-293, -44.1] n=10 | -485 [-1.26e+03, -36.4] n=7 |
| flat_noise | 1.361 | -0.664 [-0.859, -0.485] n=18 | -0.132 [-0.182, -0.0917] n=18 | +4.85e-06 [-0.000451, +0.00059] n=9 | -0.0178 [-0.0366, -0.00416] n=9 | -0.00265 [-0.00525, -0.000873] n=6 |
| drift_lowpass_mad_nits | 0.2147 | +1.91e-05 [+8.35e-06, +3.16e-05] n=27 | +0.000941 [-4.45e-05, +0.00257] n=27 | -0.022 [-0.0399, -0.00829] n=14 | -0.0218 [-0.0396, -0.00822] n=14 | -0.0162 [-0.0273, -0.00623] n=10 |
| detail_orthogonal_s2 | 0.1044 | +4.74e-06 [-1.55e-06, +1.53e-05] n=27 | +0.000958 [-0.000147, +0.00297] n=27 | -0.000523 [-0.00138, +0.00069] n=14 | -0.00048 [-0.00133, +0.000757] n=14 | +0.00474 [+0.00106, +0.00921] n=10 |
| max_channel_nits | 398.6 | +0.00552 [+0.000751, +0.0131] n=27 | +0.452 [+0.00817, +1.29] n=27 | -4.52 [-20.8, +8.37] n=14 | -4.53 [-19.4, +8.08] n=14 | -5.03 [-26.6, +12.7] n=10 |
| budget_use | 0.6505 | -2.76e-05 [-5.71e-05, -5.51e-06] n=27 | -0.000319 [-0.00105, +0.000308] n=27 | -0.00634 [-0.0108, -0.00222] n=14 | -0.00633 [-0.0112, -0.00206] n=14 | -0.00814 [-0.017, +0.00107] n=10 |

## Detail reach (fraction of frames whose sweep spans each target)

| family | 1.2 | 1.3 | 1.4 |
|---|---|---|---|
| E>F | 0.48 | 0.44 | 0.41 |
| D>E>F | 0.48 | 0.44 | 0.41 |
| Dg>E>F | 0.48 | 0.44 | 0.41 |
| J | 0.42 | 0.36 | 0.21 |
| JD | 0.42 | 0.36 | 0.21 |
| JDg | 0.41 | 0.36 | 0.15 |
