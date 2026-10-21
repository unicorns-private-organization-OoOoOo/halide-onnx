# M4: deband strength and uncapped joint rule (v2 train, 66 stills, 22 titles)

`D@k` is Gaussian deband with the gate thresholds at k·c to 2k·c (default k = 2). `J@3.5` is the joint E rule with g_max raised from 2 to 3.5. In the previous run, 78–81 % of pixels saturated at g* ≥ 2.4, so that run understated J's reach.

## Findings
- **`D@4>E>F` is the best deband.** Against E>F at matched detail:
  - Contour S1 −69 / −90 / −110 (Dg: −31 / −36 / −41) and S2 −392 / −519 / −660.
  - Flat step p99 −3.3 to −3.4 codes.
  - Halo, orthogonal energy, max channel and drift unchanged (all CIs include or sit near zero).
  - Same cost as plain D (≈ 4 ms). Removing flat noise (−1.24) is acceptable now that source grain need not be kept.
- **`D@6` gains little over D@4** (S1 −72 to −119) but adds orthogonal energy (+0.003 to +0.007, CIs exclude zero) and max channel (+0.7 to +0.85 nits). Rejected.
- **Uncapped J reaches the same frames as fixed E** (reach 0.64 / 0.52 / 0.47, n = 42 / 34 / 31), so the earlier reach gap was the cap. At matched detail:
  - Drift −0.027 / −0.038 / −0.045 nits and max channel −9 / −12 / −18 nits, all CIs below zero.
  - Halo −0.15 at 1.2 and neutral above.
  - Budget use slightly lower.
  - Contour unchanged; J does not deband.
  - J is now a real improvement on the E side.
- **Reach above 0.5 is still a limit of the E operator itself.** About half of the frames do not reach detail 1.3 at any setting.

## Decisions
- Frozen comparator for the learned controller: **`D@4 > E > F`** (fixed gain).
- The joint E rule (uncapped, g_max 3.5) is the analytic E-side baseline. Next candidate: `D@4` combined with J (`JD@4`).
- Pending visual check: D@4 smoothing real low-contrast detail (skin, fog, sky texture). The metrics here are measured on source-fixed flat and texture masks and cannot exclude it.

---


Δ = family − fixed-gain E>F, paired over frames reaching the target in both; 95 % bootstrap CI.

## detail_gain_s2 = 1.2

| metric | E>F | Δ D>E>F | Δ D>E>F@4 | Δ D>E>F@6 | Δ Dg>E>F | Δ J@3.5 |
|---|---|---|---|---|---|---|
| halo_overshoot_p99 | 9.107 | +0.00279 [-0.000118, +0.00705] n=42 | -0.0208 [-0.0504, +0.00078] n=42 | -0.014 [-0.0795, +0.0452] n=42 | +0.0124 [-0.0318, +0.0561] n=42 | -0.147 [-0.324, -0.0028] n=42 |
| flat_step_p99 | 6.92 | -0.428 [-0.622, -0.254] n=39 | -3.31 [-4.1, -2.54] n=39 | -4.92 [-6.09, -3.81] n=39 | -0.201 [-0.259, -0.147] n=39 | +0.0102 [-0.000308, +0.0254] n=39 |
| contour_ref_s1 | 84.77 | -21.7 [-35.6, -10.9] n=34 | -69.3 [-108, -37.4] n=34 | -72.1 [-111, -39.8] n=34 | -30.9 [-49.1, -17.5] n=34 | -0.007 [-0.614, +0.612] n=34 |
| contour_ref_s2 | 464.8 | -116 [-193, -54.1] n=34 | -392 [-645, -191] n=34 | -409 [-664, -212] n=34 | -182 [-301, -94.2] n=34 | +0.79 [-2.08, +4.32] n=34 |
| flat_noise | 1.326 | -0.715 [-0.886, -0.548] n=29 | -1.24 [-1.52, -0.977] n=29 | -1.24 [-1.51, -0.975] n=29 | -0.115 [-0.152, -0.0838] n=29 | +3.52e-05 [-9.18e-05, +0.000197] n=29 |
| drift_lowpass_mad_nits | 0.1105 | +2.36e-05 [-1.56e-06, +4.51e-05] n=42 | -0.00015 [-0.00085, +0.000339] n=42 | -0.000366 [-0.00147, +0.000509] n=42 | +0.000505 [-0.000144, +0.00151] n=42 | -0.027 [-0.0406, -0.0159] n=42 |
| detail_orthogonal_s2 | 0.07366 | +2.14e-05 [+9.61e-07, +5.29e-05] n=42 | +8.47e-05 [+1.34e-05, +0.000187] n=42 | +0.00277 [+0.000221, +0.00751] n=42 | +0.000551 [-0.000144, +0.00177] n=42 | -0.000102 [-0.00237, +0.00223] n=42 |
| max_channel_nits | 353.8 | +0.00924 [+0.00276, +0.0183] n=42 | +0.0878 [-0.026, +0.254] n=42 | +0.702 [+0.0368, +1.97] n=42 | +0.205 [+0.0229, +0.547] n=42 | -9.19 [-17.5, -1.79] n=42 |
| budget_use | 0.7051 | -4.38e-05 [-8.7e-05, -1.2e-05] n=42 | -0.000853 [-0.0016, -0.000268] n=42 | -0.00233 [-0.00404, -0.00089] n=42 | -0.000292 [-0.000697, +3.38e-05] n=42 | -0.00586 [-0.011, -0.00204] n=42 |

## detail_gain_s2 = 1.3

| metric | E>F | Δ D>E>F | Δ D>E>F@4 | Δ D>E>F@6 | Δ Dg>E>F | Δ J@3.5 |
|---|---|---|---|---|---|---|
| halo_overshoot_p99 | 14.13 | +0.000283 [-0.00569, +0.00655] n=34 | -0.0302 [-0.0886, +0.00709] n=34 | -0.00354 [-0.102, +0.0808] n=34 | +0.0382 [-0.0205, +0.0953] n=34 | -0.0172 [-0.215, +0.198] n=34 |
| flat_step_p99 | 7.38 | -0.389 [-0.615, -0.215] n=31 | -3.34 [-4.12, -2.58] n=31 | -5.27 [-6.62, -4.04] n=31 | -0.216 [-0.278, -0.158] n=31 | +0.00246 [-0.00664, +0.0134] n=31 |
| contour_ref_s1 | 112.3 | -24.5 [-41.9, -11.5] n=27 | -89.6 [-144, -48.4] n=27 | -94.3 [-147, -49.6] n=27 | -35.8 [-56.7, -19.5] n=27 | -0.111 [-1.22, +1.02] n=27 |
| contour_ref_s2 | 646.4 | -130 [-227, -58.7] n=27 | -519 [-868, -251] n=27 | -551 [-896, -272] n=27 | -212 [-348, -109] n=27 | -0.0812 [-6.29, +6.91] n=27 |
| flat_noise | 1.329 | -0.72 [-0.905, -0.549] n=24 | -1.24 [-1.54, -0.972] n=24 | -1.25 [-1.54, -0.974] n=24 | -0.117 [-0.158, -0.0824] n=24 | +5.8e-05 [-0.000181, +0.000339] n=24 |
| drift_lowpass_mad_nits | 0.1741 | +1.39e-05 [-1.14e-05, +3.56e-05] n=34 | -0.000152 [-0.000334, +1.54e-05] n=34 | -0.00096 [-0.00259, +0.000169] n=34 | +0.000663 [-3.9e-05, +0.00185] n=34 | -0.0382 [-0.0596, -0.0207] n=34 |
| detail_orthogonal_s2 | 0.1004 | +7.81e-06 [+1.48e-06, +1.57e-05] n=34 | +1.96e-06 [-0.000132, +0.000108] n=34 | +0.00324 [+0.000209, +0.00896] n=34 | +0.000561 [-0.000231, +0.00188] n=34 | -0.00132 [-0.006, +0.00329] n=34 |
| max_channel_nits | 371.1 | +0.00727 [+0.00162, +0.0164] n=34 | -0.00312 [-0.0908, +0.0579] n=34 | +0.846 [-0.0663, +2.59] n=34 | +0.255 [+0.00864, +0.725] n=34 | -12.4 [-25.7, -1.15] n=34 |
| budget_use | 0.6651 | -3.54e-05 [-6.95e-05, -8.51e-06] n=34 | -0.00114 [-0.0022, -0.000342] n=34 | -0.00325 [-0.00555, -0.00139] n=34 | -0.000467 [-0.00109, +4.78e-05] n=34 | -0.00832 [-0.0158, -0.00294] n=34 |

## detail_gain_s2 = 1.4

| metric | E>F | Δ D>E>F | Δ D>E>F@4 | Δ D>E>F@6 | Δ Dg>E>F | Δ J@3.5 |
|---|---|---|---|---|---|---|
| halo_overshoot_p99 | 21.33 | +0.00292 [-0.00103, +0.00984] n=31 | -0.00735 [-0.0306, +0.0127] n=31 | +0.0522 [-0.0242, +0.136] n=31 | +0.0936 [+0.0272, +0.175] n=31 | +0.0462 [-0.192, +0.307] n=31 |
| flat_step_p99 | 7.795 | -0.297 [-0.493, -0.142] n=28 | -3.44 [-4.3, -2.65] n=28 | -5.63 [-7.07, -4.29] n=28 | -0.243 [-0.317, -0.171] n=28 | +0.00369 [-0.0111, +0.0205] n=28 |
| contour_ref_s1 | 145.3 | -26.8 [-46.2, -12] n=24 | -110 [-175, -58.5] n=24 | -119 [-186, -64] n=24 | -40.8 [-64.9, -22.7] n=24 | -0.19 [-2.61, +3.18] n=24 |
| contour_ref_s2 | 875.4 | -144 [-256, -60] n=24 | -660 [-1.07e+03, -332] n=24 | -725 [-1.19e+03, -360] n=24 | -250 [-408, -134] n=24 | -2.3 [-15.1, +14.1] n=24 |
| flat_noise | 1.313 | -0.665 [-0.837, -0.507] n=21 | -1.22 [-1.54, -0.938] n=21 | -1.23 [-1.54, -0.943] n=21 | -0.119 [-0.165, -0.0812] n=21 | +0.000106 [-0.000264, +0.000537] n=21 |
| drift_lowpass_mad_nits | 0.2227 | +2.77e-05 [+1.14e-05, +4.76e-05] n=31 | -0.000253 [-0.000507, -2.46e-05] n=31 | -0.000561 [-0.00122, +0.000175] n=31 | +0.000821 [-3.07e-05, +0.00235] n=31 | -0.045 [-0.0693, -0.0236] n=31 |
| detail_orthogonal_s2 | 0.148 | +9.28e-06 [-6.37e-08, +2.15e-05] n=31 | -2.71e-05 [-0.000281, +0.000167] n=31 | +0.00667 [+0.000274, +0.0192] n=31 | +0.000661 [-9.67e-05, +0.00192] n=31 | -0.00343 [-0.00851, +0.000472] n=31 |
| max_channel_nits | 377.5 | +0.00475 [+0.000889, +0.0108] n=31 | +0.00106 [-0.129, +0.0914] n=31 | +0.851 [-0.0696, +2.57] n=31 | +0.318 [-8.25e-05, +0.912] n=31 | -17.7 [-34.7, -3.48] n=31 |
| budget_use | 0.6673 | -3.21e-05 [-6.03e-05, -9.74e-06] n=31 | -0.00137 [-0.00251, -0.000421] n=31 | -0.00388 [-0.00644, -0.00162] n=31 | -0.000555 [-0.00141, +0.000187] n=31 | -0.0102 [-0.0185, -0.00391] n=31 |

## Detail reach (fraction of frames whose sweep spans each target)

| family | 1.2 | 1.3 | 1.4 |
|---|---|---|---|
| E>F | 0.64 | 0.52 | 0.47 |
| D>E>F | 0.64 | 0.52 | 0.47 |
| D>E>F@4 | 0.64 | 0.52 | 0.47 |
| D>E>F@6 | 0.64 | 0.52 | 0.47 |
| Dg>E>F | 0.64 | 0.52 | 0.47 |
| J@3.5 | 0.64 | 0.52 | 0.47 |

## Update: title-clustered confidence intervals
The intervals above resample frames. Frames from the same title (≈3 per title) are correlated, so those intervals overstate precision. `joint_sweep.py` now resamples titles; the regenerated reports are in `G:\state-aware\runs\m4-deband-floor\report.md` and `m4-jd4\report.md` (cells show n = frames/titles).

**Conclusions are unchanged:**
- D@4 contour S1 −69 [−115, −35] / −90 [−152, −44] / −110 [−182, −55].
- JD4 drift −0.027 [−0.041, −0.016] / −0.038 [−0.060, −0.021] / −0.045 [−0.072, −0.024] nits.
- JD4 max channel −9 [−17, −3] / −12 [−22, −4] / −18 [−33, −4] nits.

**One weakening:** J's halo gain at detail 1.2 is borderline, −0.15 [−0.31, +0.005] in the D@4 run and −0.18 [−0.39, −0.01] in the JD4 run. Treat it as not established.
