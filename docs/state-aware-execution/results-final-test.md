# Joint rule vs fixed-gain chains at matched detail

Δ = family − fixed-gain E>F, paired over frames reaching the target in both; 95 % bootstrap CI resampling titles (n = frames/titles).

## detail_gain_s2 = 1.2

| metric | E>F | Δ D>E>F@4 | Δ D>J>F@4 |
|---|---|---|---|
| halo_overshoot_p99 | 8.719 | -0.00536 [-0.00821, -0.000841] n=43/4t | -0.325 [-1.14, +0.112] n=42/4t |
| flat_step_p99 | 6.6 | -2.7 [-3.72, -1.52] n=43/4t | -2.76 [-3.73, -1.61] n=42/4t |
| contour_ref_s1 | 110.9 | -74.6 [-140, -28.3] n=42/4t | -84.4 [-165, -32.7] n=41/4t |
| contour_ref_s2 | 621.2 | -448 [-857, -150] n=42/4t | -479 [-920, -163] n=41/4t |
| flat_noise | 1.551 | -1.44 [-1.94, -0.896] n=35/4t | -1.46 [-1.94, -0.901] n=34/4t |
| drift_lowpass_mad_nits | 0.09418 | +0.000121 [-3.63e-05, +0.000271] n=43/4t | -0.0231 [-0.0473, -0.0072] n=42/4t |
| detail_orthogonal_s2 | 0.04222 | +7.43e-06 [+3e-06, +1.19e-05] n=43/4t | +0.00177 [+3.15e-05, +0.00374] n=42/4t |
| max_channel_nits | 344.9 | +0.0992 [+0.0437, +0.211] n=43/4t | -9.14 [-17.2, +0.62] n=42/4t |
| budget_use | 0.7435 | -0.000359 [-0.000548, -0.000179] n=43/4t | -0.0092 [-0.0108, -0.00734] n=42/4t |

## detail_gain_s2 = 1.3

| metric | E>F | Δ D>E>F@4 | Δ D>J>F@4 |
|---|---|---|---|
| halo_overshoot_p99 | 13.88 | -0.00521 [-0.00911, +7.27e-05] n=42/4t | -0.094 [-0.48, +0.152] n=41/4t |
| flat_step_p99 | 6.923 | -2.71 [-3.68, -1.54] n=42/4t | -2.61 [-3.7, -1.48] n=41/4t |
| contour_ref_s1 | 132.7 | -80 [-147, -31.6] n=41/4t | -95.9 [-181, -39.5] n=40/4t |
| contour_ref_s2 | 752.4 | -496 [-903, -171] n=41/4t | -548 [-1e+03, -199] n=40/4t |
| flat_noise | 1.572 | -1.46 [-1.94, -0.902] n=34/4t | -1.42 [-1.94, -0.837] n=33/4t |
| drift_lowpass_mad_nits | 0.144 | -1.6e-05 [-0.000155, +0.000114] n=42/4t | -0.0355 [-0.0707, -0.0109] n=41/4t |
| detail_orthogonal_s2 | 0.07788 | +9.75e-06 [+9.37e-07, +1.79e-05] n=42/4t | +0.00141 [-0.00188, +0.00578] n=41/4t |
| max_channel_nits | 349.7 | +0.131 [+0.0611, +0.27] n=42/4t | -11.4 [-24.8, +4.28] n=41/4t |
| budget_use | 0.7676 | -0.000404 [-0.000619, -0.000189] n=42/4t | -0.0113 [-0.0147, -0.00777] n=41/4t |

## detail_gain_s2 = 1.4

| metric | E>F | Δ D>E>F@4 | Δ D>J>F@4 |
|---|---|---|---|
| halo_overshoot_p99 | 19.8 | -0.00497 [-0.0112, +0.0024] n=37/4t | +0.266 [+0.0215, +0.632] n=36/4t |
| flat_step_p99 | 7.625 | -2.8 [-3.75, -1.7] n=37/4t | -2.9 [-3.77, -1.9] n=36/4t |
| contour_ref_s1 | 191 | -95 [-188, -37.4] n=36/4t | -113 [-244, -39.6] n=35/4t |
| contour_ref_s2 | 1110 | -618 [-1.19e+03, -209] n=36/4t | -683 [-1.37e+03, -222] n=35/4t |
| flat_noise | 1.582 | -1.46 [-1.97, -0.839] n=31/4t | -1.46 [-1.97, -0.839] n=31/4t |
| drift_lowpass_mad_nits | 0.2062 | -6.08e-05 [-0.000262, +0.000176] n=37/4t | -0.0528 [-0.121, -0.0138] n=36/4t |
| detail_orthogonal_s2 | 0.1091 | +1.54e-05 [-9.49e-07, +2.93e-05] n=37/4t | +0.00196 [-0.00347, +0.0113] n=36/4t |
| max_channel_nits | 359 | +0.225 [+0.111, +0.411] n=37/4t | -16.3 [-35.4, +6.39] n=36/4t |
| budget_use | 0.7699 | -0.000357 [-0.000708, -0.000148] n=37/4t | -0.0156 [-0.0241, -0.00876] n=36/4t |

## Detail reach (fraction of frames whose sweep spans each target)

| family | 1.2 | 1.3 | 1.4 |
|---|---|---|---|
| E>F | 0.90 | 0.88 | 0.77 |
| D>E>F@4 | 0.90 | 0.88 | 0.77 |
| D>J>F@4 | 0.88 | 0.85 | 0.75 |

## Reading: locked test titles (VisionQuest, The Odyssey, Alien: Romulus, Barbie), native chain
First use of the test split. 48 stills over 4 titles; title-clustered CIs, so only 4 clusters and the intervals are wide. JD4 is `D>J>F@4` (native) and is compared with fixed-gain E>F at matched detail.

The train-set findings hold on titles never used for tuning:
- **Contour:** S1 −84 / −96 / −113, S2 −479 / −548 / −683; flat step p99 −2.6 to −2.9 codes. All CIs exclude zero.
- **Drift:** −0.023 / −0.036 / −0.053 nits, CIs exclude zero.
- **Budget use:** lower, CIs exclude zero.
- **Max channel:** −9 / −11 / −16 nits, but the CIs include zero.
- **Flat noise:** −1.4 (D@4 removes source grain; accepted).

The small costs:
- Orthogonal energy +0.0018 at detail 1.2 (CI excludes zero; neutral at 1.3–1.4).
- Halo p99 +0.27 codes at detail 1.4 (CI excludes zero, against a base of 19.8, ≈ +1.3 %); neutral at 1.2–1.3.
- Reach: 0.88 / 0.85 / 0.75 against 0.90 / 0.88 / 0.77 for E>F.
