# Stage-order screening: m2-train-common

139 scenes, 417 frames per order. Scene value = mean over its frames; table cells = mean over scenes with a 95 % bootstrap interval (10,000 resamples of scenes). Differences are paired against the baseline `F` (formation alone, same A0).

## Findings (train titles: Hexed, Spider-Man, Hunger Games, Beekeeper; 139 scenes × 3 frames; common budget)

**Budget (validation ablation, results-m2-budget-validation.md):**
- `common` (A solved against the original-frame limit B, then proportional scaling if still over) gives 0/96 frames over budget for every order. Frozen and native A each leave 51–52 frames over; native A does not fix it.
- Under `common`, detail, halo, flicker and flat step are unchanged, and drift falls (F>E: 0.40 → 0.14 nits).
- Uniform subtraction (Y − λ) inflates F>E detail to 1.43 while raising halo p99 from 12.6 to 36.8 and flicker from 3.1 to 4.4. It is rejected.

**E order:**
- E>F gives detail 1.24, halo p99 10.4, flicker 1.24 and flat step p99 7.2.
- F>E gives 1.275, 13.5, 1.86 and 9.6.
- Split Es gives 1.236, 10.3, 1.46 and 7.7.
- The same trade-off as on validation holds on all four titles.

**Current Gaussian D:**
- D lowers flat noise by 45 % (1.42 → 0.78 PQ codes) and flat step p99 by 6 %.
- It raises detected contour steps from 26.3 to 38.3 per 1000 tested boundary positions, while the mean detected jump falls from 3.46 to 2.66.
- The Welch detector divides by within-run variance, which D removes. So this is confounded: either D unmasks existing bands or the detector counts more. It is not proof that D creates banding.
- D placement differences are small (E>D>F 36.9 vs D>E>F 38.3).

**Decision (with astra):**
- Fix `common` as the budget rule.
- Shortlist E>F (primary) and F>E (challenger). Split E only if the native cost justifies it.
- Current D is off by default and kept as a diagnostic until a grain-preserving variant and a fixed-reference contour metric exist.
- Density units are per 1000 tested directional boundary positions.

## Safety

| Order | Frames | Non-finite | Negative | Channel > peak | Over budget |
|---|---|---|---|---|---|
| F | 417 | 0 | 0 | 0 | 0 |
| D>F / common | 417 | 0 | 0 | 0 | 0 |
| E>F / common | 417 | 0 | 0 | 0 | 0 |
| F>E / common | 417 | 0 | 0 | 0 | 0 |
| D>E>F / common | 417 | 0 | 0 | 0 | 0 |
| E>D>F / common | 417 | 0 | 0 | 0 | 0 |
| D>F>E / common | 417 | 0 | 0 | 0 | 0 |
| D>Es>F>Es / common | 417 | 0 | 0 | 0 | 0 |

## Metrics (mean over scenes, 95 % CI)

### detail gain, fine (s1) — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 139 |
| D>F / common | 1 [1, 1] | +5.49e-07 [+1.55e-07, +1.147e-06] | 139 |
| E>F / common | 1.296 [1.29, 1.303] | +0.2964 [+0.2896, +0.3032] | 139 |
| F>E / common | 1.352 [1.342, 1.361] | +0.3518 [+0.3423, +0.3613] | 139 |
| D>E>F / common | 1.296 [1.29, 1.303] | +0.2964 [+0.2896, +0.3032] | 139 |
| E>D>F / common | 1.296 [1.29, 1.303] | +0.2964 [+0.2896, +0.3032] | 139 |
| D>F>E / common | 1.352 [1.342, 1.361] | +0.3518 [+0.3424, +0.361] | 139 |
| D>Es>F>Es / common | 1.298 [1.29, 1.305] | +0.2977 [+0.2906, +0.3049] | 139 |

### detail gain (s2) — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 139 |
| D>F / common | 1 [1, 1] | +4.69e-07 [+1.623e-07, +1.001e-06] | 139 |
| E>F / common | 1.24 [1.229, 1.252] | +0.2403 [+0.2289, +0.2517] | 139 |
| F>E / common | 1.275 [1.262, 1.288] | +0.2753 [+0.2617, +0.288] | 139 |
| D>E>F / common | 1.24 [1.229, 1.251] | +0.2403 [+0.2289, +0.2514] | 139 |
| E>D>F / common | 1.24 [1.229, 1.252] | +0.2403 [+0.2289, +0.2513] | 139 |
| D>F>E / common | 1.275 [1.262, 1.288] | +0.2753 [+0.2621, +0.2881] | 139 |
| D>Es>F>Es / common | 1.236 [1.224, 1.247] | +0.2356 [+0.2245, +0.2466] | 139 |

### detail gain, coarse (s4) — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 139 |
| D>F / common | 1 [1, 1] | +1.766e-07 [-5.185e-07, +8.038e-07] | 139 |
| E>F / common | 1.107 [1.097, 1.117] | +0.1067 [+0.09655, +0.1172] | 139 |
| F>E / common | 1.137 [1.126, 1.149] | +0.1373 [+0.1258, +0.1489] | 139 |
| D>E>F / common | 1.107 [1.096, 1.117] | +0.1067 [+0.09654, +0.1172] | 139 |
| E>D>F / common | 1.107 [1.097, 1.117] | +0.1067 [+0.09644, +0.117] | 139 |
| D>F>E / common | 1.137 [1.126, 1.149] | +0.1373 [+0.126, +0.1491] | 139 |
| D>Es>F>Es / common | 1.11 [1.101, 1.12] | +0.1104 [+0.1007, +0.1205] | 139 |

### detail orthogonal energy (s2) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 139 |
| D>F / common | 2.37e-11 [8.033e-12, 4.461e-11] | +2.37e-11 [+8.053e-12, +4.429e-11] | 139 |
| E>F / common | 0.03216 [0.03029, 0.03411] | +0.03216 [+0.03033, +0.03412] | 139 |
| F>E / common | 0.03083 [0.02879, 0.03291] | +0.03083 [+0.02879, +0.03292] | 139 |
| D>E>F / common | 0.03217 [0.03032, 0.03412] | +0.03217 [+0.0303, +0.03411] | 139 |
| E>D>F / common | 0.03216 [0.0303, 0.03413] | +0.03216 [+0.03036, +0.03411] | 139 |
| D>F>E / common | 0.03083 [0.0288, 0.03292] | +0.03083 [+0.02878, +0.03289] | 139 |
| D>Es>F>Es / common | 0.02563 [0.02404, 0.02732] | +0.02563 [+0.02402, +0.02732] | 139 |

### detail gain s2, shadows — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 139 |
| D>F / common | 1 [1, 1] | +5.386e-08 [+9.339e-09, +1.236e-07] | 139 |
| E>F / common | 1.265 [1.253, 1.277] | +0.2652 [+0.2533, +0.2767] | 139 |
| F>E / common | 1.262 [1.249, 1.275] | +0.2621 [+0.2485, +0.2749] | 139 |
| D>E>F / common | 1.265 [1.253, 1.277] | +0.2652 [+0.2532, +0.2769] | 139 |
| E>D>F / common | 1.265 [1.253, 1.277] | +0.2652 [+0.2532, +0.2769] | 139 |
| D>F>E / common | 1.262 [1.249, 1.275] | +0.2621 [+0.2489, +0.2749] | 139 |
| D>Es>F>Es / common | 1.239 [1.228, 1.251] | +0.2392 [+0.2274, +0.2507] | 139 |

### detail gain s2, midtones — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 138 |
| D>F / common | 1 [1, 1] | +5.634e-07 [+2.398e-07, +1.045e-06] | 138 |
| E>F / common | 1.176 [1.164, 1.188] | +0.1764 [+0.1641, +0.1884] | 138 |
| F>E / common | 1.295 [1.281, 1.308] | +0.2947 [+0.2803, +0.3083] | 138 |
| D>E>F / common | 1.176 [1.165, 1.188] | +0.1764 [+0.1644, +0.188] | 138 |
| E>D>F / common | 1.176 [1.164, 1.188] | +0.1764 [+0.1644, +0.1884] | 138 |
| D>F>E / common | 1.295 [1.28, 1.308] | +0.2947 [+0.281, +0.3087] | 138 |
| D>Es>F>Es / common | 1.218 [1.206, 1.23] | +0.2184 [+0.2061, +0.2304] | 138 |

### detail gain s2, highlights — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 95 |
| D>F / common | 1 [1, 1] | +8.263e-06 [+5.223e-06, +1.168e-05] | 95 |
| E>F / common | 1.127 [1.111, 1.144] | +0.1274 [+0.1111, +0.1439] | 95 |
| F>E / common | 1.227 [1.203, 1.252] | +0.2274 [+0.2025, +0.252] | 95 |
| D>E>F / common | 1.127 [1.111, 1.144] | +0.1274 [+0.1108, +0.144] | 95 |
| E>D>F / common | 1.127 [1.111, 1.144] | +0.1274 [+0.1103, +0.1442] | 95 |
| D>F>E / common | 1.227 [1.203, 1.252] | +0.2275 [+0.2037, +0.2527] | 95 |
| D>Es>F>Es / common | 1.166 [1.148, 1.185] | +0.1663 [+0.1472, +0.1855] | 95 |

### contour steps per 1000 flat px — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 25.96 [22.39, 29.65] | +0 [+0, +0] | 130 |
| D>F / common | 37.77 [32.97, 42.49] | +11.81 [+9.298, +14.44] | 130 |
| E>F / common | 25.96 [22.38, 29.75] | +0.002964 [-0.0927, +0.1084] | 130 |
| F>E / common | 25.65 [22.07, 29.41] | -0.3063 [-0.7501, +0.195] | 130 |
| D>E>F / common | 37.72 [33.08, 42.53] | +11.77 [+9.342, +14.35] | 130 |
| E>D>F / common | 36.36 [31.7, 40.93] | +10.4 [+8.133, +12.82] | 130 |
| D>F>E / common | 37.61 [32.99, 42.4] | +11.66 [+9.344, +14.13] | 130 |
| D>Es>F>Es / common | 37.05 [32.48, 41.86] | +11.1 [+8.724, +13.58] | 130 |

### flat step p99 (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 6.645 [6.215, 7.083] | +0 [+0, +0] | 134 |
| D>F / common | 6.247 [5.846, 6.653] | -0.3978 [-0.4721, -0.3299] | 134 |
| E>F / common | 7.212 [6.762, 7.667] | +0.568 [+0.4829, +0.6588] | 134 |
| F>E / common | 9.556 [8.924, 10.19] | +2.912 [+2.709, +3.117] | 134 |
| D>E>F / common | 6.881 [6.457, 7.304] | +0.2362 [+0.1096, +0.3608] | 134 |
| E>D>F / common | 6.937 [6.509, 7.365] | +0.2926 [+0.1713, +0.4196] | 134 |
| D>F>E / common | 9.014 [8.412, 9.611] | +2.37 [+2.186, +2.555] | 134 |
| D>Es>F>Es / common | 7.704 [7.207, 8.196] | +1.059 [+0.9428, +1.174] | 134 |

### flat noise (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1.432 [1.316, 1.551] | +0 [+0, +0] | 119 |
| D>F / common | 0.805 [0.7251, 0.8868] | -0.627 [-0.6996, -0.5559] | 119 |
| E>F / common | 1.439 [1.324, 1.557] | +0.006603 [+0.003871, +0.009659] | 119 |
| F>E / common | 1.776 [1.626, 1.928] | +0.3445 [+0.3013, +0.3882] | 119 |
| D>E>F / common | 0.8097 [0.7299, 0.8917] | -0.6223 [-0.6952, -0.553] | 119 |
| E>D>F / common | 0.8629 [0.776, 0.9492] | -0.5691 [-0.6415, -0.4978] | 119 |
| D>F>E / common | 0.9845 [0.8857, 1.086] | -0.4475 [-0.5261, -0.3743] | 119 |
| D>Es>F>Es / common | 0.8851 [0.7945, 0.9786] | -0.5469 [-0.6198, -0.4754] | 119 |

### halo overshoot p99 (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 139 |
| D>F / common | 2.206e-05 [0, 6.619e-05] | +2.206e-05 [+0, +6.619e-05] | 139 |
| E>F / common | 10.43 [9.819, 11.03] | +10.43 [+9.82, +11.03] | 139 |
| F>E / common | 13.52 [12.88, 14.14] | +13.52 [+12.9, +14.16] | 139 |
| D>E>F / common | 10.43 [9.832, 11.03] | +10.43 [+9.836, +11.03] | 139 |
| E>D>F / common | 10.43 [9.823, 11.04] | +10.43 [+9.84, +11.01] | 139 |
| D>F>E / common | 13.51 [12.87, 14.14] | +13.51 [+12.87, +14.14] | 139 |
| D>Es>F>Es / common | 10.27 [9.762, 10.77] | +10.27 [+9.752, +10.77] | 139 |

### halo overshoot max (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 139 |
| D>F / common | 0.001014 [0.0006533, 0.001437] | +0.001014 [+0.0006518, +0.001436] | 139 |
| E>F / common | 55.05 [53.47, 56.6] | +55.05 [+53.52, +56.59] | 139 |
| F>E / common | 47.87 [46.81, 48.96] | +47.87 [+46.81, +48.95] | 139 |
| D>E>F / common | 55.05 [53.53, 56.6] | +55.05 [+53.5, +56.59] | 139 |
| E>D>F / common | 55.05 [53.49, 56.61] | +55.05 [+53.48, +56.6] | 139 |
| D>F>E / common | 47.87 [46.8, 48.92] | +47.87 [+46.81, +48.94] | 139 |
| D>Es>F>Es / common | 42.06 [41.16, 42.94] | +42.06 [+41.16, +42.97] | 139 |

### drift, frame mean (nits) — better: zero

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 139 |
| D>F / common | -1.512e-05 [-2.421e-05, -8.192e-06] | -1.512e-05 [-2.462e-05, -8.132e-06] | 139 |
| E>F / common | 0.03932 [0.02882, 0.05127] | +0.03932 [+0.02876, +0.05138] | 139 |
| F>E / common | 0.09257 [0.0676, 0.1206] | +0.09257 [+0.06762, +0.1198] | 139 |
| D>E>F / common | 0.03931 [0.02856, 0.05123] | +0.03931 [+0.02879, +0.05111] | 139 |
| E>D>F / common | 0.03931 [0.029, 0.05099] | +0.03931 [+0.02847, +0.05127] | 139 |
| D>F>E / common | 0.09254 [0.06757, 0.1205] | +0.09254 [+0.06828, +0.1204] | 139 |
| D>Es>F>Es / common | 0.06019 [0.04399, 0.07835] | +0.06019 [+0.04383, +0.07851] | 139 |

### drift, low-pass MAD (nits) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 139 |
| D>F / common | 0.0001646 [0.0001118, 0.0002288] | +0.0001646 [+0.0001111, +0.0002301] | 139 |
| E>F / common | 0.1545 [0.1347, 0.1761] | +0.1545 [+0.1346, +0.1763] | 139 |
| F>E / common | 0.2782 [0.2418, 0.3167] | +0.2782 [+0.2416, +0.317] | 139 |
| D>E>F / common | 0.1546 [0.1343, 0.1761] | +0.1546 [+0.1347, +0.1759] | 139 |
| E>D>F / common | 0.1546 [0.1346, 0.176] | +0.1546 [+0.1344, +0.176] | 139 |
| D>F>E / common | 0.2782 [0.2422, 0.3159] | +0.2782 [+0.2418, +0.3164] | 139 |
| D>Es>F>Es / common | 0.1843 [0.1613, 0.2093] | +0.1843 [+0.1609, +0.2087] | 139 |

### brightness budget use (1 = limit) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0.6718 [0.6069, 0.7367] | +0 [+0, +0] | 139 |
| D>F / common | 0.6717 [0.6054, 0.7366] | -3.664e-05 [-6.651e-05, -1.558e-05] | 139 |
| E>F / common | 0.7199 [0.6592, 0.7784] | +0.04815 [+0.03599, +0.06221] | 139 |
| F>E / common | 0.7685 [0.7144, 0.8194] | +0.09672 [+0.07485, +0.1202] | 139 |
| D>E>F / common | 0.7199 [0.6598, 0.7783] | +0.04812 [+0.03566, +0.06163] | 139 |
| E>D>F / common | 0.7199 [0.6598, 0.7772] | +0.04812 [+0.0357, +0.06173] | 139 |
| D>F>E / common | 0.7684 [0.7144, 0.8188] | +0.09664 [+0.07465, +0.1196] | 139 |
| D>Es>F>Es / common | 0.7374 [0.6802, 0.7913] | +0.06563 [+0.05044, +0.08203] | 139 |

### max channel (nits) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 403.6 [373.2, 433.6] | +0 [+0, +0] | 139 |
| D>F / common | 403.6 [372.4, 434.4] | +0.003876 [+0.002285, +0.005903] | 139 |
| E>F / common | 411.5 [381.2, 442.1] | +7.852 [+2.723, +13.35] | 139 |
| F>E / common | 502.6 [464.9, 540.6] | +98.96 [+89.09, +109.1] | 139 |
| D>E>F / common | 411.5 [381.1, 441.8] | +7.857 [+2.662, +13.25] | 139 |
| E>D>F / common | 411.5 [381, 442] | +7.856 [+2.667, +13.35] | 139 |
| D>F>E / common | 502.6 [464.1, 540.1] | +98.96 [+88.91, +109] | 139 |
| D>Es>F>Es / common | 448.6 [415.8, 481.8] | +45.01 [+40.19, +49.96] | 139 |

### chroma ratio, median — better: one

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 139 |
| D>F / common | 1 [1, 1] | -1.089e-14 [-3.266e-14, -3.195e-18] | 139 |
| E>F / common | 1 [1, 1] | +2.346e-12 [+4.153e-17, +6.562e-12] | 139 |
| F>E / common | 1 [1, 1] | +0 [+0, +0] | 139 |
| D>E>F / common | 1 [1, 1] | +4.777e-13 [+3.355e-17, +1.42e-12] | 139 |
| E>D>F / common | 1 [1, 1] | +4.858e-13 [+3.035e-17, +1.436e-12] | 139 |
| D>F>E / common | 1 [1, 1] | -1.089e-14 [-3.266e-14, -3.195e-18] | 139 |
| D>Es>F>Es / common | 1 [1, 1] | +2.526e-13 [+2.236e-17, +7.572e-13] | 139 |

### chroma ratio, 5th percentile — better: one

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 139 |
| D>F / common | 1 [1, 1] | -6.622e-12 [-1.712e-11, -2.402e-15] | 139 |
| E>F / common | 1 [1, 1] | -3.079e-11 [-8.801e-11, -8.458e-13] | 139 |
| F>E / common | 1 [1, 1] | -2.379e-15 [-2.639e-15, -2.141e-15] | 139 |
| D>E>F / common | 1 [1, 1] | -3.822e-11 [-9.96e-11, -3.39e-12] | 139 |
| E>D>F / common | 1 [1, 1] | -3.751e-11 [-9.942e-11, -3.416e-12] | 139 |
| D>F>E / common | 1 [1, 1] | -6.625e-12 [-1.713e-11, -2.879e-15] | 139 |
| D>Es>F>Es / common | 1 [1, 1] | -2.152e-11 [-5.187e-11, -1.304e-12] | 139 |

### hue deviation p95 (deg) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 139 |
| D>F / common | 1.381e-13 [1.212e-13, 1.56e-13] | +1.381e-13 [+1.215e-13, +1.568e-13] | 139 |
| E>F / common | 1.638e-13 [1.456e-13, 1.835e-13] | +1.638e-13 [+1.459e-13, +1.83e-13] | 139 |
| F>E / common | 1.587e-13 [1.401e-13, 1.784e-13] | +1.587e-13 [+1.405e-13, +1.782e-13] | 139 |
| D>E>F / common | 1.658e-13 [1.478e-13, 1.852e-13] | +1.658e-13 [+1.478e-13, +1.853e-13] | 139 |
| E>D>F / common | 1.651e-13 [1.47e-13, 1.847e-13] | +1.651e-13 [+1.469e-13, +1.844e-13] | 139 |
| D>F>E / common | 1.629e-13 [1.445e-13, 1.829e-13] | +1.629e-13 [+1.448e-13, +1.827e-13] | 139 |
| D>Es>F>Es / common | 1.743e-13 [1.555e-13, 1.944e-13] | +1.743e-13 [+1.557e-13, +1.942e-13] | 139 |

### flicker, mean (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 139 |
| D>F / common | 0.09026 [0.06378, 0.1211] | +0.09026 [+0.06432, +0.1203] | 139 |
| E>F / common | 1.237 [1.119, 1.357] | +1.237 [+1.118, +1.36] | 139 |
| F>E / common | 1.862 [1.715, 2.015] | +1.862 [+1.714, +2.015] | 139 |
| D>E>F / common | 1.326 [1.211, 1.445] | +1.326 [+1.212, +1.445] | 139 |
| E>D>F / common | 1.321 [1.207, 1.437] | +1.321 [+1.207, +1.439] | 139 |
| D>F>E / common | 1.892 [1.745, 2.039] | +1.892 [+1.745, +2.038] | 139 |
| D>Es>F>Es / common | 1.461 [1.346, 1.581] | +1.461 [+1.345, +1.584] | 139 |

### flicker, p95 (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 139 |
| D>F / common | 0.4651 [0.3393, 0.6016] | +0.4651 [+0.3419, +0.599] | 139 |
| E>F / common | 5.297 [4.84, 5.766] | +5.297 [+4.862, +5.767] | 139 |
| F>E / common | 6.007 [5.556, 6.472] | +6.007 [+5.558, +6.461] | 139 |
| D>E>F / common | 5.432 [5.01, 5.87] | +5.432 [+5.018, +5.872] | 139 |
| E>D>F / common | 5.429 [5.008, 5.869] | +5.429 [+5.001, +5.861] | 139 |
| D>F>E / common | 6.041 [5.605, 6.487] | +6.041 [+5.608, +6.49] | 139 |
| D>Es>F>Es / common | 5.114 [4.719, 5.518] | +5.114 [+4.716, +5.513] | 139 |

## Contour and noise of the baseline itself

Baseline contour density 26 per 1000 flat px; baseline flat noise 1.43 PQ codes.

## Worst scenes per order

| Order | Metric | Scene (source, index) | Value |
|---|---|---|---|
| F | halo_overshoot_max | THE HUNGER GAMES - SUNRISE ON THE REAPIN, 47 | 0 |
| F | halo_overshoot_max | THE HUNGER GAMES - SUNRISE ON THE REAPIN, 46 | 0 |
| F | contour_density | THE BEEKEEPER 2 (2027) - Teaser Trailer , 18 | 133 |
| F | contour_density | SPIDER-MAN - BRAND NEW DAY (2026) - Fina, 2 | 95.6 |
| F | flicker_mean | THE HUNGER GAMES - SUNRISE ON THE REAPIN, 47 | 0 |
| F | flicker_mean | THE HUNGER GAMES - SUNRISE ON THE REAPIN, 46 | 0 |
| D>F / common | halo_overshoot_max | HEXED (2026) - Trailer [4K Ultra HD].mkv, 61 | 0.0151 |
| D>F / common | halo_overshoot_max | SPIDER-MAN - BRAND NEW DAY (2026) - Fina, 61 | 0.0139 |
| D>F / common | contour_density | THE BEEKEEPER 2 (2027) - Teaser Trailer , 18 | 133 |
| D>F / common | contour_density | HEXED (2026) - Trailer [4K Ultra HD].mkv, 52 | 106 |
| D>F / common | flicker_mean | SPIDER-MAN - BRAND NEW DAY (2026) - Fina, 61 | 1.01 |
| D>F / common | flicker_mean | THE BEEKEEPER 2 (2027) - Teaser Trailer , 18 | 0.985 |
| E>F / common | halo_overshoot_max | THE HUNGER GAMES - SUNRISE ON THE REAPIN, 36 | 74.6 |
| E>F / common | halo_overshoot_max | THE BEEKEEPER 2 (2027) - Teaser Trailer , 1 | 73.8 |
| E>F / common | contour_density | THE BEEKEEPER 2 (2027) - Teaser Trailer , 18 | 133 |
| E>F / common | contour_density | SPIDER-MAN - BRAND NEW DAY (2026) - Fina, 2 | 93.4 |
| E>F / common | flicker_mean | SPIDER-MAN - BRAND NEW DAY (2026) - Fina, 48 | 3.34 |
| E>F / common | flicker_mean | THE BEEKEEPER 2 (2027) - Teaser Trailer , 22 | 3.12 |
| F>E / common | halo_overshoot_max | THE BEEKEEPER 2 (2027) - Teaser Trailer , 18 | 65.9 |
| F>E / common | halo_overshoot_max | HEXED (2026) - Trailer [4K Ultra HD].mkv, 64 | 64.9 |
| F>E / common | contour_density | THE BEEKEEPER 2 (2027) - Teaser Trailer , 18 | 133 |
| F>E / common | contour_density | SPIDER-MAN - BRAND NEW DAY (2026) - Fina, 2 | 98.1 |
| F>E / common | flicker_mean | THE BEEKEEPER 2 (2027) - Teaser Trailer , 22 | 4.54 |
| F>E / common | flicker_mean | THE BEEKEEPER 2 (2027) - Teaser Trailer , 19 | 4.31 |
| D>E>F / common | halo_overshoot_max | THE HUNGER GAMES - SUNRISE ON THE REAPIN, 36 | 74.6 |
| D>E>F / common | halo_overshoot_max | THE BEEKEEPER 2 (2027) - Teaser Trailer , 1 | 73.8 |
| D>E>F / common | contour_density | THE BEEKEEPER 2 (2027) - Teaser Trailer , 18 | 133 |
| D>E>F / common | contour_density | HEXED (2026) - Trailer [4K Ultra HD].mkv, 52 | 106 |
| D>E>F / common | flicker_mean | SPIDER-MAN - BRAND NEW DAY (2026) - Fina, 48 | 3.45 |
| D>E>F / common | flicker_mean | THE BEEKEEPER 2 (2027) - Teaser Trailer , 22 | 3.12 |
| E>D>F / common | halo_overshoot_max | THE HUNGER GAMES - SUNRISE ON THE REAPIN, 36 | 74.6 |
| E>D>F / common | halo_overshoot_max | THE BEEKEEPER 2 (2027) - Teaser Trailer , 1 | 73.8 |
| E>D>F / common | contour_density | THE BEEKEEPER 2 (2027) - Teaser Trailer , 18 | 133 |
| E>D>F / common | contour_density | HEXED (2026) - Trailer [4K Ultra HD].mkv, 52 | 99.2 |
| E>D>F / common | flicker_mean | SPIDER-MAN - BRAND NEW DAY (2026) - Fina, 48 | 3.43 |
| E>D>F / common | flicker_mean | THE BEEKEEPER 2 (2027) - Teaser Trailer , 22 | 3.12 |
| D>F>E / common | halo_overshoot_max | THE BEEKEEPER 2 (2027) - Teaser Trailer , 18 | 65.9 |
| D>F>E / common | halo_overshoot_max | HEXED (2026) - Trailer [4K Ultra HD].mkv, 64 | 64.9 |
| D>F>E / common | contour_density | THE BEEKEEPER 2 (2027) - Teaser Trailer , 18 | 133 |
| D>F>E / common | contour_density | HEXED (2026) - Trailer [4K Ultra HD].mkv, 52 | 110 |
| D>F>E / common | flicker_mean | THE BEEKEEPER 2 (2027) - Teaser Trailer , 22 | 4.54 |
| D>F>E / common | flicker_mean | THE BEEKEEPER 2 (2027) - Teaser Trailer , 19 | 4.31 |
| D>Es>F>Es / common | halo_overshoot_max | THE BEEKEEPER 2 (2027) - Teaser Trailer , 1 | 53.4 |
| D>Es>F>Es / common | halo_overshoot_max | HEXED (2026) - Trailer [4K Ultra HD].mkv, 33 | 53.2 |
| D>Es>F>Es / common | contour_density | THE BEEKEEPER 2 (2027) - Teaser Trailer , 18 | 133 |
| D>Es>F>Es / common | contour_density | HEXED (2026) - Trailer [4K Ultra HD].mkv, 52 | 104 |
| D>Es>F>Es / common | flicker_mean | THE BEEKEEPER 2 (2027) - Teaser Trailer , 22 | 3.62 |
| D>Es>F>Es / common | flicker_mean | SPIDER-MAN - BRAND NEW DAY (2026) - Fina, 48 | 3.45 |

## CPU time per frame (float64 NumPy reference, seconds)

| Order | D | E_pre | F | E_post | Total |
|---|---|---|---|---|---|
| F | 0.00 | 0.00 | 12.44 | 0.00 | 12.44 |
| D>F / common | 1.45 | 0.00 | 13.08 | 0.00 | 14.94 |
| E>F / common | 0.00 | 2.63 | 13.18 | 0.00 | 16.22 |
| F>E / common | 0.00 | 0.00 | 13.05 | 2.91 | 16.44 |
| D>E>F / common | 1.45 | 2.57 | 12.78 | 0.00 | 17.19 |
| E>D>F / common | 1.46 | 2.59 | 12.98 | 0.00 | 17.43 |
| D>F>E / common | 1.48 | 0.00 | 12.80 | 2.85 | 17.60 |
| D>Es>F>Es / common | 1.40 | 2.50 | 11.96 | 2.68 | 18.96 |
