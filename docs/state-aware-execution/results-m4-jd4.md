# M4: D@4 deband combined with the joint E rule (JD4, g_max 3.5)

## Findings
- **JD4 = D@4 deband + slope- and headroom-aware E.** The effects add: all of D@4's contour and flat-step reduction plus all of J's drift and peak reduction, at equal reach (n = 42 / 34 / 31).
- Against E>F at matched detail:

  | | Contour S1 | Drift (nits) | Max channel (nits) |
  |---|---|---|---|
  | 1.2 | −70 | −0.027 | −9 |
  | 1.3 | −90 | −0.038 | −12 |
  | 1.4 | −109 | −0.045 | −18 |

  Halo −0.18 at 1.2 and neutral above. Orthogonal energy unchanged. CIs exclude zero for contour, drift, max channel and budget.
- **Decision:** JD4 is the analytic joint baseline. A learned controller must beat **JD4**, not just D@4 with fixed E. D@4>E>F stays as the fixed-chain comparator.

## Visual check (crops, `tools/state_aware/crops.py`; sheets in `G:\state-aware\checks\m4-crops\`)
Six frames where D@4 cut contour severity most, one per title, PQ-encoded to 8-bit (dim, not a true HDR view).
- **Hexed s32:** D@4 visibly softens low-contrast bark and out-of-focus texture compared with E>F. Some of what the contour metric counts as banding is real soft texture.
- **Spider-Verse s18:** D@4 erases a deliberate halftone dot pattern in the dark area that E>F keeps. That is a loss of intended art, not deband.
- **Verdict:** D@4's metric win is partly bought by removing genuine low-contrast texture. Grain loss is fine; halftone and soft-texture loss probably is not. D@4 needs a texture guard, or a weaker floor of about 3 with band confidence. It goes to the user for a visual decision before it is frozen as the comparator.

---


Δ = family − fixed-gain E>F, paired over frames reaching the target in both; 95 % bootstrap CI.

## detail_gain_s2 = 1.2

| metric | E>F | Δ D>E>F@4 | Δ JD4@3.5 |
|---|---|---|---|
| halo_overshoot_p99 | 9.107 | -0.0208 [-0.049, +0.000708] n=42 | -0.18 [-0.396, -0.00894] n=42 |
| flat_step_p99 | 6.92 | -3.31 [-4.11, -2.54] n=39 | -3.31 [-4.11, -2.54] n=39 |
| contour_ref_s1 | 84.77 | -69.3 [-107, -38.1] n=34 | -69.5 [-109, -38.3] n=34 |
| contour_ref_s2 | 464.8 | -392 [-642, -206] n=34 | -393 [-636, -202] n=34 |
| flat_noise | 1.326 | -1.24 [-1.52, -0.977] n=29 | -1.24 [-1.53, -0.974] n=29 |
| drift_lowpass_mad_nits | 0.1105 | -0.00015 [-0.000839, +0.000349] n=42 | -0.0273 [-0.0402, -0.0165] n=42 |
| detail_orthogonal_s2 | 0.07366 | +8.47e-05 [+1.32e-05, +0.000188] n=42 | -1.66e-05 [-0.0023, +0.0023] n=42 |
| max_channel_nits | 353.8 | +0.0878 [-0.0254, +0.252] n=42 | -9.12 [-17.7, -1.81] n=42 |
| budget_use | 0.7051 | -0.000853 [-0.00163, -0.000239] n=42 | -0.00673 [-0.012, -0.00284] n=42 |

## detail_gain_s2 = 1.3

| metric | E>F | Δ D>E>F@4 | Δ JD4@3.5 |
|---|---|---|---|
| halo_overshoot_p99 | 14.13 | -0.0302 [-0.0879, +0.0077] n=34 | -0.038 [-0.254, +0.176] n=34 |
| flat_step_p99 | 7.38 | -3.34 [-4.14, -2.56] n=31 | -3.35 [-4.13, -2.61] n=31 |
| contour_ref_s1 | 112.3 | -89.6 [-141, -48.1] n=27 | -90.1 [-140, -46.9] n=27 |
| contour_ref_s2 | 646.4 | -519 [-844, -250] n=27 | -522 [-873, -249] n=27 |
| flat_noise | 1.329 | -1.24 [-1.53, -0.97] n=24 | -1.24 [-1.53, -0.969] n=24 |
| drift_lowpass_mad_nits | 0.1741 | -0.000152 [-0.00033, +1.95e-05] n=34 | -0.0383 [-0.0589, -0.0211] n=34 |
| detail_orthogonal_s2 | 0.1004 | +1.96e-06 [-0.000136, +0.000105] n=34 | -0.00132 [-0.00597, +0.00324] n=34 |
| max_channel_nits | 371.1 | -0.00312 [-0.0919, +0.0582] n=34 | -12.4 [-26, -0.884] n=34 |
| budget_use | 0.6651 | -0.00114 [-0.0021, -0.000323] n=34 | -0.00945 [-0.0168, -0.00402] n=34 |

## detail_gain_s2 = 1.4

| metric | E>F | Δ D>E>F@4 | Δ JD4@3.5 |
|---|---|---|---|
| halo_overshoot_p99 | 21.33 | -0.00735 [-0.0308, +0.0127] n=31 | +0.0405 [-0.2, +0.305] n=31 |
| flat_step_p99 | 7.795 | -3.44 [-4.27, -2.62] n=28 | -3.45 [-4.26, -2.62] n=28 |
| contour_ref_s1 | 145.3 | -110 [-173, -58.6] n=24 | -109 [-168, -60.6] n=24 |
| contour_ref_s2 | 875.4 | -660 [-1.08e+03, -337] n=24 | -662 [-1.08e+03, -336] n=24 |
| flat_noise | 1.313 | -1.22 [-1.54, -0.938] n=21 | -1.22 [-1.53, -0.93] n=21 |
| drift_lowpass_mad_nits | 0.2227 | -0.000253 [-0.0005, -2.78e-05] n=31 | -0.0452 [-0.0702, -0.0241] n=31 |
| detail_orthogonal_s2 | 0.148 | -2.71e-05 [-0.000286, +0.000161] n=31 | -0.00339 [-0.00863, +0.000688] n=31 |
| max_channel_nits | 377.5 | +0.00106 [-0.124, +0.0904] n=31 | -17.7 [-35.2, -2.82] n=31 |
| budget_use | 0.6673 | -0.00137 [-0.00262, -0.000427] n=31 | -0.0116 [-0.0198, -0.00526] n=31 |

## Detail reach (fraction of frames whose sweep spans each target)

| family | 1.2 | 1.3 | 1.4 |
|---|---|---|---|
| E>F | 0.64 | 0.52 | 0.47 |
| D>E>F@4 | 0.64 | 0.52 | 0.47 |
| JD4@3.5 | 0.64 | 0.52 | 0.47 |

## Update: title-clustered confidence intervals
The intervals above resample frames. Frames from the same title (≈3 per title) are correlated, so those intervals overstate precision. `joint_sweep.py` now resamples titles; the regenerated reports are in `G:\state-aware\runs\m4-deband-floor\report.md` and `m4-jd4\report.md` (cells show n = frames/titles).

**Conclusions are unchanged:**
- D@4 contour S1 −69 [−115, −35] / −90 [−152, −44] / −110 [−182, −55].
- JD4 drift −0.027 [−0.041, −0.016] / −0.038 [−0.060, −0.021] / −0.045 [−0.072, −0.024] nits.
- JD4 max channel −9 [−17, −3] / −12 [−22, −4] / −18 [−33, −4] nits.

**One weakening:** J's halo gain at detail 1.2 is borderline, −0.15 [−0.31, +0.005] in the D@4 run and −0.18 [−0.39, −0.01] in the JD4 run. Treat it as not established.
