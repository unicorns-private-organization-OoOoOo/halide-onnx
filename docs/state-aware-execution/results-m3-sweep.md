# Matched-detail sweep (native chain, common budget, train stills)

Artifact metrics interpolated to equal achieved detail gain s2, per frame. Δ = F>E − E>F, paired over frames achieving the target in both orders; 95 % bootstrap CI.

| detail s2 | metric | E>F | F>E | Δ [95 % CI] | frames |
|---|---|---|---|---|---|
| 1.2 | halo_overshoot_p99 | 7.999 | 8.693 | +0.6941 [+0.4506, +0.9446] | 55 |
| 1.2 | flat_step_p99 | 7.627 | 9.555 | +1.928 [+1.586, +2.283] | 55 |
| 1.2 | contour_ref_s1 | 125.5 | 295.8 | +170.3 [+133.3, +208.7] | 54 |
| 1.2 | drift_lowpass_mad_nits | 0.1205 | 0.1892 | +0.06869 [+0.05441, +0.08302] | 55 |
| 1.2 | detail_orthogonal_s2 | 0.02626 | 0.01878 | -0.007476 [-0.01049, -0.004939] | 55 |
| 1.2 | max_channel_nits | 450.5 | 515.1 | +64.61 [+50.81, +79.27] | 55 |
| 1.3 | halo_overshoot_p99 | 14.15 | 14.94 | +0.7889 [+0.4384, +1.149] | 49 |
| 1.3 | flat_step_p99 | 7.638 | 10.15 | +2.513 [+2.041, +3.011] | 49 |
| 1.3 | contour_ref_s1 | 146.9 | 415.9 | +269 [+207.8, +330.2] | 48 |
| 1.3 | drift_lowpass_mad_nits | 0.183 | 0.2909 | +0.1079 [+0.08705, +0.1303] | 49 |
| 1.3 | detail_orthogonal_s2 | 0.05066 | 0.03661 | -0.01405 [-0.01828, -0.009972] | 49 |
| 1.3 | max_channel_nits | 465.9 | 575.2 | +109.3 [+86.67, +133] | 49 |
| 1.4 | halo_overshoot_p99 | 19.03 | 19.79 | +0.7581 [+0.2572, +1.345] | 32 |
| 1.4 | flat_step_p99 | 7.355 | 9.49 | +2.134 [+1.63, +2.677] | 32 |
| 1.4 | contour_ref_s1 | 193.4 | 520.8 | +327.4 [+243.7, +412.1] | 31 |
| 1.4 | drift_lowpass_mad_nits | 0.2926 | 0.4477 | +0.1552 [+0.1165, +0.1952] | 32 |
| 1.4 | detail_orthogonal_s2 | 0.06951 | 0.04243 | -0.02708 [-0.03565, -0.01991] | 32 |
| 1.4 | max_channel_nits | 470.3 | 624.8 | +154.5 [+122.4, +188.1] | 32 |

## Findings

- **At equal achieved detail, E>F beats F>E on every artifact metric except orthogonal energy.** All confidence intervals exclude zero.
- The largest gaps are fixed-reference contour severity (2.4–2.8× higher for F>E) and max channel (+65 to +155 nits).
- F>E has lower orthogonal energy (−0.007 to −0.027): its added detail is more parallel to the baseline texture. This is the only point in its favour.
- **Decision: E>F is the single order going forward.** F>E is kept only as an ablation.
- Coverage: 60 train stills. 55 frames reach detail gain 1.2 in both orders, 49 reach 1.3 and 32 reach 1.4. Run time was 24 min.
