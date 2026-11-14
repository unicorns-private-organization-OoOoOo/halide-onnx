# Loupe guard: per-shot chromatic-visibility results

Design: `loupe-guard.md`. Tool: `tools/state_aware/loupe_guard.py`. Data:
`cmake-build-director/loupe-guard/{score/*.json,analysis.json,report.md}`. **30/30 shots scored, 0 errors.**

## What this measures
Source → clean `D>J>V` render chromatic change, scored by the chroma-critic probe on absolute-linear
BT.2020 RGB (source γ2.4→2020×203 nit; render PQ-decoded), representative frame 72, YuNet skin mask.
**Nominal/uncalibrated config: peaks are model units, not JNDs.**

## Summary
- Model-visible chromatic change (peak ≥ 1): **global 30/30**, **skin 5/30** (the skin-bearing shots).
- All global profiles `all_suprathreshold`; skin measured on 5 shots (25 unavailable = no skin).
- Skin mask fraction: median 0, p90 0.034, max 0.115.

## Distributions (median [p25, p75], n=30 global / n=5 skin)

| metric | global | skin |
|---|---|---|
| visibility peak | 234.8 [174.4, 320.3] | 151.4 [146.8, 191.0] |
| exceedance fraction | 1.000 | 1.000 |
| radial signed_mean | +0.011 [0.007, 0.016] | +0.026 [0.019, 0.027] |
| radial regularized_log | 0.128 | 0.181 |
| hue chord_mean | 0.001 | 0.002 |
| hue reliable_angle (rad) | 0.025 | 0.016 |
| hue absolute_difference | 0.011 | 0.026 |

Global peak range 69.8–1063.6; skin peak range 64.1–272.0.

## Interpretation
- **The conversion is saturation-dominant and hue-preserving.** Radial growth (+0.011 global) vastly
  exceeds hue chord (0.001); the reliable hue angle is ~1.4°. The converter expands chroma without
  rotating hue — exactly the radial-only expansion the roadmap wants (#29).
- **Skin is boosted more than the global average** (radial +0.026 vs +0.011) with no hue shift — the
  skin-LOOK signature. The guard separates skin from global, so a skin-specific chroma budget can be
  monitored per shot.
- Every shot shows model-visible chromatic change; the guard's value is the **per-shot magnitude and the
  radial-vs-hue / global-vs-skin split**, a ranking signal for the scene-director, not a verdict.

## Caveats
- Nominal/uncalibrated critic: absolute peaks are model units. The qualitative split is the signal.
- Single representative frame (not temporal); coarse-λ masking limitation (`chroma-synthetic-results.md`).
- Visibility ≠ undesirability: a visible saturation boost can be desirable. No rejection boundary here.