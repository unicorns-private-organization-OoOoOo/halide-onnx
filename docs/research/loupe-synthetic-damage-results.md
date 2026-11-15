# Loupe synthetic damage: results

Protocol: `loupe-synthetic-damage-protocol.md` (Amendments 1–3). Tool: `tools/state_aware/loupe_damage.py`.
Data: `cmake-build-director/loupe-damage/{pairs.jsonl,analysis.json,report.md}`. 680 pair records over
30 shots, seed 202611151. Identity control JOD 10 on all clean pairs. Real anchor consistent.
First-pass damaged results were discarded (planar layout bug, Amendment 2); new_clipping was then
repaired (inverted injection, Amendment 3) and its 120 pairs regenerated + re-measured. These are the
final results (preflight `encode_roundtrip` + `clipping_sanity` guards pass).

## Verdicts (synthetic-detection claim only; no shipped gate)

| meter | verdict | why |
|---|---|---|
| skin_hue_drift | **validated-on-synthetic** | monotone, top 1.00, clean 0.000, cross-talk 0.034 |
| skin_chroma_excess | **validated-on-synthetic** | monotone, top 1.00, clean 0.000, cross-talk 0.010 |
| new_clipping | **validated-on-synthetic** | monotone (L2 0.07 → L3 0.77 → L4 0.87), clean 0.000, cross-talk 0.000 |
| shadow_crush | **validated-on-synthetic** | monotone (L2 0.45 → L3 1.00), clean 0.000, cross-talk 0.000 |
| halo | not-validated | non-monotone detection; cross-talk 0.722 (fires on shadow_crush 0.94, new_clipping 0.56) |
| banding | not-validated | non-monotone; top 0.44; cross-talk 0.815 (fires on shadow_crush 1.00, new_clipping 0.81) |

## 1. Visibility monotonicity (all families JOD- and p99-monotone)

| family | gate | L0 | L1 | L2 | L3 | L4 | crossing |
|---|---|---|---|---|---|---|---|
| halo | JOD<9.6 | 10.00 | 9.97 | 9.92 | 9.75 | 9.28 | L4 |
| banding | JOD<9.6 | 10.00 | 9.99 | 9.97 | 9.89 | 9.58 | L4 |
| skin_hue | JOD<9.6 | 10.00 | 9.99 | 9.99 | 9.96 | 9.83 | none |
| skin_chroma | JOD<9.6 | 10.00 | 9.98 | 9.94 | 9.81 | 9.56 | L4 |
| new_clipping | region_p99>0.05 | 10.00 | 8.37 | 6.85 | 5.48 | 3.92 | L1 |
| shadow_crush | region_p99>0.05 | 10.00 | 9.60 | 8.85 | 7.96 | 6.71 | L1 |

skin_hue stays near-invisible even at L4 (JOD 9.83); its detection rests on the few visible pairs.

## 2. Detection (target meter on visible pairs, title-bootstrap 95% CI)

| family | L1 | L2 | L3 | L4 | monotone |
|---|---|---|---|---|---|
| halo | — | 1.00 (n=1) | 0.50 (n=4) | 0.92 (n=25) | no |
| banding | — | — | 1.00 (n=5) | 0.44 (n=16) | no |
| skin_hue | 0.00 (n=1) | — | — | 1.00 (n=2) | yes |
| skin_chroma | — | — | 1.00 (n=2) | 1.00 (n=4) | yes |
| new_clipping | 0.00 (n=30) | 0.07 (n=30) | 0.77 (n=30) | 0.87 (n=30) | yes |
| shadow_crush | 0.00 (n=29) | 0.45 (n=29) | 1.00 (n=29) | 1.00 (n=29) | yes |

new_clipping is visible on all 30 shots at every level; detection grades cleanly from sub-threshold
(L1) to 0.87 (L4) after the rank-selection clip-to-peak repair.

## 3. Specificity (clean / other-family visible flag rate)

| meter | clean | other-family |
|---|---|---|
| halo | 0.000 | 0.722 |
| banding | 0.000 | 0.815 |
| skin_hue_drift | 0.000 | 0.034 |
| skin_chroma_excess | 0.000 | 0.010 |
| new_clipping | 0.000 | 0.000 |
| shadow_crush | 0.000 | 0.000 |

All meters are clean-specific (0 false alarms on clean). halo/banding fail cross-family specificity:
they fire on shadow_crush (0.94 / 1.00) and new_clipping (0.56 / 0.81) — darkening and clipping create
halo-like overshoot and banding-like flats, so these meters confound luminance damage with their target.
The skin meters pick up slight cross-talk from new_clipping pairs (skin_hue 9/120, skin_chroma 3/120),
raising their other-family rates to 0.034 / 0.010 — still ≤0.10, so both remain validated.

## 4. Real-anchor consistency — consistent (True)

Real usable flag rates match stored loupe-meters exactly: new_clipping 0.045, shadow_crush 0.000,
skin_hue_drift 0.091, skin_chroma_excess 0.000. All three v10 overshoot cases fire skin_hue_drift (match).

## Interpretation
- **Trustworthy synthetic detectors (4):** skin_hue_drift, skin_chroma_excess, new_clipping, shadow_crush
  — monotone, specific, anchor-consistent. These are the regression gate's default hard damage flags.
- **Confounded (2):** halo and banding meters respond to shadow_crush and new_clipping. Use them as
  reported diagnostics, not hard flags, until decoupled from luminance damage.
- **new_clipping repaired (Amendment 3):** the original injection clamped highlights *down* below the
  clean peak (a no-op); the fix pushes the top fraction of pixels up to the 1000-nit clip point via
  exact rank selection, giving the graded detection curve above. The meter was anchor-consistent throughout.
- The skin families rest on few visible pairs (skin shots only; skin_hue near-invisible), so their CIs
  are wide despite point estimates of 1.00.

## Caveats
- Synthetic-detection claim only; no observer certification, no shipped gate.
- Mask-scale convention fixed (Amendment 1); halo tolerance relative (meter p99 ≈ 0.75×δ).
- Planar layout bug fixed (Amendment 2); first-pass damaged results discarded, not reported.
- new_clipping injection repaired (Amendment 3); 120 pairs regenerated + re-measured, others unchanged.