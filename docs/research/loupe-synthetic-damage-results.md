# Loupe synthetic damage: results

Protocol: `loupe-synthetic-damage-protocol.md` (Amendments 1–2). Tool: `tools/state_aware/loupe_damage.py`.
Data: `cmake-build-director/loupe-damage/{pairs.jsonl,analysis.json,report.md}`. 680 pair records over
30 shots, seed 202611151. Identity control JOD 10 on all clean pairs. Real anchor consistent.
First-pass damaged results were discarded (planar layout bug, Amendment 2); these are the regenerated,
re-measured results (preflight `encode_roundtrip` + live damaged-pair check passed).

## Verdicts (synthetic-detection claim only; no shipped gate)

| meter | verdict | why |
|---|---|---|
| skin_hue_drift | **validated-on-synthetic** | monotone detection, top 1.00, clean 0.000, cross-talk 0.005 |
| skin_chroma_excess | **validated-on-synthetic** | monotone, top 1.00, clean 0.000, cross-talk 0.000 |
| shadow_crush | **validated-on-synthetic** | monotone (L2 0.45 → L3 1.00), clean 0.000, cross-talk 0.000 |
| halo | not-validated | non-monotone detection; cross-talk 0.762 (fires on shadow_crush 0.94) |
| banding | not-validated | non-monotone; top 0.44; cross-talk 0.809 (fires on shadow_crush 1.00) |
| new_clipping | not-validated | injection inverted (clamps highlights down, not to clip); top 0.00 |

## 1. Visibility monotonicity (all families JOD- and p99-monotone)

| family | gate | L0 | L1 | L2 | L3 | L4 | crossing |
|---|---|---|---|---|---|---|---|
| halo | JOD<9.6 | 10.00 | 9.97 | 9.92 | 9.75 | 9.28 | L4 |
| banding | JOD<9.6 | 10.00 | 9.99 | 9.97 | 9.89 | 9.58 | L4 |
| skin_hue | JOD<9.6 | 10.00 | 9.99 | 9.99 | 9.96 | 9.83 | none |
| skin_chroma | JOD<9.6 | 10.00 | 9.98 | 9.94 | 9.81 | 9.56 | L4 |
| new_clipping | region_p99>0.05 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 | none |
| shadow_crush | region_p99>0.05 | 10.00 | 9.60 | 8.85 | 7.96 | 6.71 | L1 |

skin_hue stays near-invisible even at L4 (JOD 9.83); its detection rests on the few visible pairs.

## 2. Detection (target meter on visible pairs, title-bootstrap 95% CI)

| family | L1 | L2 | L3 | L4 | monotone |
|---|---|---|---|---|---|
| halo | — | 1.00 (n=1) | 0.50 (n=4) | 0.92 (n=25) | no |
| banding | — | — | 1.00 (n=5) | 0.44 (n=16) | no |
| skin_hue | 0.00 (n=1) | — | — | 1.00 (n=2) | yes |
| skin_chroma | — | — | 1.00 (n=2) | 1.00 (n=4) | yes |
| new_clipping | — | 0.00 (n=1) | 0.00 (n=6) | 0.00 (n=11) | no |
| shadow_crush | 0.00 (n=29) | 0.45 (n=29) | 1.00 (n=29) | 1.00 (n=29) | yes |

## 3. Specificity (clean / other-family visible flag rate)

| meter | clean | other-family |
|---|---|---|
| halo | 0.000 | 0.762 |
| banding | 0.000 | 0.809 |
| skin_hue_drift | 0.000 | 0.005 |
| skin_chroma_excess | 0.000 | 0.000 |
| new_clipping | 0.000 | 0.000 |
| shadow_crush | 0.000 | 0.000 |

All meters are clean-specific (0 false alarms on clean). halo/banding fail cross-family specificity:
they fire on shadow_crush (0.94 / 1.00) and each other — darkening creates halo-like overshoot and
banding-like flats, so these meters confound shadow damage with their nominal target.

## 4. Real-anchor consistency — consistent (True)

Real usable flag rates match stored loupe-meters exactly: new_clipping 0.045, shadow_crush 0.000,
skin_hue_drift 0.091, skin_chroma_excess 0.000. All three v10 overshoot cases fire skin_hue_drift (match).

## Interpretation
- **Trustworthy synthetic detectors:** skin_hue_drift, skin_chroma_excess, shadow_crush — monotone,
  specific, anchor-consistent. These can serve as hard damage flags in the regression gate.
- **Confounded:** halo and banding meters are not specific — they respond to shadow_crush. Use them as
  reported diagnostics, not hard flags, until decoupled from luminance damage.
- **Inverted injection:** new_clipping scales highlights *down* to `val`∈{1000,800,600,400} nits
  (`nits*val/y` for `y>val`), pushing them away from the 995-nit near-peak threshold instead of up to
  the clip point — so the meter never fires (top 0.00). Repair = flip the injection to drive highlights
  to the clip point, regenerate the 120 pairs, re-measure. The meter itself is anchor-consistent.
- The skin families rest on few visible pairs (skin shots only; skin_hue near-invisible), so their CIs
  are wide despite point estimates of 1.00.

## Caveats
- Synthetic-detection claim only; no observer certification, no shipped gate.
- new_clipping realized 0.0 on dark shots → excluded by visibility gate, not meter misses.
- Mask-scale convention fixed (Amendment 1); halo tolerance relative (meter p99 ≈ 0.75×δ).
- Planar layout bug fixed (Amendment 2); first-pass damaged results discarded, not reported.