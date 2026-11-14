# Loupe synthetic damage: results

Status: **pending measure/analyze** — skeleton; numbers filled after the pipeline completes.
Protocol: `loupe-synthetic-damage-protocol.md` (Amendment 1). Tool: `tools/state_aware/loupe_damage.py`.
Data: `cmake-build-director/loupe-damage/{pairs.jsonl,analysis.json,report.md}`.

## Generation
- 6 families × 5 levels × 30 shots (skin families on the 4 skin shots only); single-encode injection on
  pre-encode raw frames; masks at the 203-nit meter convention (Amendment 1).
- halo/banding/shadow_crush regenerated after the mask-scale fix; skin/new_clipping kept.
- Identity control JOD 10; round-trip/alignment/determinism preflight pass.

## 1. Visibility monotonicity
<!-- per-family JOD/region p99 by level; crossing level; local families gate JOD<9.6, global-exposure
     families (new_clipping, shadow_crush) gate region_p99>0.05 -->

## 2. Detection (target meter on visible damaged pairs)
<!-- per-family detection rate by level, title-bootstrap CI; saturation level (saturates_at) -->

## 3. Specificity
<!-- clean flag rate + cross-family flag rates -->

## 4. Real-anchor consistency
<!-- false-alarm rates on the 44 usable real renders vs stored loupe-meters results; v10 case -->

## 5. Verdicts
<!-- per meter: validated-on-synthetic / not-validated / contradicted; synthetic-detection claim only -->

## Caveats
- new_clipping realized 0.0 on dark shots → excluded by visibility gate, not meter misses.
- Synthetic-detection claim only; no observer certification, no shipped gate.
- Mask-scale convention fixed (Amendment 1); halo tolerance relative (meter p99 ≈ 0.75×δ).