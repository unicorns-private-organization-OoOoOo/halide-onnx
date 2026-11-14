# Loupe synthetic damage: results

Status: **pending redo measure/analyze** — numbers filled after the pipeline completes. The first
measure's damaged results were discarded (planar layout bug, Amendment 2); renders regenerated with
the fixed encoder and re-measured.
Protocol: `loupe-synthetic-damage-protocol.md` (Amendments 1–2). Tool: `tools/state_aware/loupe_damage.py`.
Data: `cmake-build-director/loupe-damage/{pairs.jsonl,analysis.json,report.md}`.

## Generation
- 6 families × 5 levels × 30 shots (skin families on the skin-bearing shots only); single-encode
  injection on pre-encode raw frames; masks at the 203-nit meter convention (Amendment 1).
- Damaged renders regenerated after the planar layout fix (Amendment 2): `codes_to_raw` now emits
  `gbrp16le` planar bytes; preflight `encode_roundtrip` guard passes; injections realize correctly.
- Identity control JOD 10; round-trip/alignment/determinism/injection-tolerance preflight pass.

## 1. Visibility monotonicity
Per-family JOD and region p99 by level (L0–L4); JOD must fall and region p99 rise with level.
Local families gate JOD < 9.6; global-exposure families (new_clipping, shadow_crush) gate
region_p99 > 0.05. Report the crossing level (first visibly-damaged level) per family.

## 2. Detection (target meter on visible damaged pairs)
Per-family target-meter flag rate by level on the visibility-gated pairs, with title-bootstrap 95%
CI; monotonicity and the saturation level (first level at 100% detection).

## 3. Specificity
Target-meter flag rate on clean pairs (false alarms) and on other families' visible pairs
(cross-talk), with CIs; a validated meter must stay ≤ 0.10 on both.

## 4. Real-anchor consistency
False-alarm rates on the usable real renders vs the stored loupe-meters results, plus the v10
overshoot case; the synthetic verdict is contradicted if the anchor is inconsistent.

## 5. Verdicts
Per meter: validated-on-synthetic / not-validated / contradicted, with the detection/specificity/anchor
evidence. Synthetic-detection claim only — no shipped gate.

## Caveats
- new_clipping realized 0.0 on dark shots → excluded by visibility gate, not meter misses.
- Synthetic-detection claim only; no observer certification, no shipped gate.
- Mask-scale convention fixed (Amendment 1); halo tolerance relative (meter p99 ≈ 0.75×δ).
- Planar layout bug fixed (Amendment 2); first-pass damaged results discarded, not reported.