# Loupe guard: per-shot chromatic-visibility results

Status: **pending score/analyze completion** — skeleton; numbers filled after the run.
Design: `loupe-guard.md`. Tool: `tools/state_aware/loupe_guard.py`. Data:
`cmake-build-director/loupe-guard/{score/*.json,analysis.json,report.md}`.

## What this measures
Source → clean `D>J>V` render chromatic change, scored by the chroma-critic probe on absolute-linear
BT.2020 RGB (source γ2.4→2020×203 nit; render PQ-decoded), representative frame 72, YuNet skin mask.
Global + skin visibility/radial/hue. **Nominal/uncalibrated config: peaks are model units, not JNDs.**

## Summary
<!-- shots scored / errors; model-visible global vs skin counts; any-exceedance counts; skin coverage -->

## Global / skin distributions
<!-- visibility peak, radial signed, hue chord percentiles (from report.md) -->

## Per-shot highlights
<!-- shots with largest global / skin chromatic change -->

## Interpretation
- The guard quantifies how much chromatic change the conversion introduces per shot, and whether it
  concentrates on skin — a ranking/guard signal for the scene-director, not a verdict.
- High peaks are expected (HDR conversion expands chroma); the radial-vs-hue split and global-vs-skin
  contrast are the meaningful signals.
- Coarse-λ masking limitation applies (`chroma-synthetic-results.md`); single representative frame (not
  temporal).