# Regression gate for v4.x formation changes (research protocol)

> Study-specific research record, not the current RC training/release plan. See [../GOAL.md](../GOAL.md).
> The skin-LOOK review is paused; its A/B picks are not RC-v1 training targets, and completing this
> study is not a prerequisite for the intent-conditioned model or backend/UI integration.

Status: **APPROVED FOR RESEARCH ONLY, 2026-11-16**. User approved the full 30-window research screen
and a first GPU skin-LOOK ablation (current 0.86 versus off). This is not approval to ship a change.
Builds on the strength signal (`loupe-critic-direction.md` §1), damage-meter evidence
(`loupe-synthetic-damage-protocol.md`), and chroma-critic guard (`loupe-guard.md`).

## 1. Principle

A formation change is accepted only if it (a) wins a blind A/B against the current default and (b) does
not regress the fixed problem-clip set on the observer metrics or damage flags. The gate is a safety
envelope, not a preference model; the current v4 look stays the default until a change passes.

## 2. Fixed problem-clip set

The exact 30 source windows across 11 titles are pinned in `regression-gate-skin-look-ablation.json`.
It records source path, start, six-second window, crop, cadence, source file size/mtime, renderer SHA-256,
source-frame/skin-mask cache hashes, common settings, side difference, and the 12 metric frame indices.
All previous study windows are included: no selection by candidate outcome. Metadata/coverage and
historical issue tags are retained as evidence, not invented defect labels.

Baseline: GPU `D>J>V`, budget 1.6, AMP_MAX 1500, output peak 1000, LOOK 1.25, skin-LOOK 0.86 with
face detection, cadence 12, coverage limit 0.5, EMA 0.5; other options are explicit in the manifest.
Candidate: skin-LOOK 0.0, everything else identical (the renderer disables face work when it is off).
Historical research clean renders are NOT this baseline: they used mixed budget/AMP settings and
skin-LOOK off. Both study sides are newly rendered as continuous six-second 10-bit BT.2020/PQ videos.
Sampling for metrics is separate from human review. Changing this set or renderer requires a new study.

## 3. Metrics (per clip, current vs candidate)

- **Strength** (validated): `p999_stops`, `over203_fraction`, `mean_ratio` — highlights must land above
  diffuse white without overshoot.
- **Damage meters**: halo, banding (CAMBI), skin_hue_drift, skin_chroma_excess, new_clipping,
  shadow_crush — thresholds/definitions frozen in the meters protocol. Hard flags default to the
  synthetic-validated set **new_clipping, shadow_crush, skin_hue_drift, skin_chroma_excess**; halo/banding
  (confounded with shadow/clipping damage) are reported-only until decoupled.
- **Chroma guard**: global/skin visibility peak, radial growth, hue change (nominal critic; ranking
  signal, not a verdict). Regression flag: candidate peak > default × (1 + 0.10) — a *relative*
  tolerance, since the critic is uncalibrated (model units, not JNDs).
- All measured against the same source window/crop/peak; serial G:, BelowNormal, C: outputs.

## 4. Research decision rule

1. Offline comparison must cover all 30 expected keys, with matching manifest, media hashes, and
   baseline identity; missing or stale data is incomplete, never a pass. Existing new hard flags,
   strength-band excursions (0..1 stops, worsening tolerance 0.1), and relative chroma-peak increases
   above 10% are reported as research-screen triggers. They are not observer-certified rejection limits.
2. Blind A/B: 30 randomized A/B-labelled pairs, equal duration/crop/player settings. Record A, B, same,
   or skip, preference strength, and issue tags. Skips are not ties and must be revisited for completeness.
   Report wins/losses/ties and title-level mean preference (candidate +1, default -1, tie 0), with a
   seeded 10,000-draw title bootstrap. Preference support requires the lower 95% bound above zero;
   the small reused title set remains development evidence. No partial-rating preference conclusions.
3. Both metric and preference outcomes inform the next decision. No result automatically authorizes
   a default change; shipping remains subject to explicit user approval and appropriate held-out checks.

## 5. Out of scope

Preference modelling (the joint results showed linear ceiling); observer certification of the critic;
temporal pumping (separate protocol). The gate reuses validated measures; it does not create new ones.

## 6. Dependencies / sequencing

Run after the synthetic-damage validation (so the hard-flag meters are known) and the guard tool run.
The blind A/B needs the user; the metric regression check can run autonomously first.