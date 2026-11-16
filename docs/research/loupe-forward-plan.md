# Loupe forward plan — synthetic data → meters → gate → formations

Tracking doc. Ties together the research `.md`s and the live TODO list. Updated 2026-11-16.

## Goal (why the synthetic data exists)
Test whether damage meters detect controlled defects without confusing intended changes for damage.
Synthetic evidence supports a research critic for scene-director choices and the regression gate;
it does not certify perceptual quality or authorize replacing the default look.

Chain: **synthetic damage → validate meters → regression gate → safely test v4.x formations → ship.**

The intended scene-director loop (`loupe-architecture.md`, `loupe-critic-direction.md`) combines a
setting prior plus measured HDR strength ("bright enough") with defect/visibility evidence
("not damaged"). Synthetic interventions supply known damage examples for testing, and potentially
later training, that critic. They do not supply aesthetic preferences, prove that the clean look is
ideal, or make visible change synonymous with bad change. Candidate settings and human preference
remain separate. This phase tests the measuring tools before relying on them to guide the director.

Boundaries (`loupe-synthetic-damage-protocol.md` §1):
- Synthetic alone cannot validate a gate (synthetic-to-authentic gap). The 92 real ratings can check
  false alarms and a few corroborated defects, not statistically validate each damage family
  (`loupe-meters-protocol.md` §1).
- "Validated-on-synthetic" is the existing experiment's label: monotone detection + specificity +
  anchor-consistency. Reusing these shots is development evidence, not a new held-out exam.
- The synthetic data is not for rating media or tuning the converter directly.

## Current status
- **Prior synthetic verdicts (4):** skin_hue_drift, skin_chroma_excess, new_clipping, shadow_crush —
  existing gate hard flags, unchanged here. See `loupe-synthetic-damage-results.md` for the scope.
- **Meters confounded (2):** halo, banding — fire on shadow_crush (0.94/1.00) and new_clipping
  (0.56/0.81); reported-only until decoupled.
- **Regression gate:** approved for research only on 2026-11-16. Exact 30-window/11-title inventory,
  source/cache identities, baseline settings, and renderer hash are frozen in
  `regression-gate-skin-look-ablation.json`. No automatic shipping or default change is authorized.
- Fixes logged: Amendment 1 (mask scale), 2 (planar layout), 3 (new_clipping inverted injection).
- **Bounded decoupling complete:** the scalar halo reference and widened CAMBI range have partial
  diagnostic benefits but fail nuisance separation. Stopped at controls; no film rerun or promotion.
  Evidence: `loupe-decoupling-results.md` and synthetic-damage Amendment 4.

## Forward TODOs
### A. Halo/banding decoupling — bounded (complete; candidates rejected)
1. [x] Diagnose the implementations: `metrics.halo`, `loupe_meters.cambi/frame_meters`, and
   `loupe_damage.flagged`. Halo compares to an unchanged baseline envelope; synthetic flags use
   `>0` although the meters protocol declares both meters unthresholded. CAMBI full-reference is
   a nonnegative score difference, not a damage-family classifier. Physical cross-talk is not yet proven.
2. [x] Freeze one candidate per meter in `loupe-decoupling-protocol.md`: scalar-exposure-adjusted
   halo reference and fixed CAMBI contrast-range expansion. No replacement gate or learned model.
3. [x] Run the complete control stage: 19 halo and 13 CAMBI controls. Both candidates failed the
   declared nuisance-separation requirements. Applied the stop rule; the conditional 30-shot
   comparison was **not entered**, and no thresholds or criteria were changed to rescue a pass.
4. [x] Keep halo/banding reported-only. No converter or gate-default change. Independent authentic
   or held-out evidence would still be needed before any future hard-gate promotion.

### B. Regression gate readiness
- [x] Freeze exact clip IDs, windows, crop, display target, and baseline identity in the study manifest.
- [x] User approved the research screen and the first skin-LOOK ablation (0.86 versus off).
  This is research approval, not approval of a release gate or candidate promotion.

### C. Candidate formation test — needs user blind A/B
- [x] Select the GPU skin-LOOK ablation and pin the existing renderer/default settings.
- [x] Render all 30 continuous six-second pairs; verify BT.2020/PQ, frame counts and provenance.
- [x] Run the complete offline metric screen and seal the blinded mpv HDR review set. Outcome:
  30/30 compared, zero missing, four nominal chroma-peak triggers; no new hard flags or strength triggers.
  Viewer controls verified with a no-save preview and an isolated player without the local ReShade hook.
- [ ] **BLOCKED ON USER — not complete:** supply all 30 A/B/tie judgments (last checked: 0/30).
  Skips remain incomplete. Run the review command in `regression-skin-look-ablation.md`; resume with
  the same command. The assistant must not supply preference judgments.
- [ ] **BLOCKED ON COMPLETE RATINGS — not complete:** analyze the full review and present the
  ship/keep-default decision for explicit user approval. Keep the current default until that decision.

Automated preparation is complete. These two human-dependent follow-ups remain here, unchecked,
rather than in the agent's active automation queue. Resume analysis when the user reports the review
finished or provides new judgments; do not repeatedly poll or generate substitute ratings.

## Source docs
- `loupe-decoupling-protocol.md`, `loupe-decoupling-results.md`
- `loupe-synthetic-damage-protocol.md` (+ Amendments 1–4), `loupe-synthetic-damage-results.md`
- `regression-gate-protocol.md`, `loupe-guard.md`, `loupe-guard-results.md`
- `loupe-meters-protocol.md`, `loupe-critic-direction.md`, `session-2026-11-15.md`, `../ROADMAP.md` §1