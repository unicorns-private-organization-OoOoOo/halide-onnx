# First SD-net RC — supporting Loupe work and forward plan

> Archived 2026-11-16. Superseded by [the current SD-net RC goal](../../GOAL.md).
> Original location: `docs/research/loupe-forward-plan.md`. This snapshot includes superseded
> display-context and preference-supervision proposals. Its TODOs are not active. Bare research
> document names below refer to the original `docs/research/` directory, unless explicitly linked.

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

## Primary delivery priority (user clarified 2026-11-16)

Deliver the first usable SD-net release candidate connected to the converter backend and UI, then
iterate by replacing compatible model packages. Loupe, synthetic validation, and the current A/B are
supporting evidence, not a requirement to perfect every meter before integration. No additional
halo/banding search or higher-capacity preference-model work is the next default action.

The model must receive explicit user intent and relevant display context beyond frame/shot content;
it should not have to infer what the user wants from pixels. Freeze semantics, units, normalization,
supported intent ranges, and hard limits before collecting training examples. Merely appending an
unused intent vector is not conditioning: training and evaluation must exercise those inputs.
Hard display/output limits and temporal safeguards remain enforced by the backend, not discretionary
model suggestions. Existing Halide AOT graph/operator constraints still apply to packaged models.

The prepared skin-LOOK ablation tests one conversion choice; it is not a trained SD-net and cannot
teach every user-intent control. No RC performance or preference claim is implied by its completion.

Existing scaffolding is not an RC: `sd_net.py` already implements a small feature-grid-to-LOOK
network and ONNX export. The earlier trained model was CPU/CUDA AOT-checked, but its documented
held-out label MAE was 0.089 versus 0.087 for a constant baseline (`results-sd-net-3.md` under
`../state-aware-execution/`). It lacked explicit user-intent conditioning. This corrects the earlier
shorthand that no SD-net had ever been trained: no qualifying intent-conditioned RC has been shown.
The native chain's `controller_fixed` hook is useful integration scaffolding, not evidence of a
learned policy; its generator initializes random weights.

Next concrete work is the RC input/output contract and useful supervision. Model-package/backend/UI
integration should proceed alongside that work, not wait for perfect meters or completion of an
uninformative skin-only review. An experimental integration build and a quality-qualified RC are
distinct milestones; do not claim improved HDR quality from successful loading/inference alone.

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
- [ ] **Review effectiveness decision — not complete:** 3/30 judgments are saved. Decoded-frame
  comparison found 12 identical pairs and 18 with some difference (not necessarily visible).
  Recommend pausing the low-information ablation; retain all ratings, media, and the frozen key.
  A smaller eligible review requires an explicit amendment, not silent pair removal.
- [ ] **Conditional on a completed, declared review:** analyze human judgments and present any
  keep/change decision for explicit user approval. No partial preference conclusion or default change.

Automated preparation is complete, but this ablation does not block first-RC contract/data/integration
work. Human-dependent follow-ups stay unchecked here, outside the active automation queue. Do not
repeatedly poll or invent judgments. See `regression-skin-look-ablation.md` for the effectiveness evidence.

### D. First integrated SD-net RC — primary next delivery
- [ ] Freeze the versioned model contract: frame/shot observations, user-intent inputs, display
  context, supported output controls, normalization, causal state/cut handling, and safety limits.
  For the initial RC, prefer driving existing native conversion controls over adding a second engine;
  the precise control set remains a design decision, not a conclusion of the synthetic tests.
- [ ] Define training examples from our generated HDR candidates and available human/critic evidence;
  separate preference supervision from defect diagnostics, vary supported intent controls, and pin
  a title-separated evaluation. The current A/B is one contribution, not the entire dataset.
- [ ] Train/evaluate the smallest supported SD-net against the fixed default and simple policy baseline;
  retain only claims the comparison supports, including whether intent changes affect outputs as intended.
- [ ] Export the real model through the Halide AOT/.hxm path with matching graph, weights, and schema.
  A weights-only replacement is valid only for a compatible graph; architecture changes need matching AOT code.
- [ ] Connect that package to the backend and UI; expose the approved intent controls and model identity,
  and verify that actual model outputs drive rendering under the existing limits and temporal safeguards.
- [ ] Exercise full clips in the UI: correctness, HDR signalling, latency, cuts/temporal stability, and
  model replacement compatibility. Integration preparation can proceed while user review is pending;
  preference conclusions and shipping/default changes still require the relevant evidence and approval.

Later models and Loupe improvements build on this interface rather than reopening the integration
for every experiment. Contract-breaking changes require explicit versioning, not silent model swaps.

## Source docs
- `loupe-decoupling-protocol.md`, `loupe-decoupling-results.md`
- `loupe-synthetic-damage-protocol.md` (+ Amendments 1–4), `loupe-synthetic-damage-results.md`
- `regression-gate-protocol.md`, `loupe-guard.md`, `loupe-guard-results.md`
- `loupe-meters-protocol.md`, `loupe-critic-direction.md`, `session-2026-11-15.md`, `../ROADMAP.md` §1