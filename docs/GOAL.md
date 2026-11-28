# Goal: the first qualified SD-net RC-v1 model

**Authoritative goal, next-session prompt, and active TODO list — 2026-11-16.** Read this document
before continuing. It supersedes the plans in `archive/`; research reports remain evidence, not
competing instructions. Do not turn a proposal or an unanswered question below into user approval.

## Start here in a new session

- Worktree: `C:/converter-project/halide-onnx-lib/.worktrees/scene-director` on branch `scene-director`.
  The parent checkout `C:/converter-project/halide-onnx-lib` is on `main`; do not edit the wrong checkout.
- Canonical prompt: `C:/converter-project/halide-onnx-lib/.worktrees/scene-director/docs/GOAL.md`.
- Maths submodule: `ext/maths`; research and build artifacts remain under `cmake-build-director/`.
  Keep the initialized submodule and retained artifacts; do not recreate a checkout to resume.
- First delivery: a real, intent-conditioned SD-net RC-v1 model we are happy with, qualified through
  a standalone native evaluation harness. Backend/UI integration and qualification are parked.
- Phase 1 design directions and PTW clarification were approved on 2026-11-16. The user then
  authorized autonomous overnight implementation and progression through the evidence gates, with
  a review of the historical state-aware goal at each phase end. Unmeasured values remain candidates;
  final human HDR readiness, production defaults, shipping and application integration are not delegated.
- **Current work order: a usable, fittable model first.** Defer viewer/cadence and final quality
  qualification; earlier Gate 2 no-go findings remain evidence, not a ban on the requested
  provisional candidate. Follow split/teacher recipe → fit → held-out rendered comparison →
  export/package parity → standalone qualification. No production default or UI change.
  Candidate 01 learns a bounded amplitude correction to the source-moment policy at fixed J1.6;
  teacher = native feasible N1500/J1.6 amplitude, with Highlight Expansion scaling the result.
  Frozen candidate-only split: train F1 bright window and [32,48) s of Ad Astra trailer 1 and
  Toy Story 5 trailer 2; validation 12 12 12 [32,48); test VisionQuest SDR trailer 2 [32,48).
  Reserve the latter two title families from fitting. Evaluate once, including 37.5% amount at
  H1000. Compare fixed and analytic baselines; no held-out tuning or preference supervision.
  **Candidate 01 outcome (2026-11-25):** fitted, exactly reproducible and usable through
  `tools/state_aware/rc_candidate.py`; every held-out render passed the H1000 delivery checks.
  ONNX and the compiled Halide CPU and CUDA controllers match the trained reference to one or two
  float32 steps. It does not beat the source-analytic policy on the test title: 2.844 versus
  1.558 nits amplitude MAE. Gate 4 fails; no full-clip qualification of this candidate. Under this
  teacher a learned controller can at most tie a formula; next is the phase 3 teacher review. See
  [the results](research/rc-v1-calibration-results.md#candidate-01-provisional-fitted-model-not-qualified).
  **Teacher direction (2026-11-25):** the user selected option B, the largest amplitude meeting the
  preservation limits, plus a calibration-only pilot. The constrained optimum varies by content; at a
  1-PQ-code limit it equals the largest level without ceiling contact on all 30 sampled frames. The
  user approved that 1-code limit the same day. On unseen windows the contact rule failed it; the
  guard rule (largest endpoint without delivery-guard action) met it on all 64 samples, at 2–43%
  less amplitude than the analytic policy. That leaves no useful learned authority for this target.
  See [the evaluation](research/rc-v1-calibration-results.md#exact-endpoint-rules-on-unseen-windows).
  **RC-v1 controller decision (user, 2026-11-25):** amount × source-analytic capacity, lowered per frame
  by the guard rule, with immediate reductions and 0.5 s exponential recovery (cut reset). No SD-net
  for this target. **Phase 5 done (2026-11-26):** every registered gate passes on five full-clip runs
  ([results](research/rc-v1-calibration-results.md#full-clip-qualification-of-the-guard-rule-controller)).
  Readiness review passed (user, 2026-11-26: no defects in any pair). The offline controller's ~8× cost
  was rejected; the native controller re-qualified on the same gates the same day at 1.85× one delivery
  render ([results](research/rc-v1-calibration-results.md#native-guard-rule-controller)), and that cost
  is accepted for now (user, 2026-11-26). **Delivery (user, 2026-11-26, option A):** frames out as
  qualified, 10-bit 4:2:0 PQ BT.2020 limited range with left chroma siting, sample-identical to the
  lossless reference; the host honours the siting and encodes losslessly or guards its own encode.
  Highlight Ceiling 750–2000 is supported; 500 stays unsupported after the approved revision.
  **Production (user, 2026-11-28):** RC-v1 is approved for production at its qualified settings. Before a
  product release, the host's lossy encode must be qualified or guarded.
- Gate1 passed for the pinned native source/PTW/state/feature contract; do not repeat completed
  prerequisite checks as a substitute for calibration. The v4 parity audit and phase1 evidence
  remain linked below. Current direction (2026-11-28): RC-v2 design first (section 9), then speed (section 8); the colour model is parked.
- On2026-11-17 the user selected a named lossless420/explicit-left first-RC reference profile.
  The opt-in native path passes H500/1000/2000 bounded windows and the complete3672-frame H1000
  calibration title, including coded-sample identity, decoded channel/Y bounds and HDR tags.
  Preservation/temporal limits remain open. CQ16 distribution/player compatibility are not qualified.
- The final bounded native source-only/reference-moment comparison is complete. No useful learned
  advantage is established; all local-grid minima use the same tested J1.56 point. The user selected
  quality/preservation first. The [quality contract proposal](research/rc-v1-quality-contract-proposal.md)
  structure is approved, with one bounded measurement panel: fix/validate metrics on known synthetic
  damage/motion, reuse retained evidence and acquire only missing aligned stage captures on declared
  calibration cases. No broad N/J grid, held-out tuning, teacher targets or training. Numerical limits
  and Gate2 remain unapproved pending the panel review.
- The approved preservation panel is complete: all 18 case-samples passed lossless identity and H1000
  decoded caps; the worst-loss triplet had a 732.078-nit maximum absolute delivered pixel Y change.
  See [results and proposed limits](research/rc-v1-calibration-results.md#completed-matched-stage-panel).
  This is not quality approval. Review absolute preservation and worthwhile learned benefit before supervision.
- [Candidate A's matched triplet](research/rc-v1-calibration-results.md#candidate-a-localized-contributor-trial)
  improved target contrast and passed the H1000 checks on three frames, but increased error in other
  tiles. Not promoted under the non-regression rule; no full-title claim, training or default change.
- The [independent preservation test protocol](research/rc-v1-calibration-protocol.md#proposed-test-when-is-a-local-contrast-regression-acceptable)
  now has [independent known-signal calibration results](research/rc-v1-calibration-results.md#independent-contrast-calibration).
  Positive controls were recovered; some small doses produced no decoded contrast regression.
  This establishes sensitivity, not acceptable damage or worthwhile gain. Keep the existing guard
  and zero additional-loss margin. No held-out titles or human judgments were used.
- The [chroma-locked restoration trial](research/rc-v1-calibration-results.md#chroma-locked-luma-restoration-result)
  passed caps, sample identity and tile contrast non-regression on the triplet but worsened local
  structure and mean hue error. Keep the existing guard; tile contrast alone cannot clear Gate 2.
- *The Fantastic Four: First Steps* (2025), its alternate encodes and overlapping trailer footage
  are calibration-only: exclude them from unseen qualification. The existing guard passed the
  [74-frame H1000 check](research/rc-v1-calibration-results.md#fantastic-four-independent-h1000-window).
  This adds one measured film window, not a supported ceiling range or preservation approval.
- The [720-frame bright-window check](research/rc-v1-calibration-results.md#bright-window-720-frame-result)
  passed on Hexed, F1 and Project Hail Mary trailers. Reserve those title families for calibration.
  Keep the current H1000 reference guard and move past this stress check; no further guard iteration requested.
- The [natural temporal trace](research/rc-v1-calibration-results.md#natural-window-temporal-response)
  compared timestamped recovery on those same windows. Retain instantaneous feasibility as the
  baseline. The [matched decoded F1 replay](research/rc-v1-calibration-results.md#f1-matched-decoded-temporal-replay)
  confirms a 9.095-nit mean shortfall at the predicted event. The [controlled jitter probe](research/rc-v1-calibration-results.md#controlled-jitter-response)
  separated a known perturbation from translation. The temporal engineering baseline is fixed
  below; the remaining temporal TODO is motion-supported measurement and acceptance, not another
  amplitude recovery sweep.
- Accepted RC interface: **Highlight Expansion, Chroma Expansion, Path to White, Highlight Ceiling**,
  plus advanced **Shadow Colour Protection** and **Sky/Pastel Protection** switches. Keep v4's
  rendering maths and protections; do not replace it with v3 or a second tone mapper.
- No preference fitting. Do not resurrect archived taste-model/A-B-label training objectives.
- The skin-LOOK review is paused, with saved judgments preserved; it is not an RC prerequisite.
- User preferences: compact readable code, no unnecessary abstraction or code comments; serial G:
  media I/O, all generated data on G:/scene-director-artifacts, heavy jobs BelowNormal, remove only
  owned regenerable intermediates. The2026-11-17 storage request supersedes the earlier C: policy.
  Preserve the source checkout and historical hash-bound records; relocate generated files before
  continuing work when C: space is constrained.
- Storage relocation completed: `cmake-build-director` is an NTFS junction to
  `G:/scene-director-artifacts/cmake-build-director`. All18284files/34,703,402,153bytes were SHA256
  verified before deleting the C: duplicate; measured C: free space increased33,820,917,760bytes.
  New-write placement, destination free-space checks, native executable/DLL loading and retained
  receipt access passed. Relocation receipts: `G:/scene-director-artifacts/relocation-20261117/`.
  Keep future captures, datasets, models, build outputs, temporary experiments and logs on G:;
  existing artifact paths remain valid and historical hash-bound contents were not rewritten.
- Delegation: no Carbon agents. User prefers OpenCode Go / DeepSeek v4.1 Flash 0731. Per-call model
  override was disabled in this harness; use direct implementation unless the actual configured agent
  model is verified to meet that restriction. Do not silently substitute a Carbon-backed role.

## 1. Deliverable and scope

Build the first useful **scene-aware, intent-conditioned SD-net RC-v1 model** and establish that
its rendered behaviour meets the agreed goals. Generate HDR through our existing v4 maths/native
pipeline. The model uses shot observations and explicit requests to drive bounded conversion
controls; it does not infer taste or become a second rendering engine.

**Model first.** Mathematical supervision, training and standalone native qualification are active.
Backend/UI adapters, control wiring in the application, preview/export workflows, application
package discovery and end-to-end application qualification are deferred. Keep a versioned model
contract and reproducible artifacts so that integration can resume later without redefining the
model. Do not run backend/UI work in parallel under the earlier integration-first plan.

**No preference fitting for RC-v1.** No learned taste/utility model, Bradley-Terry/PL preference fit,
A/B-label distillation, or ranking objective trained from human picks. Human inspection can identify
bugs and check visible quality; it is not the supervision that teaches this model what to prefer.
The current skin-only review and further halo/banding research do not block RC work.

## 2. Approved RC-v1 inputs

The user approved this interface on 2026-11-16: four main controls and two advanced protection
switches, with v4 retained throughout. This settles the control surface and the specified defaults,
not a completed implementation, calibrated response law or qualified model. The existing
LOOK/budget/AMP primitives remain internal implementation controls, not interchangeable intent axes.

| Main control | Approved meaning | Scale and specified default |
|---|---|---|
| Highlight Expansion | Request v4's highlight-weighted luminance expansion, not global exposure or saturation | 0–100%; 0 requests no additional luminance expansion above the 203-nit source mapping, 100% is anchored to the current v4 expansion target. The phase 1 decision accepts 100% as a provisional startup recommendation pending calibration, not a production-default change |
| Chroma Expansion | Colour expansion through the existing v4 request, hue hold and allocation maths | Request ratio 1.00–1.50; default 1.25. Not a guaranteed output saturation multiplier |
| Path to White | Pull eligible near-whites toward the adapted neutral rather than amplifying their residual tint | On/Off plus strength 0–100%; default On, 25% (k=0.25) |
| Highlight Ceiling | Maximum permitted output level for the shot, not a level the shot must attain | Nits; default 1000. Supported range and post-encoding tolerance remain to be qualified |

### Highlight Expansion: approved intent, response law still to freeze

Keep the existing v4 formation; the model coordinates its bounded controls shot by shot. The
0–100% scale is a normalized request, not a renamed `AMP_MAX` slider. Zero does not bypass v4's
chroma/protection processing. A dark shot need not reach the ceiling, and increasing the request
must not become a uniform scene exposure or saturation change.

**The numerical 100% anchor is not qualified.** The approved phase 1 direction below names the
reference recipe and measurement stage, with linear interpolation of additive expansion as the
first calibration candidate. It does not mean the raw 1500-nit amplitude endpoint, an unspecified
post-budget endpoint, or the delivered Highlight Ceiling. The 100% startup recommendation is
provisional; neither approval nor existing percentage endpoints establish calibrated response.

Qualify the reference-relative target, existing continuous highlight weighting, mapping to native
controls, and achieved-versus-requested measurements before teacher generation. Keep the mean-light
budget and ceiling explicit constraints, not hidden extra functions of the slider. Distinguish
budget/endpoint/ceiling limits and report plateaus honestly rather than pretending every percentage
produces a distinct render.

Freeze conditional-response checks before fitting: sweep amount with chroma, PTW and ceiling held
fixed; measure highlight headroom/area/local contrast, diffuse/midtone/shadow drift and constraint
saturation. Require the intended response where feasible. V4's current curve is highlight-weighted,
not proof that all diffuse content and midtones are perfectly unchanged. Do not introduce a new
onset knob or a replacement tone mapper to hide this calibration work.

### Chroma Expansion and independent Path to White

Keep v4's existing chroma request, hue hold, allocation and eligibility protections. Request 1.00
means no added request expansion, not grayscale or a byte-identical source bypass. Near-neutral
and black pixels cannot supply a reliable hue target. The interior allocation preserves Y, but
channel clamping and projection can move luminance; measure this interaction rather than promise
an independent output saturation multiplier.

**PTW strength is an independent RC input.** Increasing Chroma Expansion must not automatically
increase the selected PTW strength. The current native law `clip(0.25+2(look-1.25),0,1)` is existing
implementation behaviour to decouple, not the approved RC parameter wiring. Keep the existing
PTW algorithm, scene-white/confidence handling, eligibility gates and sky exclusions. This is not
a new global white-balance operation. The On/25% default matches current pull strength at LOOK 1.25;
it does not preserve the old LOOK-coupled strength at every other look.

- **Off:** bypass both the PTW pull and its chroma-request handoff. Other v4 protections still apply.
- **On, strength 0:** identity tint premap, but the near-white chroma-request handoff remains active.
- **On, higher strength:** stronger tint pull inside the existing gates. 100% does not make every
  highlight white. Preserve the distinction between Off and zero pull strength in UI and API.

### Highlight Ceiling: hard constraint outside the model

The ceiling H is the maximum permitted highlight/luminance level for the shot. Supply it as model
context, but enforce it analytically outside the model; SD-net cannot raise or trade away H.
Require finite, nonnegative output, `Y_out <= H` in the declared BT.2020 convention, and the
existing channel cap `0 <= R,G,B <= H`. Preserve highlight structure rather than merely flattening
to pass the cap. Keep H shot-stable; define user-change and cut/reset behaviour explicitly.

The 1000-nit default is approved. The supported range, model normalization, and encoded/decoded
tolerance/headroom policy remain to be qualified. A float-chain cap does not prove a 4:2:0 decoded
bound. Native `--display-peak` is the existing ceiling primitive, not an accepted display-hardware
intent input or an already-renamed CLI. HDR metadata is not a substitute for pixel validation.

Native currently permits endpoint 1500 / ceiling 1000, unlike FPL's endpoint <= peak rule. The
approved phase 1 direction retains native endpoint/ceiling independence and external H enforcement;
it does not impose the FPL rule or change renderer defaults.

### Advanced v4 protection switches

- **Shadow Colour Protection:** On by default. Keep v4's taper of additional chroma in dark
  regions; this is not a black-level or shadow-brightness control.
- **Sky/Pastel Protection:** On by default. Keep the existing protection for qualifying pale
  colours; this is not a semantic detector for every sky.

Use switches for RC-v1, not newly invented continuous strengths. Keep the existing skin/face
protection policy unchanged during this input-definition step. The paused skin review is not an
RC prerequisite. Do not add exposure, gamma, highlight-onset, adaptation or display-capability
inputs to this agreed RC surface.

### Model conditioning, authority and qualification

SD-net receives source/shot observations, these user settings and qualified temporal context,
then selects bounded v4 operating parameters. Directly mapped user controls do not need a learned
predictor just to echo their values. The model's job is scene-dependent coordination, not a taste
model or a second renderer. It cannot override PTW Off, the selected protection switches or H.
Training/evaluation must cover the adjustable settings and their interactions.

**Temporal context is a requirement, not a validated input source yet.** Do not feed the known-broken
device ShotWhite/cut outputs into labels or model conditioning. Qualify the state source and reset
semantics first: repaired device ShotWhite must pass `v4_shotwhite_parity`, and cut/flash handling
needs its own checks. A CPU ShotWhite match alone does not validate the shared cut detector.

Remaining contract work is target calibration, supported ceiling domain, startup Highlight
Expansion default, normalized model fields, observations/state, bounded native outputs, cut/reset
rules, constraint-limit reporting and tolerances. The agreed names, main UI scales, independent
PTW control and protection switches are not open questions to ask again.

### Evaluation boundary and existing foundations

The approved controls remain sufficient; the explicit model-first checklist in section 5 covers
the remaining authority, feature, switch, temporal, failure and qualification contracts. Preview
UI behaviour, backend adapters and application package loading are parked, not silently dropped.
Model lifecycle and repeatable standalone rendering remain in scope because training and evaluation
need correct initial state, cuts, time units and source windows.

Code evidence: `tools/state_aware/sd_net.py` accepts only `[1,16,68,120]` features and emits
`[1,1,17,30]` logits reduced to LOOK in 1.0–1.6; it has none of the approved conditioning fields.
`sa_features.cpp` fills channels 0–10 and leaves 11–15 zero, not temporal/intent data. The fixed
`chain_main.cpp` controller hook drives the E-stage detail map, not the approved v4 RC controls.
These components are scaffolding; reuse them only where they match the frozen model contract.

Preserve the existing switch scopes: shadow taper has no extra effect at LOOK <= 1.25, and the
standalone sky/pastel switch does not disable PTW's internal sky exclusions. Test meaningful
response conditions, not only defaults where a protection may legitimately do nothing.

### Phase 1 decision record — approved 2026-11-16

The user approved all decisions in the investigation proposal and its subsequent PTW clarification
("got my A-OK to all the decisions"). This approves the design directions and candidate qualification
choices below. It does not turn unmeasured values into results, resolve the teacher choice, change
production defaults, or authorize the later training/render/application milestones wholesale.

#### Model authority

- Investigate two bounded scalar controls: neutral endpoint cap `N` in 203–1500 nits and JD4
  `g_star` in 1.0–1.6. No spatial rendering maps. Operating points use shot-scoped temporal state;
  update/slew limits remain to be calibrated. Keep JD4's local gain cap at 3.5.
- Normalized outputs: `N = 203 + 1297*q_N`, `g_star = 1 + 0.6*q_J`, each `q` in [0,1]. These
  are internal operating controls, not the Highlight Expansion slider mapping.
- Keep budget factor 1.6 explicit and outside learned authority for this candidate profile.
  Compute the budget from the original pre-D/J source. Keep H external and analytically enforced.
- Chroma request, PTW enable/strength and protection switches map directly; the model cannot
  override them. Prove useful joint endpoint/detail authority against an analytic policy before
  fitting. Remove a redundant head rather than training an echo of an analytic solve.

#### Expansion reference and calibration candidates

- Candidate reference `v4-expansion-reference/1`: canonical source preprocessing; D>J>V; deband
  floor 4; JD4 target 1.6/local cap 3.5; budget 1.6; endpoint 1500; reference ceiling 1000; chroma
  request 1.25; PTW On/0.25; both protections On; pinned GPU skin/face policy below. Temporal use
  requires repaired and qualified ShotWhite/cuts, never the current device defects.
- Let `y0` be linear source luminance before D/J, `yR` the fixed reference D/J output luminance,
  `B = 1.6*203*mean(y0)`, `m1 = mean(yR)`, `m5 = mean(yR^5)`. For positive `m5`, use the native
  reference amplitude `A_R = min(1297, max(0, (B-203*m1)/m5))`.
- The reference expansion field is `E_R = A_R*yR^5` nits: measured after the budget-resolved
  amplitude solve, before ceiling, chroma allocation and projection. Test `E_request = u*E_R`,
  where `u = amount/100`, first. This is not a claim of perceptually uniform steps.
- Retain continuous v4 highlight weighting; no onset knob. Black/zero-support frames have zero
  expansion support and an undefined relative achievement ratio, not a fabricated percentage.
- The model selects endpoint/detail operating points; native formation solves actual amplitude
  from its actual input and fixed budget. Measure spatial target agreement and delivered highlight
  headroom/area/contrast, plus shadow/diffuse/midtone drift. Do not substitute endpoint percentage.
- At zero, enforce `N=203` outside the model and test `g_star=1`. `A=0` disables additive formation
  expansion but does not prove that D/chroma/projection preserve the original 203-nit source mapping.
  Full-chain zero-response tolerance remains unresolved; do not silently redefine the source stage.
- Accept 100% as the provisional startup recommendation for reference continuity. Final default
  qualification remains open; the historical default study was inconclusive. No production change.
- Investigate H in 500–2000 nits, normalized as `log2(H/1000)`. This is not yet a supported range.
  Retain endpoint/H independence. Qualify float-chain bounds, actual encoded/decoded 4:2:0 bounds
  and HDR signalling separately; headroom and numerical tolerances remain unresolved.

#### Source, tensors and lifecycle direction

- Extract source-only model observations from `x0` after declared decode/crop/resampling and
  linearization, before D/J/PTW/formation. Do not inherit the post-D E-controller hook or its empty
  feature channels. Renderer white estimated after model-controlled J is renderer state, not a
  source-only model observation.
- Candidate `intent_v1`: FP32 NCHW `[1,7,1,1]`, ordered amount/100, `(chroma-1)/0.5`, PTW enable,
  strength/100, normalized H, shadow switch, sky/pastel switch.
- Candidate `features_v1`: `[1,12,68,120]`, ordered mean encoded luminance, mean linear luminance,
  encoded standard deviation, mean absolute box residual, Sobel magnitude, grain standard
  deviation, encoded range, mean max-channel/Y, mean Y^5, mean R/G/B. Pin physical normalization,
  black/empty-cell handling and the native cell-sampling convention before implementation.
- Candidate `source_history_v1`: `[1,12,1,1]`, current exact m1/m5, previous m1/m5, prior shot-history
  time-weighted m1/m5, qualified histogram/grid differences, normalized frame interval/shot age,
  history-valid and flash-hold flags. Time normalization candidate is `t/(1 second+t)`; retain
  original rational timestamps outside tensors. No unused fields or learned recurrent state needed.
- Candidate `operating_point_v1`: two bounded scalars. `native_state_v1` binds source/timestamps,
  detector history, renderer white, face state and effective controls to package/schema identities.
  Static Conv/Relu/Add-compatible conditional architecture is the starting direction, not a chosen
  graph or a claim of CPU/CUDA export parity.
- Pin explicitly identified SDR BT.709 full/limited range with display-referred V^2.4, existing
  BT.709-to-BT.2020 conversion, Lanczos-3/rounding conventions, explicit chroma siting (current
  GPU caller 128/128), exact even crop and aspect-preserving 1920-wide initial evaluation domain.
  Reject unsupported/ambiguous sources instead of guessing colour/range/transfer.
- Pin existing GPU skin-LOOK 0.86, face detection On, cadence 12 frames, coverage 0.5, smoothing
  0.5 and detector confidence 0.4, with matching detector package/crop mapping. Do not reopen the
  paused review or claim the skin-disabled static audit qualifies this policy.
- Prefer a deterministic source-only analysis-pass cut/flash timeline for standalone evaluation.
  Three-frame return handling is not zero-lookahead. Reconstruct seeks from a declared shot origin
  or identity-matching checkpoint. Source/job/restart/model/preprocessing changes invalidate state;
  setting changes start explicit evaluation segments, with H stable inside each segment.
- Cut/reset takes precedence over white flash/fallback hold. Preserve documented within-shot hold
  and shot-start fallback; do not silently convert per-frame ShotWhite constants into seconds or
  adopt the research 2%-per-frame amplitude law. Face-policy reset semantics need separate checking.
- Reject malformed packages, invalid/non-finite inputs or outputs and unavailable required state
  without a silent constant-controller fallback. Keep matching descriptors/code/weights and schema;
  preserve Session SHA-256 and HXM source-fingerprint/authentication checks.

#### PTW clarification and evaluation gates

- Independent selected PTW strength does not imply invariant PTW pixels when Highlight Expansion
  changes. Existing PTW consumes the tone target (`sa_ptw.cpp:715,741`); endpoint and JD4 changes
  can affect its pull/handoff even with strength fixed. Preserve that algorithmic relationship.
- Do not introduce a formation-only expansion input, frozen PTW target or premap-invariance gate.
  In calibration, isolate endpoint effects at fixed post-J input/white, then attribute full-chain
  J/input, white, PTW and projection effects separately. Selected strength stays fixed in sweeps.
- Off bypasses pull and handoff. On/zero strength has identity tint premap but retains potentially
  tone-dependent handoff. Shadow taper can be inert at LOOK<=1.25; the sky switch never disables
  PTW's internal sky exclusions. Test meaningful eligibility/response conditions.
- Log requested/effective controls, actual amplitude, budget use/projection, endpoint/budget/ceiling
  limits, encoded headroom intervention, target achievement, reset/fallback and legitimate no-ops.
  Unexplained shortfall is not a proven constraint limit; multiple constraints may bind together.
- Repair/qualify native state and independent PTW before supervision. Then bound calibration,
  freeze title-separated splits/held-out intents/provenance and gates, and review the teacher
  proposal separately. Teacher selection remains unresolved. Compare fixed v4 and a simple
  analytic amount policy at matched constraints; halo/banding stay report-only.
- Future resource protocol direction: same-machine Release CPU/CUDA comparisons; separate cold
  initialization, warm-up and steady-state; include preprocessing/state/transfers/encode and full
  host/device memory accounting. The proposed five warm-up frames and three repetitions require
  sufficiency checks; latency/memory acceptance budgets remain unresolved and no benchmark ran.


## 3. Useful training targets — mathematical supervision, not preference fitting

1. Freeze title-separated train/validation/test sets and source windows before teacher search.
2. Once the approved controls' numerical target laws and state sources are qualified, vary source/shot
   content, Highlight Expansion, Chroma Expansion, PTW enable/strength, protection switches and H
   over the supported domain. Different requests must have different targets where physically feasible.
3. Generate candidate conversions with the existing maths/native chain. Proposed non-preference
   supervision is a **fixed analytic target law or bounded teacher search**: reject hard-constraint
   failures, track the approved intent target, use justified artifact/temporal constraints, and choose
   deterministic tie-breaks before evaluation. Which teacher law/control search to use remains a design
   question; never substitute a fitted taste model or choose targets from A/B preferences.
4. Distil the resulting bounded controls/requests into the smallest useful model supported by our
   compiler. Evaluate control accuracy, rendered-output invariants, and conditional response—not
   just training loss or agreement with uncalibrated critic scores.
5. Use controlled synthetic degradations where their ground truth is actually known. Defect injection
   tests the diagnostics; an injection-family label is not an aesthetic preference or proof of every
   artifact present. Do not label the current converter's output as ideal HDR simply because we made it.

Define an explicit teacher result for infeasible or ambiguous requests: do not manufacture an
"ideal" label when no candidate meets the constraints. Pin the renderer, feature code, effective
skin/face policy, settings and source windows for each target. Keep candidate/output diagnostics
separate from source-only inference observations. Freeze deterministic selection/tie-break rules
and qualification gates before reading held-out results.

Keep Loupe as supporting measurement/diagnostics. Use only justified properties as training constraints;
uncalibrated chroma visibility is not undesirability, and halo/banding remain report-only after the
bounded decoupling attempt. Historical preference-fitted labels and the current A/B picks are **not
RC-v1 training targets**. Preserve them as historical records without feeding a preference objective.

## 4. Existing foundation and current review

The native HDR chain, source feature extraction, training/export scripts, and CPU/CUDA Halide AOT
path exist. An older SD-net predicted LOOK only, lacked user-intent inputs, and did not beat its
constant baseline on the documented held-out test. The random `controller_fixed` hook is integration
scaffolding, not a learned RC. Reuse sound infrastructure, not unsupported quality claims.

The skin-LOOK ablation is **paused and optional**, not a prerequisite for this RC. Exact decoded-frame
checks found 12/30 identical pairs and 18 with some difference; all frame timestamps match. Even the
18 differing pairs are not necessarily perceptibly different. Three saved judgments, sealed media,
and the original key are preserved. Do not interpret incomplete preferences, silently relabel the set,
or ask the user to hunt for differences in identical pairs. No new review-subset study is active.

## 5. Active TODOs — model-first RC-v1

The current priority is a model we are happy to call RC-v1, evaluated through the standalone
native harness. Backend/UI integration and qualification are deferred by the user's latest
instruction. Preparing reproducible model artifacts and proving native inference remain active;
application adapters, interactive preview and package-discovery UX do not.

- [x] Agree the four main controls, independent PTW and two advanced protection switches; keep v4.

The next TODO list converts the approved direction into measured results. Preserve the historical
state-aware goal's joint-stage reasoning, explicit units/dependencies, source-fixed measurements,
title-separated evaluation and quality-versus-cost comparison. Do not reinstate its superseded v3,
tile-map controller, stage-order search or custom-op expansion. RC-v1 keeps v4 D>J>V, bounded scalar
authority and the approved intent surface. Current G: storage follows the user's newer explicit
space-recovery decision, not the archived roadmap.

**Completion rule:** check a task only when its evidence is recorded: code/build/package identities,
source/settings/state identities where applicable, command, result, tolerance and scope limits.
A proposal, successful export or low training loss is not qualification. Keep failures and missing
support explicit. Calibration chooses candidate laws/tolerances; held-out evaluation cannot change
them. Gates below require review before the next expensive stage, not repeated approval of settled
control semantics. This TODO update launches no implementation, renders or fitting.

### 1. Native prerequisites — make the evaluation path trustworthy

- [x] Approve phase 1 design directions and PTW clarification; retain explicit calibration gates.
- [x] Pin the native evaluation profile and source contract: exact preprocessing/crop/siting/range/
  transfer, original-source budget, D>J>V settings and existing GPU skin/face policy. Record current
  code/build identities and source-domain rejection cases; production defaults remain unchanged.
- [x] Define and wire independent PTW enable/strength in standalone evaluation. Validate finite
  domains; prove Off bypasses pull/handoff, On/zero preserves identity tint plus handoff, and
  selected strength does not change with chroma/Highlight Expansion. Preserve tone-target coupling.
- [x] Repair device ShotWhite valid-frame EMA and fallback outputs against the pinned maths reference;
  pass and enable `v4_shotwhite_parity`. Include initialization, valid changes, black/fallback and
  recovery; do not count CPU-only agreement as device or cut-detector qualification.
  Evidence: Release build and `v4_shotwhite_parity` pass; explicit-strength PTW fixture parity,
  Off/On-zero distinction and malformed strength rejection pass. Logs and numeric results are in
  `cmake-build-director/rc-v1/phase1/`. Legacy omitted-strength callers retain their old defaults;
  RC mode explicitly selects 0.25 independently; moving-pattern and face-sequence native smoke pass.
- [x] Repair and qualify cut histograms separately: cast/scale order, source colour domain, bin
  edges/counts/normalization, score definition, previous-grid initialization and boundary sizes.
  Declare cut/flash timeline rules, return window and thresholds; test cuts, flashes, fades and
  cut-over-flash reset precedence with known sequences before using real-shot state.
- [x] Qualify native lifecycle: update order, actual frame intervals, fallback holds, continuous run
  versus seek/preroll/checkpoint, restart/job boundaries and source/settings/model changes. Check
  the pinned face policy separately; no silent skin-policy change or cross-job state carryover.
- [x] Define versioned feature/intent/history/operating-point/state schemas with exact layout, units,
  normalization, bounds and validity. Implement source extraction at `x0` before D/J; distinguish
  renderer-white state and candidate diagnostics from source-only model observations. Compare
  extraction to reference fixtures; cover black, empty support and crop/resolution boundaries.
- [x] Expose bounded endpoint/JD4 operating points and requested/effective controls in the standalone
  harness. Record actual amplitude, budget/projection, endpoint/ceiling limits, white/reset state,
  legitimate no-ops and unexplained shortfalls; prove the model cannot override H or direct settings.
- [x] Validate malformed packages/schema mismatch, unsupported sources, unavailable required state
  and invalid/non-finite controls/features/outputs. Preserve descriptor/weight SHA-256 and HXM
  fingerprint/authentication checks; reject without silent constant-controller substitution.

**Gate 1 passed for the pinned native evaluation contract.** Evidence and limitations:
[phase 1 results](research/rc-v1-phase1-results.md), [native contract](state-aware-execution/rc-v1-native-contract.md),
and `cmake-build-director/rc-v1/phase1/identity.json`. Natural cut-detector accuracy, calibrated target
response and encoded bounds remain later gates, not implied passes. Reviewed the active goal and
the cited archived state-aware goal; continue to bounded calibration, not teacher generation.

### 2. Bounded calibration — turn candidate choices into a numerical contract

- [x] Freeze a calibration-only manifest before rendering: deterministic synthetic fixtures and
  exact natural source windows/hashes/crops/state origins. Reserve independent qualification titles;
  historical reviewed media remain diagnostic evidence, never unseen test data or training labels.
- [x] Instrument the reference recipe at original source, post-D/J, budget-resolved pre-ceiling tone,
  PTW, formation and projection stages. Measure `A_R*yR^5`, delivered response and zero-support cases;
  pin observations and stage identity instead of equating the anchor with endpoint or delivered H.
- [x] Sweep Highlight Expansion with chroma/PTW strength/H fixed. Compare the linear additive-nits
  candidate to measured feasible response; measure highlight headroom/area/local contrast and
  shadow/diffuse/midtone drift. Verify zero at `N=203` and test `g_star=1`; report D/chroma/projection
  drift rather than silently redefining the source or bypassing v4 protections.
- [x] Measure the endpoint/JD4 response surface at the fixed budget. Establish feasible and
  constraint-limited targets, plateaus and control identifiability. Compare a simple analytic
  amount policy; keep two learned heads only if joint authority has demonstrable useful scope.
  Matched-resolution face, pattern and Minecraft probes resolve nonredundant local J response and
  exact sampled replay fields. Useful learned advantage and fair analytic cost remain open; do not
  select heads or teacher targets from small field-MAE gains alone.
- [x] Run meaningful chroma/PTW/protection interactions: chroma 1.00–1.50, PTW Off/On-zero/nonzero,
  shadow taper above LOOK 1.25 and qualifying pale colours. Isolate endpoint-to-PTW effects at fixed
  post-J input/white before full-chain attribution; never require invariant PTW pixels at fixed k.
- [x] Qualify the candidate H domain500–2000nits with binding-ceiling and saturated-edge fixtures.
  The approved opt-in lossless-reference path passes H500/750/1000/1250/1500/1750/2000 on the16-frame
  face fixture and53-frame Minecraft window, with exact coded native-sample identity and explicit-left
  decoded bounds. The complete3672-frame H1000 title also passes. Numerical preservation acceptance
  and a supported-domain decision remain open; measured points are not universal source/H proof.
  **RC-v1 controller domain (2026-11-26):** 750–2000 nits supported (full clips at 1000, bright
  windows at 750/1500/2000); 500 unsupported. The approved constraint-limited revision resolves every
  search and passes six fresh windows, but VisionQuest's zero-expansion delivery loses 1.087 codes
  ([results](research/rc-v1-calibration-results.md#500-nit-constraint-limited-revision)).
- [x] Fix the temporal engineering baseline for standalone RC comparisons. Use the feasible
  amplitude at each source PTS, with 0 s added recovery and no delay on budget/ceiling reductions.
  Preserve the existing shot-white, cut and flash rules. Weight expansion-field errors by source
  duration; do not count an initial frame or a cut boundary as a zero-error temporal step.
  On identical inputs, state, plan and backend require zero differing replay samples. On a
  settled static hold with unchanged intent require zero controller-added decoded luminance step.
  These are comparator and correctness rules, not changes to production or visibility thresholds.
- [ ] Establish the remaining learned-control jitter criterion on moving content. Compare the
  candidate-minus-immediate-control residual across aligned source correspondences; exclude cuts,
  occlusion and unsupported correspondences, and report their coverage. No positive allowable
  deviation is established. The controlled translation and decoded F1 lag are diagnostics, not
  natural-motion limits; insufficient support is inconclusive, not a pass.
  The [source-aligned F1 measurement](research/rc-v1-calibration-results.md#source-aligned-f1-temporal-residual)
  had 8.29% time-weighted frame coverage and no supported block at the strongest lag event.
  Independent controls confirmed occlusion rejection in the tested pairs, but a +12-code luma
  change left zero coverage and subpixel displacements were rounded to the grid. Keep this as a
  supported-region diagnostic. Next Gate 2 decision: specify an independent acceptance basis for
  moving content (or leave it unqualified); more scores on the same F1 window cannot supply one.
  The [masked detection protocol](research/rc-v1-calibration-protocol.md#independent-temporal-detection-decision-protocol-not-an-executed-study)
  separates pilot from confirmation, null false alarms from signal detections, and measurement
  from acceptance. No verified observer setup or independent judgments establish a margin yet.
  Pilot and confirmation families are reserved. After Windows HDR was enabled, the [neutral preflight](research/rc-v1-calibration-protocol.md#L598-L608)
  verified a PQ/BT.2020 D3D11 swapchain, including an explicit 10-bit format run. That run reported
  zero dropped frames but 16 delayed frames. Next: verify presentation cadence and measure the
  display's PQ tracking/black/peak at the recorded viewing geometry before collecting masked
  judgments. The software HDR-output blocker is cleared; observer qualification is not.
- [x] Validate whole-title lossless coded-sample identity, decoded bounds and HDR metadata:3672frames,
  maximum decoded channel987.393941nits/Y963.700667nits at H1000. This remains calibration material.
- [x] Verify gradual-source/joint-control probes at regular and irregular timestamps, including
  exact138/276/276-frame preroll output and native state. See the calibration results for scope.
- [x] Record same-machine baseline latency/memory and freeze the baseline workload protocol.
  Twelve quiet-preflight serial runs recorded initialization/warm-up separately from three repeats
  each of legacy, planned CQ16 and planned lossless reference. Reference median77.8498ms/frame,
  sampled private peak1604157440bytes, dedicated GPU1098473472bytes and shared GPU170647552bytes.
  See `phase2/resources-reference-v3/`. Sampled maxima are not transient allocation-peak proofs;
  long-clip steady-state and model latency/memory acceptance budgets remain open.
- [ ] Review the numerical contract: reference/target law, supported output authority, budget and
  endpoint/H policy, full-chain zero meaning, supported ceiling domain, float/decoded tolerances,
  temporal limits and startup default. Retain 100% only provisionally until this evidence supports
  it; if feasibility fails, report it and obtain a revised design rather than inventing targets.
- [x] Compare source-only and reference-moment policies in native rendered/decoded output at u0.25/0.5
  on face/pattern/Minecraft. All12candidate caps pass. Face/Minecraft equality is endpoint-limited;
  the budget-limited pattern differs. See the calibration results; no universal equivalence claim.
- [x] Produce the quality-first non-preference objective and preservation-gate proposal. See
  [the review document](research/rc-v1-quality-contract-proposal.md); this is not a Gate2 pass.
- [x] Complete the declared matched preservation stage panel and report its numerical-limit proposal.
  Results separate exact delivery checks from unresolved acceptable image loss and temporal deviation.
- [x] Review acceptable preservation loss and the learned controller's required quality/cost gain.
  Review outcome: retain zero additional loss; the evidence does not justify a positive allowance
  or establish a worthwhile learned gain. This closes the review, not qualification or Gate 2.
  Distinguishable N/J response alone is insufficient, and tiny aggregate errors do not prove invisible
  loss. All local minima use the same tested J1.56 boundary point, not demonstrated scene adaptation.
- [x] Repair and regression-test isolated left-sited packing, local guard identity/ray semantics and
  physical-nits quality measurements. Evidence: `phase2/encode-repair-regression.json`; H500/1000/2000
  saturated-edge reconstruction passes the existing approximation gate. This is not decoded codec
  cap qualification. The historical700/0.25 candidate is rejected for repeated global desaturation;
  historical `quality.json` nits/temporal values were not linearized and cannot qualify preservation.
  The corrected diagnostic profile does not change the production renderer or defaults.
- [x] Repair raw-P010 input colour declarations and verify lossless native-sample identity. Explicit
  BT.2020/PQ/limited input removes the confounding automatic colour conversion; NVENC lossless and
  FFV1 both returned zero changed samples/code error on the retained control. Diagnostic CQ16
  commands now also match native `bit_rate=0`. The same-CLI cap failure persisted after that flag
  correction; it is not a proven bitrate cause or a Gate2 pass. Evidence is recorded in the ceiling
  design and `phase2/minecraft/codec-declared-input/`.
- [x] Complete matched baseline/CQ16/lossless and decoder-siting attribution. Lossless preserves all
  native samples and passes explicit-left H1000 on the53-frame calibration window; CQ16 fails under
  both tested encoder builds. The default-unsited scale observer instead uses centered reconstruction
  on the tested frame. The delivery-scope review selected the lossless-reference direction;
  see the [ceiling design](research/rc-v1-encoded-ceiling-design.md#approved-reference-delivery-direction--2026-11-17).
  This does not qualify the ceiling domain or waive quality/resource failures.
- [x] Approve the first-RC lossless reference-delivery direction (user selection2026-11-17): named
  lossless Main10 4:2:0 profile, corrected-left packing and explicit-left reference decoder. CQ16
  distribution and arbitrary-player cap compatibility remain unqualified; production defaults are
  unchanged. The~27x measured byte cost is accepted as a candidate tradeoff to qualify, not a cost
  gate pass. Native opt-in wiring and bounded coded-sample identity passed; continue expanded
  domain/full-clip/preservation evidence. Do not generate supervision or train before revised Gate2 passes.

Phase 2 evidence is in [calibration results](research/rc-v1-calibration-results.md) and the encoded
ceiling design in [rc-v1-encoded-ceiling-design.md](research/rc-v1-encoded-ceiling-design.md). Amount
sweeps, endpoint/JD4 grids, protection fixtures and controlled temporal variants are measured; they
do not freeze quality tolerances or establish learned benefit. Minecraft now runs under a recorded
2 GiB envelope after the temporary 768 MiB diagnostic limit rejected NVDEC. Hunger Games lacks a
transfer tag and remains explicitly unsupported. The historical CQ16/guard failures are retained
with their encoder/measurement confounds. The approved lossless-reference path now passes bounded
windows and the whole-source H1000 calibration declared in `phase2/full-title/manifest.json`; the
title remains excluded from unseen qualification. Quiet baseline resources are recorded, not model
cost acceptance. Gate2 remains open; do not invent teacher labels around unresolved criteria.

**Gate2:** open at a design boundary. The declared ceiling/local/temporal/native-baseline experiments
are complete, not a supported-domain or quality approval. Absolute preservation, learned temporal
deviation, worthwhile quality/cost gain, final default and model resource budgets remain unresolved.
Review those criteria before more calibration or supervision; do not invent numerical thresholds
to force a model to be useful. The lossless-reference direction stands; CQ16/player compatibility
remains unqualified.

**Gate2 after the 2026-11-25 decisions:** the 1-code preservation limit and the timestamp-based
policy (immediate reductions, 0.5 s exponential recovery, cut reset) are approved. Learned temporal
deviation and learned quality/cost gain do not apply to the exact controller. The RC-v1 ceiling
domain is 750–2000 nits (2026-11-26). The native controller's cost, 1.85× one delivery render, is
accepted for now (user, 2026-11-26; the offline ~8× was rejected). Still open: resource budgets.

**Current review decision: do not advance to supervision.** The reference guard passed the named
delivery checks; that is not absolute preservation approval. Candidate A failed local non-regression,
and the analytic comparisons did not establish a scene-dependent quality gain worth learning. Keep
both findings as negative results. The measured baseline runtime is not an approved model overhead
budget. Reopen this decision on new evidence: either a policy that improves preservation without
additional local loss, or an independently justified acceptance margin and quality/cost criterion.
Do not rerun the completed ceiling or synthetic panels to resolve that decision.

### 3. Supervision protocol and data — obtain defensible targets

- [x] Freeze title-separated train/validation/test sets, exact windows/preroll and held-out intent
  combinations before search. Audit source hashes, overlapping windows and shared trailer/film
  footage; keep calibration material out of the unseen qualification set. For the adopted exact
  controller there is no training split: four full trailers from untouched, fully tagged families
  (Dune: Part Two, A Quiet Place: Day One, The Cat in the Hat, The End of Oak Street) at full
  expansion, plus Oak Street at 50%, are frozen with source hashes in the qualification protocol.
- [x] Propose and review the non-preference teacher: fixed analytic law versus bounded native
  search remains unresolved. Freeze candidate bounds, hard rejection, intent/structure/temporal
  criteria and deterministic tie-breaks. Define feasible, limited, ambiguous and invalid outcomes;
  never manufacture an ideal label when no candidate satisfies the contract. Option B (largest
  amplitude meeting the preservation limits) was selected on 2026-11-25 with a 1-PQ-code limit on
  worst highlight-tile contrast loss, formed to delivered. The exact guard rule meets it on unseen
  windows; its outcome rules are in the quality-contract proposal.
- [x] Freeze qualification gates and baselines before held-out results: fixed v4 plus a simple
  analytic amount policy at matched constraints; control accuracy, conditional rendered response,
  caps, joint-control behaviour, temporal stability, title-level/worst-scene results and resource
  costs. Use uncertainty estimates where appropriate; halo/banding remain report-only. Frozen in the
  qualification protocol: delivery, guard-free, convergence and 1-code preservation gates against
  the matched source-analytic baseline. Fixed v4 is omitted: it never requests less than the
  analytic endpoint. Joint control does not apply to a single-authority controller.
- [ ] Generate bounded v4 supervision across source/shot content and all approved settings using
  only qualified state and source-only inference observations. Keep candidate/output diagnostics
  on the teacher side; no preference-fit labels, historical A/B picks or learned taste objective.
- [ ] Audit target provenance and feasibility: renderer/features/skin policy, settings, source/state
  windows, hashes, selection reason and limitations. Reject leakage, invalid or mislabeled targets;
  use synthetic ground truth only for properties actually known, not as ideal-HDR certification.

**Gate 3:** reviewed teacher and frozen evaluation protocol, followed by an audited target dataset.
Review target coverage/feasibility before spending work on a real fit. Supervision generation, its
audit and the phase 4 model items are superseded for RC-v1 amplitude by the 2026-11-25 decision;
reopen them only with an approved learned target.

### 4. Conditional model — demonstrate useful learning

- [ ] Choose the smallest useful static compiler-supported architecture for the frozen tensors and
  bounded outputs. Verify conditioning reaches meaningful decisions; remove unused fields or
  redundant authority through an explicit contract revision, not silent inference changes.
- [ ] Prove candidate graph/export feasibility on deterministic fixtures through reference, ONNX
  and native CPU/CUDA before a substantial fit. Reuse existing supported operators; do not open
  an unrelated compiler/custom-emitter project or bypass identity checks.
- [ ] Train real candidate weights from the audited mathematical targets with a pinned recipe,
  seeds, normalization and train/validation-only selection. No held-out tuning or preference fit.
- [ ] Evaluate held-out titles/intents against fixed v4 and the analytic policy at matched
  constraints. Measure control errors and actual rendered response, meaningful joint-control
  differences, temporal behaviour and worst cases; training loss alone is insufficient.
- [ ] Run bounded ablations of source conditioning, qualified temporal context and joint versus
  independently chosen endpoint/detail controls. Require useful behaviour that earns the cost;
  if the analytic policy ties or wins, reject/revise the model, not the frozen qualification gates.

**Gate 4:** a useful trained candidate, not yet RC-v1. Review failures and rendered evidence before
full standalone qualification; do not label a trained/exported artifact qualified.

### 5. Standalone native qualification — qualify the actual package and clips

- [x] Export matching ONNX/Halide AOT code, descriptors and trained weights, including HXM where
  applicable. Bind semantic schema/preprocessing/state versions; repeat package rejection checks
  with the actual candidate. Same topology never permits an unverified bare weight replacement.
  Done for Candidate 01, retained but rejected at Gate 4; the adopted exact controller has no weights.
- [x] Prove trained-reference, ONNX and native CPU/CUDA inference parity across intended settings,
  boundary inputs and state fixtures; evaluate rendered error as well as tensor differences.
  Done for Candidate 01; not applicable to the exact controller.
- [x] Run the frozen full-clip qualification set through the standalone native harness: finite/
  nonnegative output, all-frame caps/budget, decoded headroom, HDR signalling, highlight structure,
  conditional response, cuts/flashes/fallbacks and continuous-versus-reconstructed state.
  All four registered gates pass on all five runs ([results](research/rc-v1-calibration-results.md#full-clip-qualification-of-the-guard-rule-controller)).
  The plan is computed offline per whole clip, so there is no runtime state to reconstruct.
- [x] Measure latency and peak host/device memory at frozen workloads and against frozen budgets
  on the same machine/build/session; report cold load, analysis/preroll, features/inference,
  transfers, rendering and encoding. Reject unsupported workloads rather than omit their costs.
  Characterized per stage on the frozen workload; budgets remain unresolved.
- [x] Archive a reproducible candidate package and evidence: model/code/descriptor/weight hashes,
  contract versions, source/settings/state manifests, recipe, commands, pass/fail tables, resource
  results and supported-domain limits. Preserve failures and all unrelated retained artifacts.
  `rc-v1/qualification/archive.json` pins the exact-controller package and hashes all 350 evidence files.

**Gate 5:** every required numerical, interaction, temporal, package and resource gate passes.
Any failure keeps the artifact a candidate; no automatic production or integration change.

**Gate 5 status (2026-11-26):** every registered gate passes: delivery, guard-free, convergence and
1-code preservation on all five full-clip runs. Temporal and resource gates have no approved
criteria, so they are reported, not passed: controller-added within-shot steps over 100 nits on at
most 1.7% of transitions, largest 649 nits; about 8× the renderer time of one delivery render, with
its peak memory. The native controller re-qualified on the same five runs (protocol `760eff58…23cd`,
report `bfffef25…b1a1`): every gate passes at 1.85× one delivery render, peak memory unchanged.

### 6. RC-v1 decision

- [x] Review meaningful HDR results with the user for defects and readiness, not preference-fit
  supervision; show constraint-limited/no-op cases honestly without asking for nonexistent changes.
  `rc-v1/qualification/REVIEW.md` lists each run's files and the moments to inspect: baseline worst
  losses, deepest reductions, largest controller-added steps and the 50% no-op. **Reviewed (user,
  2026-11-26):** every pair, no defects; contrast, luminance, colour and separation judged good.
- [x] Record a qualified/rejected RC-v1 decision against the frozen gates and supported domain.
  A qualified decision requires the real trained package and standalone full-clip evidence. Under
  the 2026-11-25 decision the RC-v1 amplitude package is the exact controller: script and renderer
  hashes, protocol and full-clip evidence.
  **Decision (2026-11-26): qualified** against the registered gates. The readiness review found no
  defects in any pair, including the largest controller-added steps; the cost, about 8× one delivery
  render, is not accepted for shipping (user, 2026-11-26). Supported domain: Highlight
  Ceiling 750–2000 nits (full clips at 1000, bright windows at 750/1500/2000), J1.6, chroma 1.25,
  PTW on at 0.25, protections on, Highlight Expansion 0.5 and 1, BT.709 limited-range tagged 4:2:0
  SDR sources, lossless reference delivery. Everything else is unqualified, including 500 nits,
  other control settings and CQ16 production delivery.
  **Package since 2026-11-26:** the native controller, renderer `95fa632c…8e5a` with
  `--rc-guard-control 0.5` (commit `5e9a0dcd01`), re-qualified (protocol `760eff58…23cd`, report
  `bfffef25…b1a1`); the offline qualification stays archived. It matches the offline controller frame
  for frame except 3 frames of The Cat in the Hat and Oak Street at 0.5, which now gets the recovery
  envelope the offline search skipped when nothing was lowered; the readiness review saw the
  unsmoothed version.
- [x] Cut the controller's cost: the search runs inside the renderer, 1.85× one delivery render
  instead of 6.82× over the qualification runs (2026-11-26).
- [x] Cost accepted for now (user, 2026-11-26): 1.85× one delivery render. Levers if a budget is set
  later: scene-white histograms ~9.7 ms per formation, the 8-step guard ~19 ms per frame, synchronous
  device frees (GPU busy 79%).
- [x] Shipping decision (user, 2026-11-28): RC-v1 goes to production at its qualified settings. Open
  before a product release: the host's lossy encode (CQ16 peaked at 1637.7 nits at H1000), to be
  qualified or guarded under options B/C in the deferred section. Backend/UI integration was not part of
  the decision and stays parked. Preserve the paused skin review and its three saved judgments.

Human inspection complements numerical qualification; it cannot turn a failed hard gate into a
pass. Failed candidates lead to an explicit revision and fresh independent evaluation, not silent
threshold relaxation or repeated tuning on the same held-out titles.

### 7. Colour gates — model control of colour per shot (parked 2026-11-28)

- [x] User requirement (2026-11-26): the model should ideally also control Chroma Expansion and Path
  to White per shot, not only the amplitude. RC-v1 holds them fixed (chroma 1.25, PTW on at 0.25) and
  its gates measure luminance only, so this needs its own targets, colour gates and qualification.
- [x] Design (2026-11-26): gate inventory C1–C8 from the user's blind A/B verdicts, measurement on the
  handed-back frames, coupling with amplitude, target options and calibration plan
  ([design](research/colour-gates-design.md)). Report-only; no threshold set.
- [x] Calibration (2026-11-26, [results](research/colour-gates-calibration.md)): `colour_gates.py`
  measured the 53 judged pairs, the 20-shot slider session at all seven looks and RC-v1's 221
  delivered shots. Within pairs the measures follow the named defects (skin 8/11, whites 9/12). No
  single-measure threshold reproduces the slider choices (best: 9 of 20 shots wrong), and none
  separates picked from rejected sides. Absolute choices (slider 1 and retest 1, 32 shots) span
  1.0–1.4, median 1.2. RC-v1 stays inside the picked envelope on skin gain, whites, shadows and hue.
  All v4 evidence coupled PTW to look.
- [x] D2 decided (2026-11-26): (b), preference-informed per-shot colour from the user's absolute
  per-shot choices, evaluated on held-out titles. This lifts the no-fitting rule for colour only; any
  fit is pre-registered first. Still owed: D1, D5, the default (pooled median 1.2 against 1.25).
- [x] D2 revised (user, 2026-11-28): the model does not control chroma or PTW for now; both stay user
  inputs, defaulting to the qualified 1.25 / 0.25. Slider session 2 is optional: it could still settle
  the default chroma, or stay parked (no choice yet). Its renders stay on G:. E3 still matters for user
  chroma above 1.3.
- [ ] User report (2026-11-28, Vision Quest S01 at 1.25 / 0.25): some shots look extremely oversaturated;
  the request ignores how saturated the source already is. Encodes continue; ideas only, nothing
  implemented until the user has watched. The formation lowers the request only for skin, warm whites,
  sky/pastels and near-neutrals, and its pressure knee acts only near the BT.2020 boundary. E01 survey
  (308 keyframes): source φ (linear BT.709 saturation above 0.85) median 0.28, p90 0.74; lit share
  outside BT.709 median 0.11, p90 0.58, correlation 0.66 with φ; outside P3 median 0.0005, above 5% in 3
  frames (45:18 at 0.49); the extreme frames average 5–20 nits.
  - Candidates:
    - per-title chroma through `--chroma`;
    - the default at the pooled median 1.2;
    - a per-pixel taper of the request by source chroma (untested);
    - a P3-targeted pressure knee (rarely acts on E01);
    - per-shot chroma (E2, RC-v2).
  - Per-shot rules on source or output occupancy already failed against the user's verdicts (issue 4,
    calibration).
- [ ] Slider session 2 ([protocol](research/slider2-protocol.md)): 30 shots on six colour-unjudged
  films, chroma 1.0–1.5 × PTW strength 0–1 rendered through RC-v1. Two sittings: 18 shots, then 12
  new shots plus all 18 again blind. PTW repeat rule confirmed 2026-11-26; ReShade off for rating. Rendered (900/900
  cells verified) and assembled 2026-11-27; awaiting sitting 1.
- [ ] E2 per-shot colour controls in the renderer and E3 parity above request 1.3; then targets,
  controller and full-clip qualification against the approved colour and RC-v1 gates.

### 8. Speed (after the RC-v2 design; not started)

- [ ] User direction (2026-11-28): speed after the RC-v2 design (section 9). Target: as fast as
  possible; real time at 1080p on this machine is the user's ideal. No work has started.
- Baseline from the Vision Quest S01 encodes (`rc_encode.py`, GTX 1650 SUPER, 1080p): analysis 49
  ms/frame (20.4 fps), guarded delivery about 157 ms/frame (6.3 fps), whole episode about 212 ms/frame
  (4.7 fps), about 5× slower than real time.
- Order:
  1. Byte-identical speedups, each proven by P010 hash identity against renderer `95fa632c…8e5a`, so no
     requalification:
     - an analysis-only mode, since the analysis pass renders and encodes a v4 picture that is discarded;
     - a delivery mode without the internal lossless encode and packet spool when the host takes the
       P010 frames;
     - GPU efficiency: 175 synchronous device allocations per frame with the GPU busy 79%, scene-white
       histograms ~9.7 ms per formation, the 8-step guard ~19 ms per frame.
  2. Frame-changing speedups, such as fewer guard formations per frame (3+ now), as RC-v1.1 with the full
     gates rerun.

### 9. RC-v2 — a trained neural model (direction; design only)

- [ ] User direction (2026-11-28): RC-v2 should be a real trained neural model, post-trained on the
  user's feedback, with diffusion of particular interest. For now it comes before speed. Avoid
  HDRTV-style regressors and datasets (HDRTVNet, HDRTV4K and similar).
- Why RC-v1 has no network: the learned job was one amplitude per frame, and the guard rule computes its
  best value exactly. Candidate 01 lost to the formula (2.844 against 1.558 nits MAE); a network could at
  most tie. RC-v2 needs jobs the maths cannot do: per-shot preference, regional and semantic decisions,
  and detail lost to clipping.
- Proposal under discussion, not approved: RC-v1 stays the renderer and reference policy. The network
  adds a residual that starts at zero, so the untrained model reproduces RC-v1, and the hard gates stay
  in the maths. Diffusion generates only where clipping removed information: low resolution, one or few
  steps, edge-guided upsampling.
- Design facts: a torch port of the v3 formation exists (`tools/state_aware/proxy`, 320 wide); v4 has
  none. This GPU: 4.4 TFLOPS FP32, 8.8 FP16, no tensor cores, 4 GB with about 2.3 GB free.
- Hardware tiers (user proposal, 2026-11-28): neural RC-v2 on GPUs with AI acceleration (NVIDIA RTX,
  capable AMD such as the RX 7900 XTX or 9070 XT); the RC-v1 maths stays the budget tier for the rest,
  including GTX cards like the user's. With the zero-residual design, the budget tier is RC-v2 with the
  network off. Consequences:
  - The maths runs only on CUDA or CPU today, so AMD needs a non-CUDA GPU port of it (Halide Vulkan or
    D3D12) for either tier.
  - Model runtimes per vendor go through ONNX Runtime / Windows ML: TensorRT-RTX (RTX 30 series and
    newer), the AMD GPU provider, OpenVINO for Intel; DirectML is legacy.
  - Developing RC-v2 needs a capable GPU beyond this PC; judging pre-rendered clips works here.

### Deferred — backend/UI integration and qualification

Parked requirements, not part of the active task queue or a prerequisite for the model decision.
Resume only when the user reopens application work; do not run them in parallel with model work now.

- [ ] Identify backend adapter and UI entry points and implement the application-facing settings contract.
- [ ] Implement application model discovery/loading, matching package selection and safe model replacement without weakening integrity checks.
- [ ] Expose approved controls, persist job settings and present model identity, effective settings, limits and failures in the UI.
- [ ] Match application preview and export behaviour, including state reconstruction and cache invalidation on source/settings/model changes.
- [ ] Qualify backend/UI end to end: conversions, HDR signalling, performance, stability, model swaps and user workflows.
- [ ] User direction (2026-11-26): this library owns the model side (ONNX Runtime, running the models) but never encodes; it passes processed frames back to the host, which encodes. Frame contract chosen (option A): the qualified frames, left-sited 4:2:0 PQ BT.2020 limited range. Downstream risks measured at H1000 (lossless left-sited peak 974.8 nits): centred chroma upsampling 1178.4, CQ16 encode 1637.7. Qualify the host's actual encoder and player chain end to end here, and decide then whether to guard both sitings (option B) or hand back 4:4:4 (option C).

Artifact compatibility still matters for model evaluation: `Session` verifies the exact weight
SHA-256 and `.hxm` checks the source-model fingerprint. Same topology is not enough for a bare
weight swap; keep matching descriptors/code/weights and the semantic contract together. Native
package correctness is in phase 5; application discovery/loading/replacement remains deferred.

## Next-session work order and stopping boundaries

1. RC-v1 is qualified and approved for production at its qualified settings (user, 2026-11-28). Do not
   reopen its gates; colour settings other than 1.25/0.25 need them rerun.
2. Current focus (user, 2026-11-28): the RC-v2 design (section 9), discussion and research only until the
   user starts work. Speed (section 8) follows, byte-identical changes first.
3. The colour model (section 7) is parked; slider session 2 is optional.
4. Backend/UI integration, the frames-out API and the optional skin
   review stay parked. Before a product release, the host's lossy encode must be qualified or guarded.

The user authorized autonomous execution through the phases after each existing phase passes,
including implementation and bounded calibration. The later instruction that execution is up to
the assistant delegates technical phase reviews and continuation once their evidence gates pass;
it does not turn unresolved teacher choices into frozen decisions or authorize preference fitting.
Record and review the mathematical teacher/protocol only after calibration, before generating
targets or model training. Do not skip failed gates or reinterpret the historical goal as active.
At every phase boundary, review this active goal and the cited historical state-aware goal, record
evidence and limitations, then continue without waiving a failed gate or inventing calibration.
Final human HDR readiness and any shipping, production-default or backend/UI decision remain separate.
Preserve weights and sealed review history.

## Workspace relocation and operating instructions

The worktree was relocated from `C:/converter-project/halide-onnx-scene-director` into the parent
checkout's locally ignored `.worktrees/scene-director/`. Git administration remains under the main
repository's `.git/worktrees/halide-onnx-scene-director`; do not put source files there or rename that
administrative directory manually. The absorbed maths submodule has repaired absolute Git pointers.

All research/build artifacts were retained. The sealed ablation manifest, ready seal, original media,
and ratings are historical evidence: **do not rewrite old absolute paths inside hash-bound records,
render logs, validation JSONs, or signed/sealed receipts** just to cosmetically remove the old name.
Active source/runtime paths should resolve from their repository/script location instead.

On 2026-11-28, at the user's request, every `output.mkv` under `cmake-build-director/rc-v1/` (130 lossless
reference and probe deliveries, including the qualification runs) and the copy at `G:/output.mkv` were deleted:
93.5 GB. Their receipts, rows, plans, logs and hashes remain. Hashes in sealed records, such as
`rc-v1/qualification/archive.json`, now describe media that no longer exists; rerender from the pinned commands to
recheck them.

`tools/state_aware/rc_encode.py` (2026-11-28) encodes the user's SDR BT.709 files to `<name>_HDR.mkv` through RC-v1
at the qualified settings for personal viewing. Its NVENC CQ16 encode of the qualified frames is the host's own
unguarded encode under option A, so it is outside the qualification.

The old checkout contains only an empty `tools/state_aware` directory held by an existing PowerShell
tab in Tern. The assistant did not close or type into that terminal. If it still exists, the user can
run `Set-Location 'C:/converter-project/halide-onnx-lib/.worktrees/scene-director'` in that old tab and
then remove the empty old directory. Do not force-delete contents or terminate unknown user processes.

- [ ] **Blocked on the user terminal:** change out of the old directory, then remove the empty
  `tools/state_aware`, `tools`, and old checkout directories. Leave this unchecked until removed;
  the working checkout is already at the new path. Do not repeatedly inspect or kill the user's shell.

Python: `C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe`.
CVVDP environment: `C:/converter-project/cvvdp-venv/Scripts/python.exe` (only for a separately approved job).
Native build: Visual Studio 18 2026, MSVC x64, Release; Halide 21, GPU stream enabled, CUDA capability 75.
The relocated CMake configuration was regenerated successfully in place, including the two SDK
subbuilds. Existing archive hashes matched, so no SDK re-download was needed. The pre-move cache
snapshots are retained under `cmake-build-director/relocation-backup/`. Do not wipe this build tree.

Start the next session in the worktree, not `main`:

```powershell
Set-Location 'C:/converter-project/halide-onnx-lib/.worktrees/scene-director'
```

Review readiness, without playing media, recording ratings, or regenerating anything:

```powershell
& 'C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe' -B tools/state_aware/regression_review.py check
```

The review remains paused; that check is an operational verification, not a request to resume it.
`src/chroma_synth.cpp` now accepts an output directory (default relative to the caller's cwd) so a
future invocation cannot recreate the old checkout by following a hardcoded output path. This is
a path repair, not a change to the critic maths.

**Verified after relocation:**
- Git lists the new worktree on `scene-director`; the maths submodule resolves at its new location
  with its original commit. The nested worktree is locally ignored by the parent checkout.
- The pre-existing `docs/MODEL_CATALOG.md` change was preserved, not absorbed into this work.
  The catalogue, sealed ablation manifest and ready seal matched their pre-move SHA-256 hashes.
- `regression_review.py check` verified all 60 sealed HDR files and the existing **3/30** judgments
  from the new path. No media was played and no rating was added.
- CMake regenerated successfully; `halide_onnx_chroma_synth` built in Release from the new root.
  A bounded run wrote valid predictions and 215 stimulus records into an explicit temporary output
  directory; smoke outputs were removed, existing study outputs untouched.
- The nine Python scripts whose active absolute paths changed passed syntax compilation. Historical
  producer metadata and main-checkout dependency paths were not renamed.
- Commit-scope note: `e9b8a09` included the whole-file worktree versions of
  `tools/state_aware/{render_calib,skin_look_mask,skin_look_verify}.py`, including text the commit tool
  attributed as pre-existing; these were not path-only hunk selections. Published history is retained.

Small build command from the worktree (no training or media processing):

```powershell
& 'C:/Program Files/JetBrains/CLion 2026.1/bin/cmake/win/x64/bin/cmake.exe' --build cmake-build-director --config Release --target halide_onnx_chroma_synth --parallel 2
```

The old PowerShell directory lock is the only outstanding physical cleanup item; the checkout,
submodule, artifact access and CMake configuration are usable at the new location.

## 6. Evidence and documentation policy

This file is the only active goal/roadmap. Keep technical references and experiment evidence, but do
not turn archived TODOs or historical preference-model work into the current plan.

- [Model catalog](MODEL_CATALOG.md): implementation/history, not a second roadmap.
- [Earlier SD-net result](state-aware-execution/results-sd-net-3.md): trained prototype and baseline miss.
- [Synthetic damage results](research/loupe-synthetic-damage-results.md) and
  [bounded decoupling result](research/loupe-decoupling-results.md): scope and limits of the diagnostics.
- [Paused ablation record](research/regression-skin-look-ablation.md): commands, provenance and no-op findings.
- [Encrypted model format](encrypted-model-format.md): packaging reference.
- [v4 maths/native parity audit](research/v4-math-parity-audit.md): 160 static cases, temporal/cut
  probes, control mappings, validation gaps and coverage limits. The focused ShotWhite regression
  is registered but disabled until the known device-state/cut defects are repaired.
- Historical plans: `archive/ROADMAP.md`, `archive/research/loupe-forward-plan.md`,
  `archive/research/director-definitions.md`, `archive/state-aware-execution/goal.md`,
  `archive/state-aware-execution/model-goals.md`. These are superseded, not active commitments.

The handoff updates decisions/status only. Relocation also repaired active output paths, including an
optional output-directory argument for the synthetic critic tool; it did not change conversion maths,
model weights, sealed review media, saved ratings, or the user's mpv/terminal configuration.
