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
- Immediate next design step: freeze the model and native evaluation contract. Input names and the
  agreed scales are settled; target calibration, output authority and temporal qualification are
  not. This TODO setup does not itself launch a fit, render campaign or application work.
- Current v4 evidence: [maths/native parity audit](research/v4-math-parity-audit.md). Static
  formation parity passes on the stated synthetic fixtures; default GPU device ShotWhite and the
  cut histogram fail their reference contracts. Do not generate temporal supervision or treat the
  shot-white/cut contract as frozen until those are fixed and tested.
- Accepted RC interface: **Highlight Expansion, Chroma Expansion, Path to White, Highlight Ceiling**,
  plus advanced **Shadow Colour Protection** and **Sky/Pastel Protection** switches. Keep v4's
  rendering maths and protections; do not replace it with v3 or a second tone mapper.
- No preference fitting. Do not resurrect archived taste-model/A-B-label training objectives.
- The skin-LOOK review is paused, with saved judgments preserved; it is not an RC prerequisite.
- User preferences: compact readable code, no unnecessary abstraction or code comments; serial G:
  media I/O, derived data on C:, heavy jobs BelowNormal, remove only owned regenerable intermediates.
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
| Highlight Expansion | Request v4's highlight-weighted luminance expansion, not global exposure or saturation | 0–100%; 0 requests no additional luminance expansion above the 203-nit source mapping, 100% is anchored to the current v4 expansion target. No startup default was specified in the accepted proposal |
| Chroma Expansion | Colour expansion through the existing v4 request, hue hold and allocation maths | Request ratio 1.00–1.50; default 1.25. Not a guaranteed output saturation multiplier |
| Path to White | Pull eligible near-whites toward the adapted neutral rather than amplifying their residual tint | On/Off plus strength 0–100%; default On, 25% (k=0.25) |
| Highlight Ceiling | Maximum permitted output level for the shot, not a level the shot must attain | Nits; default 1000. Supported range and post-encoding tolerance remain to be qualified |

### Highlight Expansion: approved intent, response law still to freeze

Keep the existing v4 formation; the model coordinates its bounded controls shot by shot. The
0–100% scale is a normalized request, not a renamed `AMP_MAX` slider. Zero does not bypass v4's
chroma/protection processing. A dark shot need not reach the ceiling, and increasing the request
must not become a uniform scene exposure or saturation change.

**The numerical 100% anchor is not frozen.** "Current v4 expansion target" must be pinned to a
specific reference configuration, source/shot observations and measurement stage before teacher
generation. It does not mean the raw 1500-nit amplitude endpoint, an unspecified post-budget
endpoint, or the delivered Highlight Ceiling. Likewise the approved percentage endpoints do not
choose the interpolation law or startup default.

Implementation work must define the reference-relative target, the internal eligibility policy,
the mapping to existing controls, and the measurement of achieved versus requested expansion.
Keep the mean-light budget and ceiling explicit constraints, not hidden extra functions of the
slider. Define constraint-limit reporting: distinguish budget/endpoint/ceiling limits and report
plateaus honestly rather than pretending that every percentage produces a distinct render.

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

Native currently permits endpoint 1500 / ceiling 1000, unlike FPL's endpoint <= peak rule. This
interface approval does not silently impose that FPL rule or change the current renderer defaults;
resolve the internal endpoint/ceiling policy in the calibrated mapping.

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

### 1. Model and mathematical contract

- [ ] Freeze SD-net output parameters, authority, units, bounds and shot-scalar/map scope.
- [ ] Freeze Highlight Expansion reference, 0–100% target law, interpolation and startup default.
- [ ] Freeze mean-light budget, endpoint/ceiling policy and JD4 detail interactions.
- [ ] Freeze supported Highlight Ceiling domain and linear/encoded-output tolerances.
- [ ] Define versioned intent/feature/state tensors, layout, units and normalization.
- [ ] Pin source colour/range/transfer, preprocessing, crop/resize and feature extraction stage.
- [ ] Pin one existing skin/face policy across teacher and inference without resuming the paused review.
- [ ] Freeze switch interactions and legitimate no-op expectations, including PTW Off versus On at zero strength.

### 2. Native model-evaluation prerequisites

- [ ] Wire independent PTW strength through native evaluation and validate the approved control domains.
- [ ] Repair device ShotWhite valid-frame EMA and fallback handling; pass and enable its regression.
- [ ] Repair and qualify cut histogram, cut/flash decisions and reset precedence in the declared source domain.
- [ ] Define and verify state initialization, update timing, seek/preroll, restart, job boundaries and setting/model changes.
- [ ] Validate unsupported sources, unavailable state, malformed packages and invalid/non-finite model outputs without silent substitution.
- [ ] Record requested/effective controls, constraint saturation and legitimate no-ops in the standalone evaluation harness.

### 3. Mathematical supervision and evaluation protocol

- [ ] Freeze source windows, title-separated splits and held-out intent combinations before teacher search.
- [ ] Freeze non-preference teacher objectives, bounded search, deterministic tie-breaks and infeasible/ambiguous-target handling.
- [ ] Freeze numerical, interaction, temporal, latency and memory acceptance gates before evaluation.
- [ ] Generate v4 supervision across all approved controls using source-only model observations.
- [ ] Audit and pin dataset provenance, renderer/features/skin policy, settings and source hashes; reject leakage and invalid or mislabeled targets.

### 4. Train and evaluate the RC-v1 model

- [ ] Choose the smallest useful compiler-supported conditional architecture with explicit output bounds and no unused intent inputs.
- [ ] Train real RC-v1 candidate weights from the frozen mathematical supervision.
- [ ] Compare the candidate with fixed v4 and a simple analytic policy on held-out titles/intents at matched constraints.
- [ ] Inspect meaningful render differences and joint-control edge cases; address failed gates without preference fitting.

### 5. Standalone native RC qualification and artifacts

- [ ] Export the candidate through ONNX/Halide AOT with matching descriptors and weights, including .hxm where applicable.
- [ ] Prove training-reference, ONNX and native CPU/CUDA inference parity for the intended delivery targets.
- [ ] Qualify full clips in the standalone native harness for caps, encoded headroom, HDR signalling, temporal stability, fallback and cuts/flashes.
- [ ] Measure model/evaluation latency and memory at supported workloads and enforce the frozen resource budgets.
- [ ] Archive a reproducible candidate package and evidence: graph/weight/descriptor identity, semantic schema, settings, training recipe and supported-domain limits.

### 6. RC-v1 model decision

- [ ] Review the model's rendered results and evidence with the user and record a qualified/rejected RC-v1 decision without automatically shipping or starting integration.

A trained/exported artifact is a candidate, not automatically a qualified RC. Model qualification
requires the frozen numerical/temporal gates and useful rendered behaviour under the agreed inputs.
Human inspection can identify defects and judge readiness; it does not supply preference-fit labels.
No automatic production-default or shipping change follows from the model decision.

### Deferred — backend/UI integration and qualification

Parked requirements, not part of the active task queue or a prerequisite for the model decision.
Resume only when the user reopens application work; do not run them in parallel with model work now.

- [ ] Identify backend adapter and UI entry points and implement the application-facing settings contract.
- [ ] Implement application model discovery/loading, matching package selection and safe model replacement without weakening integrity checks.
- [ ] Expose approved controls, persist job settings and present model identity, effective settings, limits and failures in the UI.
- [ ] Match application preview and export behaviour, including state reconstruction and cache invalidation on source/settings/model changes.
- [ ] Qualify backend/UI end to end: conversions, HDR signalling, performance, stability, model swaps and user workflows.

Artifact compatibility still matters for model evaluation: `Session` verifies the exact weight
SHA-256 and `.hxm` checks the source-model fingerprint. Same topology is not enough for a bare
weight swap; keep matching descriptors/code/weights and the semantic contract together. Native
package correctness is in phase 5; application discovery/loading/replacement remains deferred.

## Next-session work order and stopping boundaries

1. Start with phase 1: freeze the model's actual output authority and calibrated Highlight Expansion
   target, without reopening the approved controls or relabelling AMP_MAX.
2. Complete the native evaluation prerequisites and state/feature contracts before using them in
   supervision. Preserve v4; independent PTW wiring and temporal fixes are not a new renderer.
3. Freeze the data split, teacher protocol, baselines and gates before generating targets or fitting.
4. Train, export and evaluate actual model candidates through the standalone native harness. Use
   bounded, reproducible jobs; report failed criteria rather than silently loosening them.
5. Present the candidate's rendered evidence for the RC-v1 model decision. Backend/UI work stays
   parked until separately reopened; neither it nor the optional skin review blocks this decision.

This update creates the plan only. No training, render campaign or integration work has started.
The approved control surface stands; production defaults, model weights and ship decisions are unchanged.

## Workspace relocation and operating instructions

The worktree was relocated from `C:/converter-project/halide-onnx-scene-director` into the parent
checkout's locally ignored `.worktrees/scene-director/`. Git administration remains under the main
repository's `.git/worktrees/halide-onnx-scene-director`; do not put source files there or rename that
administrative directory manually. The absorbed maths submodule has repaired absolute Git pointers.

All research/build artifacts were retained. The sealed ablation manifest, ready seal, original media,
and ratings are historical evidence: **do not rewrite old absolute paths inside hash-bound records,
render logs, validation JSONs, or signed/sealed receipts** just to cosmetically remove the old name.
Active source/runtime paths should resolve from their repository/script location instead.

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
