# Goal: the first integrated SD-net release candidate

**Authoritative goal, next-session prompt, and active TODO list — 2026-11-16.** Read this document
before continuing. It supersedes the plans in `archive/`; research reports remain evidence, not
competing instructions. Do not turn a proposal or an unanswered question below into user approval.

## Start here in a new session

- Worktree: `C:/converter-project/halide-onnx-lib/.worktrees/scene-director` on branch `scene-director`.
  The parent checkout `C:/converter-project/halide-onnx-lib` is on `main`; do not edit the wrong checkout.
- Canonical prompt: `C:/converter-project/halide-onnx-lib/.worktrees/scene-director/docs/GOAL.md`.
- Maths submodule: `ext/maths`; research and build artifacts remain under `cmake-build-director/`.
  Keep the initialized submodule and retained artifacts; do not recreate a checkout to resume.
- First delivery: a real, intent-conditioned SD-net RC connected to the backend and UI early, with
  versioned replaceable model packages. Model-quality qualification remains distinct from integration.
- Immediate next design step: resolve the open input questions in section 2 with the user. Do not
  start a new fit, render campaign, review redesign, or invent accepted controls while doing that.
- Current v4 evidence: [maths/native parity audit](research/v4-math-parity-audit.md). Static
  formation parity passes on the stated synthetic fixtures; default GPU device ShotWhite and the
  cut histogram fail their reference contracts. Do not generate temporal supervision or treat the
  shot-white/cut contract as frozen until those are fixed and tested.
- Accepted latest direction: **highlight expansion**, separate from chroma controlled by the existing
  maths. The user wants to rename "Colour Intent". No onset knob, input scale, or new name is agreed.
- No preference fitting. Do not resurrect archived taste-model/A-B-label training objectives.
- The skin-LOOK review is paused, with saved judgments preserved; it is not an RC prerequisite.
- User preferences: compact readable code, no unnecessary abstraction or code comments; serial G:
  media I/O, derived data on C:, heavy jobs BelowNormal, remove only owned regenerable intermediates.
- Delegation: no Carbon agents. User prefers OpenCode Go / DeepSeek v4.1 Flash 0731. Per-call model
  override was disabled in this harness; use direct implementation unless the actual configured agent
  model is verified to meet that restriction. Do not silently substitute a Carbon-backed role.

## 1. Deliverable and scope

Build the first useful **scene-aware, intent-conditioned SD-net RC** and connect it to the converter
backend and UI early. Generate HDR ourselves through our maths/native pipeline. The model uses
shot observations plus explicit user requests to drive a small, bounded set of existing conversion
controls; it does not infer the user's taste from the pixels or become a second rendering engine.

Develop the model contract, mathematical supervision, and backend/UI integration in parallel.
Later compatible SD-net models and Loupe improvements should replace components through that
interface, rather than require rebuilding the application integration every time.

**No preference fitting for RC-v1.** No learned taste/utility model, Bradley-Terry/PL preference fit,
A/B-label distillation, or ranking objective trained from human picks. Human inspection can identify
bugs and check visible quality; it is not the supervision that teaches this model what to prefer.
The current skin-only review and further halo/banding research do not block RC work.

## 2. Define the user inputs

The agreed concepts are a highlight-expansion request, a separate chroma request through the existing
maths, and a hard shot-level luminance ceiling. **Their complete model/UI contract is not frozen.**
Current LOOK/budget/AMP controls are implementation primitives, not already calibrated intent axes.

### Highlight expansion — agreed direction; input definition still open

The user chose **highlight expansion**, not general scene exposure or a combined brightness/colour
control. Working meaning: request additional luminance for eligible highlights relative to a declared
reference. The model must use scene information and the explicit request, not guess a preferred look.

Separate the following rather than overload one "HDR Strength" label:

- **Request:** how much highlight expansion is wanted. Its units and exact target law are undecided.
- **Eligibility policy:** which regions count as expandable highlights and how the transition is made.
  This is not automatically a user input. Bright pixels are not necessarily specular highlights.
- **Constraints:** the output ceiling, average-light budget, midtone/shadow protection, highlight-detail
  preservation and temporal stability. These are not hidden extra functions of the amount control.

The requested outcome does not require a dark shot to hit the ceiling or justify inventing a bright
pixel. Changing this request should not mean uniformly brightening the scene or raising saturation.
The existing 203-nit diffuse-white convention and highlight headroom/area/local-contrast diagnostics
are useful starting evidence, not approval of a particular target curve or automatic classifier.

**Questions to settle with the user before changing the interface or generating labels:**

1. What should the final input be called: HDR Strength, Highlight Expansion, or another name?
2. What physical quantity should its value request: extra stops, a normalized fraction of a fixed
   expansion law, or another explicitly defined quantity? **No scale/range was accepted.**
3. What is the reference for that request: the source-faithful mapping at the declared reference white,
   or a specified analytic baseline? Define zero, any neutral/default value, and the maximum.
4. How should highlight eligibility distinguish diffuse whites, emissive/specular content and noise?
   What source/shot features, protected regions and transition width make that policy reproducible?
5. Should onset remain an internal analytic/scene-aware policy, or be an exposed input? The earlier
   "highlight amount + onset" split was a proposal; **the user did not accept an onset input**.
6. When ceiling or budget prevents the request, what roll-off/detail behavior and "limited by constraints"
   status should the backend/UI show? Define achievable response and interaction tolerances.

Conditional verification should hold chroma request and ceiling fixed and report highlight headroom,
area, local contrast, midtone/shadow drift, eligible coverage and constraint saturation. These are
diagnostics, not independent scores to maximize or evidence that raw AMP_MAX equals HDR strength.

### Chroma control — existing maths; replacement name and scale open

The user confirmed that the separate colour control should control **chroma through the maths already
implemented**, not global luminance and not learned taste. "Colour Intent" is a temporary label that
the user wants to rename. Do not introduce a new colour model merely to rename this input.

Existing hue/neutral/skin/sky protections, gamut limits and the hard peak remain relevant constraints.
The implemented `look` request also sets PTW strength `clip(0.25+2(look-1.25),0,1)`, enables the
shadow taper above 1.25, and drives hue-hold/allocation. PTW strength saturates at look 1.125/1.625;
hue-hold theta saturates at request 1.30 and kappa at 1.25. The interior allocation preserves Y,
but channel clamping and frame projection can move luminance. Measure that interaction rather than
assume LOOK is perfectly chroma-only. Near-neutral/black pixels cannot supply a reliable hue target.

**Open questions:**

1. What is the agreed replacement name (for example, Chroma Expansion or Colour Intensity)?
2. Should its units expose an existing math parameter, or a normalized request mapped to that parameter?
3. What are neutral/minimum/maximum behavior and the supported domain? Is attenuation below the neutral
   setting required, or expansion only? No [0,1] scale or endpoint law is approved yet.
4. How do the existing protections and highlight expansion limit the chroma request, and how is that
   reported to the user? Freeze interaction tests with representative neutral, skin, sky and saturated content.
5. Should PTW strength remain coupled to the chroma request, or become a separate internal/public
   parameter? The public FPL field exists, but native v4 derives strength from `look`.

### Highlight/luminance ceiling — a hard per-shot output limit

`highlight_peak_nits = H` is the **maximum permitted emitted highlight/luminance level for the shot**.
For example, H = 1000 nits means no output highlight may exceed 1000 nits. It is a ceiling, not a
request that every shot attain 1000 nits, and not an inferred property of the viewing display.

- Supply H to the model as context, but enforce it analytically outside the model on the delivered
  linear-light result. The model cannot raise or trade away this limit.
- Require finite, nonnegative output and `Y_out <= H` in the declared BT.2020 luminance convention.
  Retain the existing per-channel cap as well (`0 <= R,G,B <= H`); a luminance-only check must not
  permit an out-of-range coloured channel. Verify the encoded/decoded output with a documented
  numerical tolerance and suitable headroom, rather than claim exact real-arithmetic bounds after encoding.
- Use roll-off/budget allocation to preserve highlight structure; satisfying the cap by flattening
  highlights is not sufficient quality. Apply the cap after model-driven processing and temporal smoothing.
- Keep H shot-stable; cut handling and user changes must be explicitly defined. Invalid or unsupported
  values fail validation. Input normalization and the supported training range are still to be frozen.

**Open contract questions:** final public name, supported numeric range and normalization, behaviour
when the user changes H within a shot, and the exact post-encoding tolerance/headroom policy. The
example 1000-nit ceiling is agreed semantics, not approval of arbitrary parameter ranges or a new CLI.
The native output-ceiling primitive is `--display-peak`; formation and projection enforce it in
linear light. Native does not enforce FPL's `neutralWhiteNits <= targetPeak` rule, and the current
defaults are endpoint 1500 / ceiling 1000. Decide whether the RC contract requires endpoint <= H.
The float cap is not proof of an encoded 4:2:0 bound; the peak-guard reference is not ported.

**Display Peak is rejected as a model intent input.** Display hardware capability, Windows HDR state,
and playback tone mapping are separate from this conversion limit. Existing `--display-peak` is a
legacy CLI name for the native output ceiling; this documentation change does not rename the CLI.
The RC contract must expose the clearer highlight-ceiling semantics, without pretending that a new
flag or runtime integration already exists. HDR metadata reports the actual output appropriately;
equal MaxCLL/MaxFALL is not evidence of equal pixels.

## 3. Useful training targets — mathematical supervision, not preference fitting

1. Freeze title-separated train/validation/test sets and source windows before teacher search.
2. After the open input definitions are approved, vary source/shot content, highlight expansion,
   the separately named chroma request, and H over the supported domain. The same scene at different
   settings must have deliberately different target requests when physically achievable.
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

## 5. Active TODOs — first RC, not more meter research

- [ ] **Resolve the questions with the user, then freeze RC-v1:** input names, highlight request/scale,
  chroma request/scale, H, reference/eligibility policy, target laws, observations/state, supported domain,
  bounded native output controls, cut/reset rules and tolerances. Do not invent acceptance from examples.
- [ ] **Build mathematical supervision:** reproducible candidate generation/teacher search, explicit
  feasibility and target criteria, varied intent inputs, and title-separated evaluation. No preference fitting.
- [ ] **Train the smallest useful conditional model:** compare with the fixed default and a simple
  analytic policy at matched constraints. Verify that intent inputs cause the intended behavior;
  report misses and unsupported domains honestly rather than increase capacity by default.
- [ ] **Package and integrate in parallel:** export real weights and their matching AOT graph through
  the ONNX/Halide/.hxm path; version schema, units, normalization, state, and input/output shapes.
  Load once per session, expose model identity and intent controls in the UI, and verify model outputs
  actually drive the conversion. Keep peak/budget enforcement, temporal safeguards and cut resets native.
- [ ] **Qualify the integrated RC:** full-clip correctness, HDR signalling, latency, stability and visible
  benefit on appropriate held-out material. Inspect meaningful changed outputs, not no-op pairs.
  A successful load or inference is not evidence of improved image quality.

An **experimental integrated model** enables backend/UI testing early. A **quality-qualified RC**
additionally needs evidence that its decisions are useful under the stated intents and constraints.
Do not blur these milestones. No automatic shipping or default change follows from a research score.

Compatible models should be swappable without redesigning the application. Weight-only swaps require
compatible compiled graphs; architecture/operator changes need matching AOT code and a versioned
package. Reject incompatible packages explicitly. Later SD-net variants and Loupe work follow this
first end-to-end delivery, rather than displace it.

## Next-session work order and stopping boundaries

1. Confirm any unresolved section-2 decisions conversationally; only then write a versioned contract.
   Agreement on highlight expansion does not select stops vs [0,1] or approve an onset knob.
2. Map the contract to existing native controls and the actual backend/UI package-loading surface.
   The backend/UI location and adapter API are not fixed by this document; inspect them instead of guessing.
3. Define non-preference supervision, feasible examples, title split, simple baselines and acceptance
   criteria before a training run. The old LOOK-only preference-derived labels are not RC-v1 targets.
4. Implement integration in parallel with that data/model work. Use a genuine trained artifact for
   inference tests; no random controller, no-op or fixed preset relabelled as the release candidate.
5. Qualify the integrated RC and report unsupported domains/failed criteria. Further meter research or
   optional human review is scoped separately and does not silently replace this delivery sequence.

No training is running, no intent-conditioned RC has yet qualified, and no new default/ship decision
has been made. The useful proof so far is scaffolding, diagnostic evidence and a working native chain.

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
