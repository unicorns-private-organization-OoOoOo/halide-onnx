# Goal: the first integrated SD-net release candidate

**Authoritative goal and active TODO list — 2026-11-16.** This document supersedes the roadmaps,
model goals, director definitions, and Loupe forward plan preserved under `archive/`. Research
reports remain evidence, not competing instructions. Update this file when the goal changes.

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

The first contract has two intent axes and one hard limit, alongside source/shot observations.
The following are desired semantics, not a claim that the existing LOOK/budget knobs already obey
them. Freeze the mathematical mappings, tolerances, and supported ranges before generating labels.

### HDR Strength — requested highlight expansion, not exposure

`hdr_strength` is a normalized request in [0,1] for **how much of the permitted HDR highlight
expansion to use where the source contains suitable highlights**.

- 0: source-faithful luminance mapping at the declared diffuse-white reference, with no additional
  HDR highlight-expansion request. This is still an HDR-encoded output, not an SDR preview.
- 1: the full expansion prescribed by the frozen analytic target law, subject to the shot's hard
  peak, average-light budget, detail preservation, and other safety constraints.
- Intermediate values interpolate the expansion request according to that declared law. They are
  not a percentage increase in every pixel, global exposure, contrast everywhere, or a saturation knob.
- Preserve diffuse/midtone placement and shadows. A dark shot need not reach the ceiling; do not
  manufacture a bright pixel or lift the whole scene merely to hit a scalar target.

Use the current 203-nit diffuse-white convention for RC-v1. Verify conditional response with colour
intent and peak held fixed: highlight headroom (`log2(P99.9(Y_out)/203)`), area above 203 nits,
highlight local contrast, and source-relative midtone/shadow drift. Report masks/coverage and
constraint saturation. These are a diagnostic vector, **not a score to maximize blindly**.
The exact strength-to-target curve remains a contract task; do not assume LOOK or AMP_MAX alone is it.

### Colour Intent — requested chroma expansion, not learned taste

`colour_intent` is a normalized request in [0,1] from **source-faithful colour to stronger,
mathematically bounded chroma expansion** under the same luminance request.

- 0: the source-faithful chroma reference under the selected tone/luminance mapping; not grayscale.
- 1: the upper chroma-expansion request defined by the frozen colour law, not arbitrary saturation.
- Preserve hue direction, neutrals, and the declared skin/sky protections; remain inside the chosen
  output gamut and peak constraints. This is not a hue-rotation control or a film-style classifier.
- Increasing colour intent should primarily change chroma where eligible, not secretly increase
  exposure or HDR strength. Measure cross-axis effects instead of assuming complete independence.

Verify chroma magnitude/gain and hue deviation on source-fixed, chromatically reliable regions,
neutral drift, protected-region behavior, and luminance drift. Near-neutral/black pixels do not
provide a meaningful hue target. Define the colour law and endpoints before labels are generated.
Current LOOK combines multiple operations; its numeric value is not this normalized intent directly.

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

**Display Peak is rejected as a model intent input.** Display hardware capability, Windows HDR state,
and playback tone mapping are separate from this conversion limit. Existing `--display-peak` is a
legacy CLI name for the native output ceiling; this documentation change does not rename the CLI.
The RC contract must expose the clearer highlight-ceiling semantics, without pretending that a new
flag or runtime integration already exists. HDR metadata reports the actual output appropriately;
equal MaxCLL/MaxFALL is not evidence of equal pixels.

## 3. Useful training targets — mathematical supervision, not preference fitting

1. Freeze title-separated train/validation/test sets and source windows before teacher search.
2. Vary source/shot content, HDR Strength, Colour Intent, and H within the declared supported domain.
   The same scene at different intent settings must have deliberately different target requests.
3. Generate candidate conversions with the existing maths/native chain. Use a **fixed analytic target
   law or bounded teacher search**: reject hard-constraint violations, track the declared intent target,
   check validated artifact/temporal constraints, and apply a deterministic, predeclared tie-break
   such as lower processing cost. No selection based on what a fitted taste model predicts we like.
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

- [ ] **Freeze RC-v1 contract:** observations/state, the two intent axes, H, mathematical target laws,
  units/normalization, supported domain, bounded native output controls, cut/reset rules, and tolerances.
  Define a meaningful small control set; do not silently restrict the director to colour alone.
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

## 6. Evidence and documentation policy

This file is the only active goal/roadmap. Keep technical references and experiment evidence, but do
not turn archived TODOs or historical preference-model work into the current plan.

- [Model catalog](MODEL_CATALOG.md): implementation/history, not a second roadmap.
- [Earlier SD-net result](state-aware-execution/results-sd-net-3.md): trained prototype and baseline miss.
- [Synthetic damage results](research/loupe-synthetic-damage-results.md) and
  [bounded decoupling result](research/loupe-decoupling-results.md): scope and limits of the diagnostics.
- [Paused ablation record](research/regression-skin-look-ablation.md): commands, provenance and no-op findings.
- [Encrypted model format](encrypted-model-format.md): packaging reference.
- Historical plans: `archive/ROADMAP.md`, `archive/research/loupe-forward-plan.md`,
  `archive/research/director-definitions.md`, `archive/state-aware-execution/goal.md`,
  `archive/state-aware-execution/model-goals.md`. These are superseded, not active commitments.

No converter, model, review media, ratings, or CLI behavior is changed by this documentation consolidation.
