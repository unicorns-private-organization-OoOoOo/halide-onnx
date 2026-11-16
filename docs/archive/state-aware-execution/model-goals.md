# State-aware model: goals and roadmap

> Archived 2026-11-16. Superseded by [the current SD-net RC goal](../../GOAL.md).
> Original location: `docs/state-aware-execution/model-goals.md`. Historical model sizes, training
> plans and TODOs are not active commitments. `goal.md` is the adjacent archived predecessor;
> other bare document names refer to the original `docs/state-aware-execution/` directory.

The living plan for the learned part of the project. `goal.md` holds the theory and milestone table; this file holds what the model is for, what it must and must not do, and the order of work.

## What we want
A small learned **controller** that steers deband (D), detail (E) and, later, formation (F) jointly and spatially. Every stage acts with knowledge of what the others did and will do, under one shared brightness budget. It must improve quality, measured as a Pareto vector of metrics, and stay cheap enough for real-time GPU playback.

## What the model is (and is not)
- **Model 1:** a bounded controller of about 10k parameters on a 120×68 grid.
  - Inputs are about 20 features: source properties, the actual stage state, global moments and temporal history.
  - Outputs are D-strength and E-gain maps, bounded by a sigmoid and applied inside the existing analytic gates.
  - The budget and per-channel peak are enforced analytically, outside the network.
- **Model 2 (only if model 1 shows value):** a bounded luminance request inside F, $\tilde T = Wy + Ay^5 + h$, projected onto the budget before chroma allocation. It must be re-checked for colour.
- **Not planned:**
  - Networks that replace D/E and output pixels directly.
  - Per-tile stage-order switching.
  - Anything trained against our own converter's HDR output as "ground truth".

## How it learns (no HDR ground truth)
1. **Teacher search:** on short train windows, search 4–8 joint policy coefficients on the native GPU chain. Reject constraint failures, keep the Pareto set, and pick using artifact tolerances fixed in advance plus a target detail interval.
2. **Distillation:** train the controller in PyTorch to reproduce the teacher's maps, with Huber loss on the controls.
3. **Synthetic SDR pairs:** known quantisation, blur and noise. Source grain does **not** need to be preserved (see below), so removing it is not penalised.
4. **Penalty terms:** hinge penalties over metric tolerances; CVaR for tails; a soft fixed-reference contour surrogate; flicker on source-fixed correspondences.
5. **Preference last:** blinded HDR sequence A/B tests choose between surviving candidates.

## Deployment
Export the controller to ONNX (Conv/Relu/Sigmoid) and compile it with this repo's ONNX→Halide emitters into the same CUDA pipeline as the native D/E/F chain (`state_aware/`). Features, bilinear control upsampling, temporal EMA (reset at cuts) and the budget projection are native Halide. Overhead target: ≤ 5 % of the chain, including features.

## Anti-gaming rules
- Locked test titles (VisionQuest, The Odyssey) are never used for tuning or teacher search.
- Every metric is reported as part of a vector. There is no single weighted score.
- Every metric must be validated synthetically before use; the M2 contour loophole is the example.
- The controller must beat both independently tuned stages and a hand-written joint rule, at matched budget and detail.
- **Long-form check:** run whole feature films end to end and look for drift, pumping, flicker, and failures on rare content (night, fog, credits, fades, VFX, skin). Report worst-scene lists, not just means.

## Source grain and the planned grain stage
- Source grain retention is **not** a goal. A synthetic film-grain stage is planned for the converter. It will sit **after F and before the final budget projection** (`D > E > F > grain > project`), so F never amplifies it and the budget and peak guarantees hold on delivered pixels.
- No grain generator exists yet. Until one does, evaluation runs **without grain**, and banding is judged on the ungrained output, which is conservative because grain would mask some banding.
- Consequence: Gaussian D's grain removal is acceptable. D vs Dg is chosen on banding, halo and cost alone.
- **Scoring once grain exists:** score halo, detail, orthogonal energy and flicker on the **pre-grain** output. Grain would otherwise register as halo excursions, orthogonal energy and inter-frame residual. Score contour and the budget/peak checks on the grained final output. Alternatively, give the F baseline the identical grain realisation per frame so that grain cancels in every baseline-relative metric.

## Data
- Trailers: dense coverage of many titles at low cost.
- More titles beat more frames from the same titles. Split by title.
- Feature films are a held-out long-form stress test. They may later contribute a few sampled scenes to training, but never whole films.

## Status
- **M1 (done):** metrics, data, harness.
- **M2 (done):**
  - Common budget rule fixed.
  - E>F is the primary order and F>E the challenger.
  - The contour metric was replaced by a fixed-reference version; Gaussian D reduces step severity.
- **Ingest v2 (done):** 31 titles, 13,900 frames, letterbox crops; NVDEC is bit-exact (`results-ingest-v2.md`).
- **M4 analytic baselines (done):**
  - Native D and grain-preserving Dg are built.
  - The joint rule failed its gates.
  - The frozen comparator was first `Dg>E>F`. After the deband-strength sweep it is **`D@4>E>F`** (`results-m4-deband-floor.md`).
  - The uncapped joint E rule improves drift and peaks at full reach.
  - **Frozen (user-approved after visual review): `D@4>E>F` fixed-chain comparator, and JD4 (D@4 + joint E) as the analytic joint baseline the learned controller must beat** (`results-m4-jd4.md`).
  - Controller plumbing runs on the GPU and matches the Python reference. Overhead is ≈3 ms (features 1.6 ms, network ≈1.3 ms), against a ≈0.6 ms target.
- **M3 (done):**
  - Native CUDA chain at 8–13 ms per 1080p-width frame, with parity met.
  - Matched-detail sweep done: **E>F wins at equal detail** (`results-m3-sweep.md`); F>E is dropped to an ablation.

## Next steps
1. Fair-reach sweep with common cohorts and title-clustered CIs; JDg causal ablation.
2. Acceptance gates and tolerances, synthetic grain/texture cases, visual crops.
3. Extract longer consecutive windows and check exposure pumping from per-frame budget scaling.
4. **M4:** feature extraction plus a fixed-weight controller in the native chain; measure overhead against the 5 % target.
5. **M5:** teacher search on the native chain, distil the controller in PyTorch, compile via ONNX→Halide, evaluate on validation.
6. **M6:**
   - Ablations (no cross-stage features, no temporal state).
   - Locked-title and feature-film evaluation.
   - Blinded HDR review.
   - Only then consider model 2 (luminance request inside F).

## Decision 2026-10-22: learned detail control benched
- **Shipping chain:** JD4 (D@4 deband + analytic slope/headroom-aware E + v3 F + common budget).
- **The learned two-basis mixer** (`results-m5-mix-v2.md`, ≈ −1.5 % halo, all metrics non-inferior) and the edge rule are **benched**, not shipped. The code stays in `tools/state_aware/proxy/`.
- **Unresolved:** whether halo can be traded against drift. That needs a drift-hinge sweep on the same report set.
- **Next work:**
  1. Port JD4's E rule to native Halide.
  2. Final evaluation: locked test titles, a feature film, and blinded HDR A/B.
  3. Converter integration.
