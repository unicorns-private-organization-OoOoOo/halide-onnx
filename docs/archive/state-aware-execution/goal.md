# State-Aware Execution: goal

> Archived 2026-11-16. Superseded by [the current SD-net RC goal](../../GOAL.md).
> Original location: `docs/state-aware-execution/goal.md`. The historical architecture, milestones,
> source paths and storage policy below are not current instructions. Bare document names refer to
> the original `docs/state-aware-execution/` directory, unless explicitly linked.

This builds on `concept.md`. It was worked out with the read-only `astra` consult (`aishenji/gpt-6-astra`) over three rounds.

## What we want

The SDR→HDR stages should work **together**, not each one blind:

- deband (D);
- smooth-chroma v3 formation (F), in `just-testing-something-here/src/generators/SmoothChromaV3Formation.cpp`;
- detail enhancement (E).

A small model is **taught** to steer them jointly. It works from **properties of the frame** (per-pixel and per-tile values such as luminance, chroma offsets $z = RGB/Y - 1$, local range, deband gate, tone slope, skin/cast/protect maps, and formation amplitude), not from the raw image. It uses custom emitters in this compiler and runs through our AOT path.

**Awareness**, concretely:

- **Shared feature maps:** every stage's controller reads the actual state the other stages produce.
- **End-to-end training:** an upstream stage is optimised for its downstream consequences.
- **Spatial contracts:** grid, halo, boundary, colour basis and units are explicit for every stage.

Stages don't communicate with each other on their own. Every dependency is an explicit tensor edge.

**"Optimal" covers quality and throughput.** Each stage knows how the others affect the result, so the system can choose where to spend work as well as how strongly to apply each stage: skip or weaken a stage where its effect will be undone or is invisible downstream. Cost (GPU time per frame) is reported next to the quality metrics, and an order or controller that costs more must earn it in quality.

**Stage order is not fixed.** It is a variable we must settle against the metrics below.

## Formulation

Keep the analytic stages. Add a small shared controller that predicts **bounded modulation** of their strengths:

$$S_1 = \text{stage}_1(X;\alpha),\quad S_2=\text{stage}_2(S_1;\beta),\quad H=\text{stage}_3(S_2;\gamma)$$

- **Controller:** per-tile (start at 32×32), 6 normalised tile features → 16 hidden → 2 bounded outputs, as 1×1 convs. Output is bilinearly upsampled inside the consumer stage.
  - About 0.5 MFLOP per 1080p frame for the network itself. Feature extraction and upsampling dominate the cost.
- **Learned initially:** deband strength and detail gain/floor only. Formation parameters stay fixed.
  - Formation's input derivatives are still needed when training upstream stages.
- **Pixel-level structure stays analytic:** gates, floor ramps and protection maps. The controller only scales their strength.
- **Hard constraints are built into the parameterisation, not added as penalties:**
  - finite and non-negative output;
  - peak-bounded;
  - luminance-only, ray-scaling D and E;
  - a common original-frame budget for every order.

## Stage order: candidates and theory

| Order | Status |
|---|---|
| D → E → F | Candidate. Closest to the existing sharpening study. |
| D → F → E | Candidate. Enhance the actual HDR result, then re-enforce peak/budget. |
| D → E_pre → F → E_post | Candidate, with total enhancement and cost matched to the others. |
| F → D_HDR → E | Only if contours appear mainly after formation. Needs an HDR-domain deband. |
| E → D → F, E → F → D, F → E → D | Lower priority; none is ruled out by theorem. |

Why order matters, for the quintic tone $T = Wy + Ay^5$ with moment-budget amplitude $A = \beta W m_1/m_5$, $m_k = \text{mean}(y^k)$:

$$\Delta T_i = (W+5Ay_i^4)\,\delta_i + y_i^5\,\Delta A,\qquad
\Delta A = \beta W\frac{m_5\,\text{mean}(\delta) - 5m_1\,\text{mean}(y^4\delta)}{m_5^2}$$

- **Enhancing before formation is not equivalent to enhancing after it with any fixed gain.** Even zero-mean detail changes $A$, so pixels the enhancement never touched still move.
- **Exact commutation only in special cases:** with $A = 0$; and under uniform gain $y\mapsto sy$ in the budget branch ($A\mapsto A/s^4$), but only for the scalar tone, not the full colour pipeline.
- **Lean results are not automatic:** the `maths` package proves its quadratic allocation law, not this quintic kernel, so its theorems don't carry over without a bridge.

## Quality metrics (to adopt)

Notation:

- **$q(Y) = 1023\,PQ(Y)$** from calibrated nits; contour, noise and halo are measured in these codes, not 8-bit SDR codes.
- **$b$** is the approved analytic baseline output that the metrics compare against.
- **Masks** are fixed from the source frame, so no stage can redefine "flat" or "edge" to hide errors.

| Metric | Domain | Guards against |
|---|---|---|
| Detail gain/fidelity | multiscale PQ luminance; correlation gain against $b$ on texture masks; error against synthetic known texture | no detail benefit; fake detail |
| Contour/banding | PQ codes; step/plateau score in smooth masks; error on synthetic ramps | banding |
| Flat noise | PQ codes; robust MAD of high-pass residual | amplified grain |
| Halo | PQ codes; P95 and max in edge rings | overshoot |
| Brightness drift | nits; signed frame-mean change and low-pass MAD | exposure shift |
| Highlights/peak | nits; max excursion, clipped fraction, highlight detail, budget violation | blown highlights; budget breach |
| Chroma/hue | $u'v'$ chroma-radius ratio, hue deviation (near-neutral excluded) | colour shifts |
| Temporal stability | PQ codes; motion-compensated difference of the enhancement residual, cut resets | flicker |

**Every metric can be gamed:** sharpening raises detail, smoothing lowers noise, clipping hides excursions, freezing hides flicker. The protocol counters this:

- every metric is reported together, never one weighted score;
- synthetic ground truth where possible;
- results stratified by brightness, plus worst-scene results;
- blinded HDR viewing.

The existing study's clipped 203-nit SDR previews **cannot** decide ordering.

## What "prove" means here

1. **Exact-real safety (theorems):** domains, ray scaling, peak and budget feasibility. Numerical implementation tolerances are established separately.
2. **Order screening with analytic stages,** each order tuned fairly on train/validation scenes under the same budget.
3. **Learned controller trained per surviving order,** same capacity for each. The orders are an outer discrete search, not a differentiable mixture.
4. **Held-out evaluation,** grouped by scene. Pass requires all of:
   - simultaneous confidence intervals showing detail improvement;
   - non-inferiority on every other metric;
   - HDR inspection.
   
   If candidates trade advantages, the result is a **Pareto set**, not a single winner.

## Data

Source: `G:\trailers`. All of it is 4K HEVC, 24 or 23.976 fps, about 17 minutes of SDR in total.

| Title | SDR | Notes |
|---|---|---|
| VisionQuest (two trailers) | 3840×1608, 8- and 10-bit | Trailer #2 also has a PQ BT.2020 version made by our own converter, not a studio grade |
| Hexed | 3840×2080, 8-bit | |
| Spider-Man: Brand New Day | 3840×1608, 8-bit | |
| Stick S2 | 3840×1920, 8-bit | |
| The Beekeeper 2 (teaser) | 3840×1608, 8-bit | |
| The Hunger Games: Sunrise on the Reaping | 3840×1608, 10-bit | |
| The Odyssey (IMAX) | 3840×2080, 10-bit | |

- **Split by title,** since two trailers of the same title share footage. Both VisionQuest trailers form one group.
- **Scene groups** come from cut detection inside each title. Frames and windows are extracted only after the split, with no overlap across splits.
- **There is no graded HDR ground truth.** The VisionQuest #2 HDR file is our own converter's output (v3 plus path-to-white). It serves only as a regression check that the analytic baseline reproduces the converter, never as a quality target.
- The earlier trailer (`maths/samples`) and the 73 stills stay as extra validation material.
- **Every frame is a 4K source,** processed at a declared working resolution (1080p first). Downscaling is part of the fixed input contract.
- **Inventory (cut detection, `scdet` threshold 10, scenes ≥ 1 s):** 343 scenes over 8 SDR trailers. Median scene length is 1.4–2.7 s for most titles. The Odyssey has only 14 scenes (median 5.3 s, longest 26 s), so its cut detection needs a visual check before splitting.
- **Storage:** everything derived from the trailers goes under `G:\state-aware\`, never on the system drive. That covers the inventory, extracted frames, features, renders and checkpoints. The repository holds only code and small summaries.

## Milestones

| # | Milestone | Pass | Kill |
|---|---|---|---|
| 1 | Freeze domains, metric implementations, scene inventory and splits; build an analytic harness that can run any stage order | leakage-free inventory; reproducible baselines for every shortlisted order | — |
| 2 | Order screening with analytic stages, tuned fairly | metric vectors with confidence intervals per order; shortlist of at most 2 | all orders tie: stop and pick the cheapest |
| 3 | Deployment compatibility: custom-domain emitters in this compiler (smoothstep/`primFrom`, 2-D LUT bilinear, box/separable blur, local range, bilateral grid, frame moments, bounded ray reconstruction); PyTorch reference → ONNX → Halide AOT | control maps within atol 1e-5 / rtol 1e-4; outputs within 1e-3 nits / rtol 1e-4; PQ discrepancy < 0.25 ten-bit code | parity not reachable |
| 4 | Controller overhead | ≤ 5 % of baseline pipeline GPU time, including features and upsampling | over budget after simplification |
| 5 | Joint training of bounded tile modulation | held-out detail gain within preregistered artifact/temporal limits; beats independently tuned stages **and** a hand-derived joint rule (shared gate + slope-aware gain) | benefit disappears |
| 6 | Ablation of shared state + HDR sequence review | benefit shrinks without cross-stage features; no motion/highlight failures | learned control is no better than the explicit joint rule |

## Learned model design (agreed with astra after M1)

- **What is learned first:** a bounded controller of about 10k parameters, on a 120×68 control grid. It outputs D and E strength maps, $\alpha_D=\alpha_{\max}U(\sigma(a_D))$ and $g_E=1+(g_{\max}-1)U(\sigma(a_E))$, inside the existing analytic gates. F's colour maths and the hard budget/peak projection stay analytic. Inputs are causal: E sees the actual state at its position.
- **Second model:** a bounded luminance request inside F, $\tilde T=Wy+Ay^5+\gamma_{\max}U(a_h)\,d$, projected onto the budget before v3 allocation. This is a new formation variant, so colour must be re-checked.
- **Not learned:** per-tile stage order, and residual CNNs that replace D/E.
- **Supervision:** distil an offline teacher. Search 4–8 joint-policy coefficients on short windows, reject hard-constraint failures, and keep the Pareto set. Select with preregistered artifact tolerances and a target detail interval. Add synthetic SDR degradation pairs, with explicit grain-retention cases. Penalties are hinge terms over metric tolerances; tails use CVaR and contours a soft surrogate. Flicker uses source-fixed correspondences.
- **Tooling:** train in PyTorch with cached F and cached bilateral bases. Export the Conv/Relu/Sigmoid controller to ONNX and compile it with this repo's emitters. Features, control-map upsampling (bilinear; the current Resize emitter is nearest-only), temporal EMA, D/E/F and the projection are native Halide.
- **Budget enforcement used from M2 on:** $A=\mathrm{clip}\big((B-W\bar y)/\overline{y^5},0,N-W\big)$ with $B=(1+\beta)W\bar y_0$, followed by a proportional projection $Y^*=Y\cdot B/\bar Y$ when still over. Uniform subtraction ($Y-\lambda$) crushes shadows and inflated PQ detail gain from 1.16 to 1.47 on a test frame, so it is kept only as an ablation.
- **Speed:** the float64 reference is slow (F ≈ 17 s per 1080p frame). Use cached F outputs, crops that keep full-frame moments, and the GPU port for iteration.

## Required compiler work (for milestone 3)

- **Custom-domain ops:** `src/ir.cpp` currently rejects non-default ONNX domains. Add domain/version-aware validation, inference and dispatch, plus one emitter per operator family.
- **Backward rules for training:** the path-to-white solve needs a justified backward rule (implicit derivative at a regular root, branch handling), and its error against the finite-step bisection must be checked.
- **GPU residency for chained stages:** today `Session` copies every output to the host. Chained stages need to keep tensors on the GPU.

## Prior check, not applicable

YuNet's post-Relu activations have no tile or pixel that is zero across all channels (120 trailer frames), and the model has no zero weights. Runtime zero-skipping was therefore ruled out there. That analysis concerned YuNet only and does not constrain this goal.
