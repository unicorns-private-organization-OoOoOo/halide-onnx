# State-Aware Execution: goal

This builds on `concept.md`. It records what we measured, what that rules in and out for YuNet, and the concrete first milestone.

## What we want

A compiler mechanism in which **facts about values** travel along the graph and select **specialised kernels**, under one rule:

> A fact may only remove work that is provably unnecessary under the numerical contract below, and must keep logical shapes, bias and output stores.

Facts come in three kinds, by when they are known:

| Kind | Example | Where it lives |
|---|---|---|
| Compile-time | padding region is zero; weights constant; interior tile never touches a border | graph pass and emitters, specialised Halide schedules |
| Per-input class | fixed input size, fixed layout | AOT target (already: static shapes) |
| Runtime | a Relu output tile is all zero | producer side-output (bitmask), consumer branch |

## Numerical contract (first version)

From the astra consult (`aishenji/gpt-6-astra`), adopted as written:

- **Assumptions:** finite FP32 weights, biases and activations; round-to-nearest; no flush-to-zero; FMA contraction unchanged; surviving terms accumulate in the same order as the dense kernel.
- **Signed zero:** `+0` and `-0` are treated as equal. Skipping can change the sign bit of a zero result and nothing else.
- **All-skipped reduction:** keeps the `+0` accumulator initialisation and the bias add. Never return the bias directly.
- **Testing:** the frozen ORT tolerances (rtol 1e-3, atol 1e-4) stay the acceptance gate. Specialised and generic paths should also agree bit-for-bit, modulo signed zero, on the same inputs.

## Evidence for YuNet (120 frames of the trailer, ORT, post-Relu activations)

| Measure | Range across the 15 Relus |
|---|---|
| Zero elements | 9–71 % |
| All-zero channels | 0–2 % |
| All-zero 32×4 tile, per channel | 0–20.5 % (Relu_24 20.5, Relu_17 17.3, Relu_1 14.5; most < 5) |
| Same, with 1-pixel halo for a 3×3 consumer | 0–17 % |
| 32×4 tile zero across **all** channels | **0 %** |
| Pixel zero across **all** channels | **0 %** |
| Exactly-zero weights / all-zero output channels | 0 of 51,520 / 0 of 1,584 |

Consequences:

- **No bias-only shortcut for any 1×1 conv in YuNet.** An output pixel equals its bias only when every input channel at that pixel is zero, and that never happened.
- **Per-channel tile skipping is near break-even at best.** The consult's break-even formula is $p_{\text{be}} = H/(\rho T)$, where:
  - $p_{\text{be}}$ is the break-even zero fraction;
  - $H$ is the added overhead (mask production plus consumer branching);
  - $\rho \lesssim 0.5$ is the share of a bandwidth-bound 1×1 kernel's time that skipping can save;
  - $T$ is the kernel's baseline time.
  
  With a hypothetical $H = 5$ µs, that gives about 8–9 % for Conv_2 and Conv_15.
  - Most layers sit below 5 %.
  - The two sparsest Relus (17 and 24) feed MaxPool, not a convolution.
  - The best convolution consumer is Conv_2 behind Relu_1, at 14.5 %. Optimistically that saves about 8 µs of 115 µs, before overhead.
- **Compiler-only facts, not weight facts, are what's available.** Weight-zero facts give nothing on this model.

**Decision:** runtime activation skipping is **not** the first milestone for YuNet. It stays in scope for pruned or sparser models, using the same contract.

## Milestone 1: compile-time spatial facts (concrete)

**Fact:** for a stride-1 3×3 depthwise conv with pad 1, an output tile whose 34×6 input footprint lies entirely inside the image never reads padding. Its clamp/select predicates are therefore provably redundant.

**Mechanism:** a graph-and-emitter fact, *interior*, attached at compile time. The scheduler emits two paths:

- an interior path without border handling;
- the existing generic path for tiles that touch a border.

Arithmetic order is identical in both, so the contract above holds bit-for-bit.

**Work:**

1. Inspect the current depthwise kernel (Halide stmt/PTX) to confirm the clamps and selects actually survive in the interior. If Halide already eliminates them, stop: the milestone is moot.
2. Implement the interior/boundary split for depthwise convs inside `refine_gpu_convolutions`, using Halide `specialize` or a boundary-aware loop split. Leave existing models unchanged unless the fact applies.
3. Correctness: the full CTest suite, plus the ragged-tile emitter chain test. The two paths must match bit-for-bit, modulo signed zero.
4. Measure with nsys, per depthwise kernel and whole-model GPU time, over three runs.

**Confirm if:** the generated code loses the predicates or address work in the interior, and whole-model GPU time improves by more than the run-to-run spread.

**Kill if:** Halide already removes the work, register pressure or dispatch offsets the savings, or end-to-end time does not move.

## Later milestones (only after Milestone 1 is settled)

2. Generalise *interior* facts to dense 3×3 (Conv_0, heads) and to MaxPool.
3. A fact representation shared across emitters (per-tensor regions: zero / interior / constant), with conservative propagation rules for each supported operator.
4. Runtime facts (zero-tile bitmasks from Relu producers) for models where the measured sparsity exceeds break-even.
