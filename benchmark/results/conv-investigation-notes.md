# Conv investigation (GTX 1650 SUPER, driver 591.44, CUDA capability 75 build)

Baseline files: `baseline-<stamp>-run{1,2,3}.txt` and `baseline-<stamp>-summary.txt` in this folder.

## Measurement method

- Shipped pipeline kernels: Nsight Systems 2025.5.2 `nsys profile -t cuda` on the Release benchmark (CUDA, 300 frames), and on a throwaway JIT harness that assembles YuNet exactly as `halide_onnx_aot` does (Anderson2021 + three refinements). JIT harness median 5.25 ms/frame GPU+sync matches the AOT pipeline's 5.3 ms of summed kernel time, so it is a valid proxy for schedule experiments.
- Depth-5 per-node times are *not* the shipped schedule: each node gets its own Anderson schedule. Their sum (~34 ms CUDA) is far above the real pipeline (~5.3 ms).
- Run-to-run spread over three baseline runs: median per-node 9.7 %, p90 30 %; pipeline FPS 9–15 %. Gains below ~15 % are not claimable from FPS alone; use nsys kernel medians.

## Shipped CUDA kernels (per frame)

| Kernel (root Func) | Fused inside | Time | GFLOP/s | % FP32 peak | GB/s | % of 192 GB/s |
|---|---|---|---|---|---|---|
| Conv_0 (3→16 3×3 s2, 320²) | — | 738 µs | 120 | 2.2 | 15.5 | 8 |
| Conv_15 (32→64 1×1, 160²) | Conv_13 depthwise | 480 µs | 218 | 4.0 | 20.5 | 11 |
| Conv_2 (16→16 1×1, 320²) | — | 374 µs | 140 | 2.6 | 35.1 | 18 |
| Conv_12 (32→32 1×1, 160²) | Conv_10 depthwise | 286 µs | 184 | 3.4 | 23.0 | 12 |
| Conv_9 (16→32 1×1, 160²) | Conv_7 depthwise | 178 µs | 147 | 2.7 | 27.6 | 14 |
| Conv_22 / Conv_51 / Conv_19 (64→64 1×1, 80²) | — | 149 / 151 / 109 µs | 350–480 | 6–9 | 22–30 | 11–16 |
| Conv_46 (depthwise, 40²) | Conv_45 1×1 | 227 µs | 8 | 0.1 | 3.6 | 2 |
| Conv_61 / Conv_73 (head) | Conv_60 / Conv_72 | 204 / 180 µs | 2–6 | ~0 | 1–3 | ~1 |

FP32 peak assumed 1280 cores × 2 × 2.13 GHz (nvidia-smi max SM clock) ≈ 5.45 TFLOP/s. Every kernel is far below both roofs: these are latency/scheduling-limited, not compute- or bandwidth-limited.

## Schedule structure (Anderson2021, seed 2)

- The 1×1 → depthwise pairs are **not** fused: Conv_2, Conv_19, Conv_22, Conv_51 are `compute_root`. Instead each depthwise is fused forward into the *next* op (Conv_3 into MaxPool_5; Conv_13 into Conv_15; Conv_10 into Conv_12; Conv_7 into Conv_9).
- Three pairs are fused 1×1-into-depthwise (Conv_45→Conv_46, Conv_60→Conv_61, Conv_72→Conv_73) and those kernels are among the least efficient (≤ 8 GFLOP/s).
- Storage refinement (Y-first `reorder_storage`) applies to Conv_0's output and the MaxPool outputs. Disabling it made the pipeline slower (5.25 → 7.14 ms), with Conv_22 rising from 149 to 1495 µs; Conv_0 unchanged (738 vs 720 µs). Keep it.

## Anderson search settings (JIT harness, whole pipeline)

| Setting | Median ms/frame |
|---|---|
| shipped (beam 1, dropout 100, seed 2, randomize 1) | 5.11–5.25 |
| seed 1 / 3 / 4 / 5 | 6.54 / 7.30 / 5.30 / 7.50 |
| randomize_tilings 0 | crashes (0xC0000409, Anderson internal assert) |
| beam 4 | crashes (0xC0000409) |

## Hand-written 1×1 schedule (standalone Halide microbenchmark, kernel-only time from nsys)

Schedule: `out.split(m, mo, mi, CO).reorder(mi, x, y, mo).gpu_tile(x, y, 32, TY).gpu_blocks(mo).unroll(mi)`. The accumulator is `compute_at(out, xi)` in registers, and the reduction runs over all input channels with `m` innermost and unrolled. Max abs error was 0 against a double-precision reference at 64 sampled points.

The first draft omitted `gpu_blocks(mo)`, so it launched M/CO kernels per realization. The single-kernel medians it produced (27 µs etc.) were per launch, not per conv, and are withdrawn.

Time is set by input re-reads: each output-channel group re-reads the whole input.
- With CO=4/8/16/32 on Conv_15: 365/197/135/132 µs, which works out to 130–145 GB/s, close to DRAM bandwidth.
- CO=64 spills registers (877 µs).
- Tile shape (32×1 … 64×2) and staging weights in shared memory made no difference.

| Shape | Shipped kernel | Hand kernel (32×4, CO=min(M,32)) |
|---|---|---|
| Conv_2 320² 16→16 | 374 µs | 88 µs |
| Conv_15 160² 32→64 | 480 µs (incl. Conv_13) | 131 µs (1×1 only) |
| Conv_12 160² 32→32 | 286 µs (incl. Conv_10) | 71 µs (1×1 only) |
| Conv_9 160² 16→32 | 178 µs (incl. Conv_7) | 46 µs (1×1 only) |
| Conv_19 80² 64→64 (same shape as Conv_22/51) | 109 µs (Conv_22/51: 149/151) | 82 µs |

Estimated potential:
- **Unfused 1×1s (Conv_2, 19, 22, 51):** 783 µs → about 334 µs, saving about 450 µs of the 5.3 ms kernel total (~8 %).
- **Fused 1×1s (Conv_15, 12, 9):** they would also need their depthwise producers given a schedule of their own. Not measured yet.

## Outcome: post-Anderson convolution schedules (`refine_gpu_convolutions`, `src/emitters/conv.cpp`)

Mechanism. Halide 21's autoscheduler refuses a pipeline that already carries a schedule. So `capture_gpu_convolutions` snapshots the pristine `FuncSchedule`/`StageSchedule` of every internal (non-graph-output) convolution before Anderson runs. After Anderson, `refine_gpu_convolutions`:

- restores those snapshots, which also drops Anderson's `.in()` wrappers;
- applies a hand schedule.

It replaces a convolution only when no other Func is placed inside it, or when the only Funcs placed inside it belong to one depthwise producer that is replaced alongside it.

The hand schedules:

- **Dense (group 1, any kernel/stride/pad):** `compute_root`, output channels split into a register block of `M` (M ≤ 32) or 32/16/8, 32×4 thread tile over x/y, channel blocks as a third GPU block dimension, accumulator in registers.
- **Depthwise 3×3:** `compute_root`, 32×4 thread tile per channel, taps unrolled, accumulator in registers.

Progression in the JIT harness (median ms per frame, GPU work with sync; kernel sum from nsys):

| Step | Median | Kernel sum |
|---|---|---|
| Anderson only (paired control) | 4.56–4.60 | 4443 µs |
| + unfused 1×1 convs | 3.81 | 3782 µs |
| + depthwise producers un-fused from 1×1 consumers | 3.24 | 3236 µs |
| + all dense convs (Conv_0, heads with M < 8) | 2.57 | 2552 µs |
| + every depthwise standalone (out of MaxPool kernels) | 2.26 | 2040 µs |

The output checksum of all 12 heads was identical at every step. The full CTest suite passes, including the frozen ORT YuNet heads at rtol 1e-3 / atol 1e-4. A new `emitters_cuda` case covers a dense → depthwise → pointwise chain with batch 2, a 37-wide/13-high ragged tile and a 12-channel block.

Release benchmark (three runs of 300 frames each, medians; `tuned-*-run*.txt`):

| Metric | Baseline | Tuned | Change | Tuned spread |
|---|---|---|---|---|
| CUDA inference | 8.22 ms | 4.04 ms | −51 % | 2.8 % |
| CUDA compute (kernels + sync) | 6.61 ms | 2.65 ms | −60 % | 0.6 % |
| CUDA inference FPS | 122 | 247 | +103 % | 2.8 % |
| CUDA end-to-end FPS | 35.0 | 43.8 | +25 % | 3.5 % |
| Shipped CUDA kernel time per frame (nsys) | 5300 µs | 1991 µs | −62 % | — |
| CPU inference | 37.1 ms | 33.6 ms | −9 % (CPU schedules unchanged; within run-to-run variation) | 6.0 % |

CUDA end-to-end is now limited by host stages (decode about 7 ms, BGR conversion about 5 ms, preprocessing about 6 ms) rather than inference.

Remaining largest kernels: Conv_0 350 µs (3→16, stride 2, reads every other input float), Conv_15 132 µs, MaxPool_18 123 µs, Conv_2 115 µs.

## Decisions on the remaining plan items

- **Anderson parameters:** not a lever. The shipped seed was the best of five; `randomize_tilings=0` and `beam_size=4` crash inside Anderson2021 (0xC0000409); a larger beam would not fit the 900 s deadline.
- **CPU 1×1 path:** the packed-output8 path already applies to Conv_2/12/15 (1×1, M % 8 == 0, width % 4 == 0) and to Conv_0 (3×3 stride 2, width % 8 == 0). No CPU change.
- **1×1 → depthwise fusion:** dropped. Anderson's fused 1×1-inside-depthwise kernels (Conv_45→46, Conv_60→61, Conv_72→73) were the least efficient kernels in the baseline (≤ 8 GFLOP/s). Splitting every pair into standalone register-blocked kernels cut the kernel sum by 54 %. Halo-recompute fusion was not prototyped, because the remaining intermediate round trips are small next to Conv_0.
- **PTX inspection:** not done. Kernel-level nsys timing and the bandwidth analysis above settled the schedule questions without it.
