# V-order GPU overhead: profile, device-side white, re-time

## The discrepancy

GPU-resident D>J>F: 19.7 ms/frame. D>J>V: 32.5 ms. Delta +13 ms vs
V-stage probe kernels (scene_white ~1.5 + premap ~2.1 + formation delta
~0.2 ≈ 3.8 ms). Where is the other ~9 ms?

## How it was profiled

Temporary CUDA-event/host-wall timers were added to `state_aware_gpu`
per stage, then **removed** after they proved misleading: in the
GPU-bound pipeline every stage's host timer includes drain of previously
queued work (backpressure misattribution — e.g. D measured 0.1 ms in
F-order vs 3.5 ms in V-order for the identical kernel and inputs).
Decisive numbers are the two-point (8 s − 4 s) steady medians, which
cancel init, and idle-GPU `v4_probe` kernel timings.

Honest accounting of the steady +13 ms (Barbie 1920×960, 1650 SUPER):

- V kernels (probe, idle GPU): ~3.8 ms.
- `sa_cutdetect` every frame: 3.3 ms warm (single-thread RDom over the
  1/16 grid). Fixed below: parallel scratch sampling → 0.8 ms.
- Full-frame `x0 → previous` device copy for the cut detector: ~22 MB
  D2D per frame plus 64-bin hist traffic (~1 ms class).
- Remainder (~5–8 ms): contention that scales with total GPU work —
  shared-stream serialization with NVDEC/NVENC, bandwidth, clocks.
  It shrinks only when the kernels shrink; no separate bug found.

## Fix: ShotWhite + cut decision stay on the device

`sa_scene_white` gained `cut`/`held` inputs and a `state` output. The
ShotWhite EMA (shot_white.cpp: 3 doubles + 24-iteration slew bisection)
runs as a `gpu_single_thread` epilogue in float32, so the held white
stays a device buffer the premap reads directly. No per-frame readback:
`device_syncs: 0`, `frame_host_transfers: 0` on every benchmark run.

`sa_cutdetect` gained a `new_hist` output, so `previous_hist` advances
device-side too. `sa_scene_white_frame` (`device_ema=false`) keeps the
pure frame-white path for CPU tools and GPU `--white frame`.

Two Halide host/device protocol bugs found and fixed along the way
(both crashed the CPU stream on frame 2–3, GPU unaffected):

- `std::swap` of live `Halide::Runtime::Buffer` objects then reusing
  them across calls is an access violation. All swaps replaced with
  reference toggles (`held_in`/`held_out` alternate by frame parity;
  buffer objects never move).
- The host `previousHist` mirror fought the device double buffer
  (both-dirty). The mirror is deleted; device state is authoritative.

Precision contract (measured, harness-grade lanczos decode, 48 vs 47
frames, offset 0): device float EMA vs host double EMA agree to MAE
**0.17** 10-bit PQ codes, plateau ~0.18, max 43 (0.3% of pixels,
bright highlights where path-to-white amplifies white differences;
first 9 frames at 0.004–0.05). Not bit-identical by design (GPU
float32); well under encode noise (2–4 codes). A float64 epilogue was
tried and abandoned: Halide type-system friction for zero visual gain.

Parity kept: CPU stream D>J>V output byte-identical to the pre-change
binary (49 frames). GPU `--white frame` now uses the frame variant
(fixes a real bug found during validation: the device blend read a
garbage cut flag in frame mode).

## Re-time (two-point, 3 repeats, harness default now D>J>V)

`G:/state-aware/director/gpu-resident/v4-dev-white/benchmark.json`:

- Barbie 1920×960: 29.09 / 29.84 / 30.12 → median **29.8 ms (~34 fps)**.
- Nocturne 1920×872: 31.26 / 33.57 / 33.90 → median **33.6 ms (~30 fps)**.

Was 32.5/31.7 (mixed runs). Target ≤ 19.7 + 4.5 = 24.2 ms: **MISS**.
Remaining path, in order: premap per-pixel solve 2.1 ms (the 20 k
instr/px tint solve — fast-math already applied; needs algorithmic
work), scene_white five-pass reductions 1.5 ms, cutdetect 0.8 ms.

The harness (`tools/state_aware/gpu_resident_check.py`) now benchmarks
D>J>V for both native and legacy paths — no temporary patch needed.
