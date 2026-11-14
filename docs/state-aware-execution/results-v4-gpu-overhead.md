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

## Appendix: nsys device timeline (4 s Barbie ×2, cutdetect on in both)

`G:/state-aware/director/gpu-resident/nsys_{f2,v2}.nsys-rep` (+`.sqlite`).
Single stream does all compute; memcpy now trivial in V (15 ops,
0.0 ms — the 22 MB/frame D2D `x0 → previous` copy is gone, replaced by
the 31 KB grid carry; device `new_grid` kernel costs 0.001 ms/frame).
Cut flags verified identical by construction (same arithmetic on the
same sample values; repeat_edge never engages at the 1/16 grid) plus a
probe check: identical frames → (0, 0), shifted frame → cut fires.
`cut = max(c0, c1)` now matches the host `std::max` (the device sum
form could false-fire when both sides sit at ~0.3).

Device truth (96 frames each, totals include one-time init):

| | F | V | Delta |
|---|---|---|---|
| Kernel total / frame | 17.81 ms | 23.51 ms | **+5.70** |
| GPU busy | 79.6% | 58.5% | V is NOT compute-saturated |
| Idle gaps / frame | 5.59 ms | 11.09 ms | **+5.5** |
| Large gaps (>1 ms) | 79 | 220 | host handoff stalls |

Steady V-only device costs (medians, per frame): premap output stage
≈0.7 ms (fused solve included — the old 2.1 ms probe number counted
sync overhead), scene_white ≈1.1 ms (fine hist 0.13, coarse hist
0.35, five lanes passes ≈0.4, finds/cums/groups ≈0.4), cutdetect
≈0.63 ms (hist 0.35 + sdf 0.27), formation delta ≈0 (same kernels,
same medians), `jd4_vals` +0.25 ms unexplained (1.51 → 1.76, same
kernel/inputs — contention or clocks).

The biggest gaps sit between upload/linearize kernels
(`ConvertP016BLtoP016` → `ConvertP016BLtoP016`): per-frame host
handoff (NVDEC fetch, encode drain, G: spool), not a stage. F shows
the same pattern, fewer and smaller. Per-frame host launch overhead
(+56 launches in V) accounts for ~1 ms of the idle delta; the rest is
NVENC-drain/G: variance between runs, not attributable to any stage.

Bottom line: of the ~10 ms pipeline delta, ~3 ms is device kernels
and ~5–6 ms is idle waiting on the host path. The two changes that
close most of the remaining gap to ≤24.2 ms:
1. Overlap host work with the GPU (decode frame N+1 / drain encode
   off the critical path, double-buffered frames). The GPU sits idle
   41% of the time — up to ~5 ms recoverable without touching a
   single kernel.
2. Fuse or shrink the V-only kernels that remain: premap 0.7 +
   scene_white 1.1 ms are the device targets, in that order.

## Overlap (1): decode feeder + encode thread + pool (this round)

What changed (`state_aware/gpu_main.cpp` only, no kernel edits):
- Demux feeder thread (3-packet queue): `av_read_frame` runs ahead of
  decode, hiding G: demux stalls. No CUDA in the feeder — decode stays
  on the main thread.
- Encode thread (4-slot queue, pool raised to 8 output surfaces):
  `avcodec_send_frame` + blocking drain + BSF + spool writes move off
  the main thread. Main hands off each finished surface (after the one
  required pre-encode `driver.synchronize`, unchanged) and proceeds.
  FIFO order preserved; packet counts, SEI, MaxCLL/MaxFALL identical.
- Spool already on C: temp; stdio buffer raised to 1 MB.
- Sync/transfers counters stay 0 (no new syncs; CUDA events would add
  nothing on a single stream — documented, not implemented).
- A decode/GPU interleave (send N+1 before processing N) was tried
  and reverted: the EAGAIN poll loop burned CPU and slowed the run
  9x. The drain-driven flow already overlaps NVDEC with the previous
  frame's GPU work.

Two-point medians (`v4-final2/benchmark.json`):
Barbie 28.1 / 28.8 / 31.0 → **28.8 ms** (was 29.8).
Nocturne 28.8 / 29.2 (+1 poisoned repeat excluded) → **~29.0 ms**
(was ~31–33, noisy). Target ≤24.2 ms: still **MISS** by ~5 ms.

## Exact histograms (this round, `db01c53`)

The stride-4 threshold sampling was a contract change (MAE 0.44, max
384 vs pre-overlap) and is reverted. Both histograms are now full-pixel
with 2D sharded partials (coarse: 1024-px x-tiles × 8-row bands, 218
shards; fine: same tiling), merged by parallel reductions. Pure sum
regrouping — bit-identical output (measured on the pushed binary):

- Barbie 44.5552 s + 8 s (96 f, D>J>V, `--dump-pq` vs `fe72301`
  pre-overlap binary): MAE **0.0**, max **0**, byte-identical.
- Nocturne 9.05 s + 8 s (96 f): MAE **0.0**, max **0**,
  byte-identical.
- v4 fixture parity vs ext/maths (`v4_parity.py`, 41 rows): all 14
  scene_white rows `stepB_mask_mismatch_from_threshold = 0`,
  candidates match 12/14 (shadow 19 vs 26 is downsample rounding,
  masks identical), max `uv_delta` 3.7e-8.
- ShotWhite clip check (`ext/maths/experiments/v3_reference/check_shotwhite_clips.py`,
  `--transfer sdr` — these trailers are SDR BT.709 — 3 s, inventory cuts):
  Minecraft 80.5 s: 68 within-shot steps, raw max/median 0.0777/0.0027,
  held **0.0050**/0.0008, PASS. Hunger Games 17.27 s: 66 steps, raw
  0.0531/0.0017, held **0.0050**/0.0011, PASS. (An earlier run used
  `--transfer pq` by mistake and is superseded.)

Stall status (measured on the pushed binary): the 6.6 s single-kernel
cliff is reduced but not fixed. Worst frame (Nocturne ~11 s, frame 5:
threshold 256 nits, 161 candidates) `scene_white` = **~475 ms**
(probe, idle GPU). Easy frames: ~2 ms. Root cause, diagnosed:
all pixels clamp to one coarse bin, so all 1.7 M threads CAS-loop on
218 sharded cells (~8 K-way collisions per hot cell); Halide emits a
load/CAS-retry loop, not a hardware fetch-add (raw atomics on the same
shape measure ~1 ms). Attempted this round (all reverted — tree is
`db01c53` plus this doc): bin-index image hoist (exact; made updates
worse, 470 → 1080 ms — faster lanes hammer the contended address
harder), per-pixel field memoisation (no gain — passes are 0.3 ms),
rfactor serial tiles (cross-product intermediates, OOM), 128×2 and
32×8 finer shards with swapped tile order (55 → 34 ms worst, but
merge/schedule regressions and bound errors; not kept). Known
follow-up: contention-free reduction (per-tile serial partials, no
atomics).


## Decode/encode floor (this round, GTX 1650 SUPER)

Two-point (8 s − 4 s) steady, video-only (`-an`), NVDEC CUDA:
decode-only `ffmpeg -hwaccel cuda -hwaccel_output_format cuda -i SRC
-f null -`; linearize analog `scale_cuda=960:H,hwdownload` to null;
encode-only `testsrc2 960×H p010le → hwupload_cuda → hevc_nvenc -preset
p1` to null. Per-frame ms:

| source | fmt | decode | lin+resize | enc-only | sum |
|---|---|---|---|---|---|
| Barbie 4K 3840×1920 | 10-bit | 5.81 | 6.22 | 1.38 | 13.4 |
| Nocturne 4K 3840×1744 | 8-bit | 3.84 | 4.59 | 0.22 | 8.7 |
| PHM 1080p 1920×1080 | 10-bit | 3.04 | 3.09 | 1.03 | 7.2 |

(8-bit Nocturne downloads to nv12; the pipeline's P010 linearize path
costs more — the table understates Nocturne's lin floor.)

Pipeline medians on the reverted tree (per-rep two-point, 3 reps):
Barbie 12.42 ms, Nocturne 15.4 ms (one 26.4 ms noisy rep).
Verdict: the ≤ 24 ms target **is reachable on 4K input** — the floor
alone is 8–13 ms and the current pipeline sits at 12–15 ms steady on
typical content. The degenerate stall window (~475 ms worst-frame
`scene_white` on low-contrast bright frames, above) is the remaining
tail risk, not the floor.

(2) device fusion was evaluated and deliberately **not** done: the
only fusible part is the collapse trees (~0.1 ms) — risk without
reward. Remaining path to 24 ms, in order: premap solve 0.7,
scene_white passes ~0.9 (post-shard), cutdetect 0.6, then the
linearize/NVDEC serial stalls (shared path, 6–9 ms gaps — the next
project, benefits F too).

## Contention-free exact histograms (this round, `1c166c6`)

Both histogram passes rewritten: same 1024×8-band sharding, each shard owned by
exactly one GPU thread walking its 8192 tile slots serially
(`split(s,so,si,128).gpu_blocks.gpu_threads.serial(tilePos)`). No atomics, no
rfactor. Integer sums bit-identical by construction.

Measured on GTX 1650 SUPER (`v4_probe`, iters=6 avg, `ptw,taper,sky`):

| frame set | before (`db01c53`, atomic shards) | after (`1c166c6`) |
|---|---|---|
| Barbie 1920×960 worst frames (4 spot frames × 2–3 reps) | 550–598 ms (8 reps) | 10.3–14.0 ms (12 reps) |
| Nocturne 3840×1744, ss 11 + 8 frames incl. frame 5 (× 2 reps) | doc figure ~475 ms on frame 5 (idle-GPU probe, pushed `db01c53` binary; re-measured neighboring re-decoded frames with stashed old binary did not reproduce the spike: 8–27 ms single-iter, noisy) | 12.0–17.2 ms (16 reps; frame 5 ≈ 14–15 ms) |

Typical-frame `scene_white`: ~8 ms (unchanged — only the contended tail moved).

Bit-identity evidence: old vs new `v4_probe` on 6 frames (Barbie 44.5 s + Nocturne
9.05 s spot frames 0/47/95): MAE **0**, max **0** on white/v4/premap/v3 outputs.
`v4_parity.py` (41 rows): all 14 scene_white rows
`stepB_mask_mismatch_from_threshold = 0` (shadow 19-vs-26 candidate diff is the
known downsample rounding; masks identical).

Verdict: the 475 ms CAS cliff is gone (45× on the pathological Barbie frame),
but the ≤ 10 ms worst-frame target is **MISSED**: worst measured 17.2 ms
(Nocturne 4K), 14.0 ms (Barbie 1080p). Remaining cost is the serial 8192-slot
tile walk + full merge, not contention.

## Full 96+96 bit-identity (this round, `1c166c6` vs `db01c53`)

Exhaustive old-vs-new `v4_probe` over all 192 frames (Barbie 44.5552 s + 96 f,
Nocturne 9.05 s + 96 f, `ptw,taper,sky`, white.f32 + v4.f32 compared per frame):
MAE **0.0**, max **0.0** on both 96-frame sets. (An earlier 60-frame partial run
also gave MAE 0/max 0 before a disk-full `cannot write outputs` failure on frame
60; temp was cleared and the full 192-frame run completed clean.)
