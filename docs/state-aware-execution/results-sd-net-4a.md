# SD4a: observer speed, native cuts, chain timing (no net yet)

## 1. Observer: 2.6 ms (MISS vs ≤1 ms, honest)

Hybrid (half-res edge, quarter rest, sampled CLL) after dead-lane trims:
quarter px_ 12→6 lanes, edge epx_/eprow_/etot_ 6→3 lanes (flat unsupported).
Fused-window attempt reverted (Halide dim error); separable windows kept.
Full-res CLL chain DROPPED (3.7 of 5.4 ms alone) — sampled mx_ only, kept out
of decisions. Scaling is linear in pixels (11 → 2.6 → 0.76 ms at 1920/960/480
inputs). Remaining path to ≤1 ms: kernel fusion (25+ launches) and/or 1/8-res
internals with agreement recheck — SD4 runtime work, not done here.
Probe measured via observe_probe (200 iters, warm) on GTX 1650 SUPER.

Decision agreement with FINAL binary (240 frames: Alien 29/72 + Barbie
44.56/27 + VisionQuest 50): edge_gain max 0.93%/p95 0.08%, outside_709 max
0.0056 abs, o709 flips 0/240, edge flips 4/240 (all borderline ±0.04 of 1.15).
apl max 19% outlier on a few colourful frames (p95 0.38%; means agree) — under
watch, no rule consumes it raw. cll_full vs Python sampled diverges by
construction (catches peaks); out of decisions.

## 2. Native cut detector (sa_cutdetect): 0.19 ms warm (MEETS 0.2 ms)

64-bin luma hist diff + 1/16-grid structure diff ×3 (same score as shots.py),
hist at 1/16 (serial scatter would dominate at 1/4). Tool: cut_probe
(W H frames.f32 out.txt). Cold iters=1 reads ~1.0 ms (first-frame upload);
warm 0.19 ms. Runtime must suppress frame 0 after reset (prev_hist=zeros
fires spuriously) — policy, in the SD4 wiring.

Agreement (60 s windows, ±3 frames; strobe bursts known gap on both sides):
- Barbie Full Trailer: best t=0.45 → 38/54 match, 3 false, F1 0.84.
- Alien ROMULUS: best t=0.2 → 15/18 match, 12 false, F1 0.67; at t=0.45 only
  3/18 — dark-scene cuts are subtler; late-trailer dissolves (1081+) missed at
  all thresholds (no fade handling — gap shared with future work).
Threshold does NOT transfer from Python (halved-L1 u8-gray vs unhalved-L1
gamma-float); calibrated separately per above. No fps rescale (both sides
index source frames).

## 3. Chain timing at 1920 (state_aware_stream, Release, file IO)

Two-point steady-state (4 s vs 8 s windows, init separated): D>J>F = 30.0
ms/frame steady, ~0.9 s process+CUDA init. F-only ≈ 16 ms steady ⇒ D+J ≈ 14 ms
(matches the Kintsugi replacement budget). chain_main kernel-only F = 1.8 ms
(budget 0.19 + formation 1.08 + project 0.49); the rest is linearize/J/E,
copies (≈44 MB/frame PCIe) and file IO. Single-length runs that include init
read 62–77 ms/frame — misleading; the two-point numbers are the honest ones.
(Pipe-fed runs are worse; file handles used.)

Runtime sum projection (steady): chain 30 + observer 2.6 + cuts 0.2 ≈ 33 ms —
over a 60 fps budget even before SD-net. The observer still needs its final
2.6→≤1 ms step; noted, not done.
