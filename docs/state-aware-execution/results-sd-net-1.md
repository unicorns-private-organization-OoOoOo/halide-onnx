# SD1: native observer (sa_observe) — parity + speed

Generator `state_aware/generators/sa_observe.cpp` (CUDA, half-res): inputs are
formed linear BT.2020 nits + gamma 0..1 SDR; outputs: edge_gain, flat(=-1,
unsupported, no consumer), outside_709, outside_p3, apl_ratio, above_600,
cll_full (full-res max), cll_half (sampled). Gamut projections use the exact
TO_709/TO_P3 rows; edge path now uses the exact Python stencils (5x5 max-min
range gate, uniform-5 blur dark gate, sigma-0.5 3x3 high-pass).

## Fix round (cause analysis, measured)

- APL ±7% cause: the reference luma skipped the M709→2020 conversion
  (Y2020·M709_2020 differs from Y709 by 8.5% on real content, measured).
  Fixed with folded 709 weights (0.21264/0.715145/0.072215). The competing
  theory (fp32 serial accumulation) was rejected by measurement (0.001%).
- CLL: now full-res max (cheap second reduction); sampled half max kept
  alongside for reference.
- flat_gain: removed (constant -1, unsupported); no consumer exists.

## Parity wide (144 frames: Barbie 44 s / Teaser 27 s / VisionQuest 50 s)

| feature | max err (rel; abs for fractions) | p95 | decision flips |
|---|---|---|---|
| edge_gain | 0.0029 | 0.0013 | 4/144 (rule edge>1.15) |
| outside_709 | 0.0001 | 0.0 | 0/144 (rule out709>0.02) |
| outside_p3 | 0.0001 | 0.0 | - |
| apl_ratio | 0.0011 | 0.0002 | - |
| above_600 | 0.0 | 0.0 | - |
| cll_full vs py sampled | 0.38 max | 0.15 | kept out of decisions |

The 4 edge flips are threshold-borderline frames. cll_full reads higher than
Python's sampled cll by construction (catches peaks half-res misses).

## Original 4-frame parity (Alien, superseded — kept for the bug record)

| 1 | py | 1.255 | 0.219 | 0.2808 | 0.0335 | 1.011 | 0 | 37.2 |
| 1 | native | 1.235 | 0.888 | 0.2808 | 0.0335 | 1.087 | 0 | 19.8 |
| 2 | py | 1.257 | 0.774 | 0.4113 | 0.0473 | 1.100 | 0 | 268.2 |
| 2 | native | 1.217 | 1.148 | 0.4113 | 0.0473 | 1.167 | 0 | 239.3 |
| 3 | py | 1.258 | 0.744 | 0.4113 | 0.0460 | 1.100 | 0 | 268.2 |
| 3 | native | 1.218 | 1.145 | 0.4153 | 0.0460 | 1.173 | 0 | 240.7 |

outside_709/outside_p3 match to 4 decimals; edge_gain within 3%; apl within 7%;
cll exact on dark frames, ~10% low on bright (subsampled peak miss — expected).
flat_gain diverges (native ~1.0 vs py 0.2-0.8): the 4-nbhd flat mask admits
pixels the 5x5 range-gate calls edge. No rule consumes flat_gain; left as a
known divergence, not gating SD1.

Bugs found by parity: Halide Buffers are planar-outer (x,y,c), numpy .f32 dumps
are interleaved — the probe uploader de-interleaves explicitly; an early
dark-gate compared gamma luma against a nits threshold (fixed to 203*pow).

## Speed

observe_probe (50 iters after warmup): 0.058-0.077 ms/frame at 1920x1012 on the
GTX 1650 SUPER — 13x under the 1 ms target. Python observer is ~490 ms/frame.

Tooling: `state_aware/observe_probe.cpp` (W H formed.f32 sdr.f32 iters),
`tools/state_aware/parity_observe.py`. Both probe fixes kept (drain full stream
output — early break deadlocks the pipe; SA_STREAM set in-process since the
shell drops env-prefix assignment).
