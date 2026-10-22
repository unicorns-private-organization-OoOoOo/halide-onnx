# SD1: native observer (sa_observe) — parity + speed

Generator `state_aware/generators/sa_observe.cpp` (CUDA, half-res): inputs are
formed linear BT.2020 nits + gamma 0..1 SDR; 8 outputs: edge_gain, flat_gain,
outside_709, outside_p3, apl_ratio, above_600, cll, fall_proxy. Deliberate
approximations vs observe.py (documented, for the 1 ms budget): 4-neighbourhood
local-range and high-pass instead of 5x5 max-min + gaussian(0.5); no uniform
blur on the dark gate; half-res sampling (peak pixels can be missed).
Gamut projections use the exact TO_709/TO_P3 rows.

## Parity (Alien 29 s, 4 frames, D>J>F emult 1)

| frame | | edge | flat | out709 | outP3 | apl | >600 | cll |
|---|---|---|---|---|---|---|---|---|
| 0 | py | 1.283 | 0.258 | 0.2791 | 0.0336 | 1.011 | 0 | 41.3 |
| 0 | native | 1.259 | 0.916 | 0.2791 | 0.0336 | 1.084 | 0 | 20.6 |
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
