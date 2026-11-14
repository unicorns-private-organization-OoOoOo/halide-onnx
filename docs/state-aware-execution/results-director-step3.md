# Director step 3: Release exe, blockiness probe, observer speed

Release exe built: `cmake-build-director/bin/Release/state_aware_stream.exe`
(VS2026 `--config Release`); all runs below use `SA_STREAM` pointed at it.

## Blockiness (new `block_amp`: 8x8/16x16 boundary-vs-interior PQ gradient ratio in dark ref Y<5 nit, max over offsets)

| clip | base block_amp (p10/p50/p90) | jd4 block_amp (p10/p50/p90) |
|---|---|---|
| Alien ROMULUS 29 s | 0.9997/1.0000/1.0002 | 0.9926/1.0036/1.0151 |
| Alien ROMULUS 72 s | 0.9998/1.0001/1.0003 | 0.9905/1.0091/1.0891 |
| Barbie Full Trailer 102 s | 0.9997/1.0002/1.0006 | 0.9822/0.9916/0.9969 |
| Barbie Teaser 27 s | 0.9993/1.0000/1.0002 | 0.9848/1.0017/1.0079 |

Verdict: NO separation. Medians sit at ~1.00 for both variants on all clips; only
the JD4 p90 tail on Alien 72 s reaches 1.09 on isolated frames. The user's observed
dark-scene blockiness is not captured by this grid-ratio metric (likely it is
source-block amplification below the metric's sensitivity, or masked by D deband).
Rule 1 trigger is NOT switched: with no threshold separating base from JD4,
the probe loop keeps the shadow-amp trigger (which also never fires: JD4 amp
0.34/0.43 on Alien, gated NaN on Barbie). emult stays 1 everywhere.

## Observer speed: 488-617 ms/frame (FAIL vs 200 ms target)

Optimisations applied: float32 frame path, half-res masks (5x5 filters), subsampled
shadow/block statistics, subsampled gamut projections. 1230 ms -> ~490 ms (2.5x).
Remaining cost is per-frame numpy conversion (u16->float32, pow 2.4, matmuls),
the PQ LUT gather, and the 5x5 max/min+uniform filters. Reaching <200 ms needs
either every-16th-frame sampling, a Halide/CUDA observer kernel, or dropping the
max/min flatness mask — not done here.

Committed: observe.py (blockiness + speed), results-director-step3.md.
No native changes this step (E_MULT plumbing unchanged, Release build only).
