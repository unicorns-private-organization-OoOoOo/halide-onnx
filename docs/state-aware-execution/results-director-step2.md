# Director step 2: rule 1 (E excess-gain multiplier) proof

Native: `state_aware/stream_main.cpp` takes optional 7th arg `E_MULT` in [0,1];
J stage runs with `egain = 1 + (gain-1)*emult`; E_MULT=1 is bit-identical to before.
Built at `cmake-build-director/bin/Debug/state_aware_stream.exe` (Debug; configure
defaulted to Debug despite the Release flag — Release rebuild is a follow-up).
`tools/state_aware/render_ab.py`: `STREAM` is now `SA_STREAM`-overridable.
`tools/state_aware/direct.py`: per-clip probe loop (render window, observe, if
shadow amp > 1.15 step multiplier x0.8, max 4 probes + initial = 5 renders, keep best).

Measured (4 s window, every 8th frame, n=12 valid shadow frames):

| clip | order | emult | amp median |
|---|---|---|---|
| Alien ROMULUS 29 s | D>J>F | 1.0 | 0.317 |
| Alien ROMULUS 29 s | D>J>F | 0.5 | 0.305 |
| Alien ROMULUS 29 s | J>F (no deband) | 1.0 | 1.045 |
| Alien ROMULUS 29 s | J>F | 0.0 | 1.025 (= base 1.0248, passthrough proven) |
| Alien ROMULUS 72 s | J>F | 1.0 | 1.050 |
| Alien ROMULUS 72 s | J>F | 0.0 | 1.013 (= base 1.0131) |
| Barbie Teaser 27 s | D>J>F | 1.0 | NaN (no shadow area, stays at 1) |

Director loop result: Alien 29 s best = emult 1.0 after 1 probe (0.317 < 1.15, no step);
Barbie 27 s best = emult 1.0 (NaN, no step).

Verdict: PASS as a pipeline proof (plumbing scales gain, 0 = passthrough, loop runs
and keeps the best), FAIL as a rule that changes output: nothing on these clips
exceeds the 1.15 trigger, so the director always keeps multiplier 1. The trigger
threshold needs recalibration against noisier dark material, or the shadow gate
needs widening — that is director tuning, follow-up work. Detail on Barbie is
unchanged (multiplier 1, identical output).
