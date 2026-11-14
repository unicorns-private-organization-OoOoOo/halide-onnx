# V4 port step 3: premap speed and p0-only sky contract

Reference is ext/maths `dbf0869` (maths PR #36, p0-only sky-first). The premap
meets its target; scene_white does not yet. The p0-only sky contract is ported
and verified. v3 defaults stay byte-identical.

## Speed (1920-wide, GTX 1650, min of 3 x 60 iterations)

| Frame (rows) | Premap before -> after | scene_white before -> after |
|---|---|---|
| Hunger Games 71.03 (804) | 20.62 -> **2.41** | 2.79 -> 2.01 |
| Minecraft 80.5 (1036) | 26.43 -> **2.01** | 3.35 -> 2.46 |
| Nocturne 75.28 (872) | 21.82 -> **1.31** | 2.98 -> 2.03 |
| Black frame (804) | 20.94 -> **0.72** | 3.57 -> 2.88 |

Budget and both formation stages unchanged within noise. Machine shared, single
runs vary +/-30%.

What was slow: each premap output channel recomputed the whole 8-step tint
solve (~20k instr/px, 3x), and all transcendentals ran in software. Fixes, with
formulas unchanged: single fused solve (`ptw_m0`/`ptw_pull`, gate-0 pixels skip
it), shared log/exp per opponent stage, hardware `__nv_fast_log2f`/`__nv_exp2f`/
`__nv_fast_fdividef`, short expm1/log1p series where cancellation matters,
log2-space bisection with base+slope precompute. Now ~4.6k instr/px, no software
log/exp. CUDA-only libdevice calls are acceptable: every `sa_*` target is CUDA.

scene_white (~2-2.9ms vs 1ms target): cost spread over seven full-frame passes
plus ~30 launches; largest item is the per-row fine histogram (~0.64ms). Four
alternative histogram designs tried and dropped (>=2.4ms or broken, incl.
Halide shared-memory atomics becoming CAS loops). Under 1ms likely needs a
hand-written CUDA histogram with warp aggregation or fusing into an upstream
stage. Follow-up, not blocking the review set.

## Parity (fixtures at dbf0869, new source-domain reference)

| Metric | Max | p99 |
|---|---|---|
| v4 vs ref, native white | 4.49e-4 | 1.71e-4 |
| v4 vs ref, python white | 5.85e-4 | 1.89e-4 |
| premap_x | 1.17e-6 | — |
| hh | 2.26e-5 | — |
| sky weight p (new channel) | 1.26e-5 | — |
| taper/sky v4 vs ref | 1.37e-4 | — |

All within the 6.2e-4 budget. Sky core immune: pale-blue core fixture gives
p=1, hh=1, premap=input to 2.9e-8 at both looks. Real-frame premap maxima
(1.66e-3 HG71, 2.89e-3 Minecraft) sit on bisection step boundaries; the old
kernel had the same tail. scene_white outputs bit-identical counts, other slots
<=1.8e-7 from reordered sums.

p0-only port: `skyPastelWeight` on the premap input, gate *= 1-ss(0,.5,p); p as
new 5th premap channel read by formation_v4 (PTW on); no-PTW variant computes it
in place with the added ss(.01,.05,s0) factor. Probe/stream/chain updated for
5 channels.

## Observer (v4 port-2 -> port-3, v3 in brackets; v3 byte-identical on all six)

Look 1.25 — tint / sky gain / sky hue p95:
- Minecraft: .068->.069 (.105) / 1.109->1.127 (1.251) / 9.02->7.98 (7.42)
- HG 17.27: .070->.091 (.108) / 0.883->1.120 (1.251) / 10.0->5.04 (4.74)
- HG 71.03: .034->.036 (.046) / 1.055->1.121 (1.251) / 15.2->12.1 (9.05)
- Nocturne: .073->.090 (.102) / 0.884->1.115 (1.246) / 7.04->2.91 (3.00)

Look 1.5 — tint / gain / hue:
- Minecraft: .039->.042 (.126) / 1.216->1.246 (1.501) / 12.08->7.33 (6.49)
- HG 17.27: .041->.092 (.130) / 0.658->1.235 (1.501) / 30.3->4.75 (3.84)
- HG 71.03: .029->.034 (.055) / 1.121->1.235 (1.501) / 31.9->17.6 (7.43)
- Nocturne: .059->.098 (.123) / 0.690->1.229 (1.496) / 17.1->3.12 (2.51)

Chromatic-core mask (p>=0.5): gain 1.12 at 1.25, 1.23-1.24 at 1.5 on all four;
hue p95 4.5-5.5 deg (Minecraft, HG clips), 2.9-3.1 deg (Nocturne). Shadows and
APL unchanged. Accepted trade-offs per Main: weaker tint reduction on HG17.27/
Nocturne under the new contract (Minecraft .04491 vs old .04138 accepted to fix
Nocturne .72); legacy HG hue 17.13 and Minecraft tint .044907 accepted.

Evidence: `G:/state-aware/v4/parity/fixtures.json`,
`C:/tmp/obs/observe_port3.json` (copied to
`G:/state-aware/director/v4-port-3-evidence/` at commit time).

## Review set v4review2

`G:/state-aware/v4review2/pair01..pair13_{A,B}.mkv`: v3 (`D>J>F`) vs v4
(`D>J>V`, all fixes, ShotWhite) at look 1.25 AND 1.5 on Spider-Verse 12.88 /
102.83, Minecraft 80.5, HG 17.27 / 71.03, Nocturne 75.28, plus one identical
control — 13 pairs, numbered without hinting at the look. Same verified method
(seeded A/B, pair-max light, 6 s, HEVC Main10 PQ BT.2020, SEI on every key
frame). Key: `G:/state-aware/v4review2/key.json` (open after scoring).
