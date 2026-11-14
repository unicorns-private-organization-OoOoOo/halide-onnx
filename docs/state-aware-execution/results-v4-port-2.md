# V4 port step 2: taper, PTW and sky gate as a native `V` stage

All three decided fixes are implemented natively behind a new `V` (v4 formation)
stage. `F` and every default path are untouched. `sa_formation.cpp` is
unmodified. Nothing in this step changes look defaults (1.25), JD4 detail, the
occupancy fit (#27, back with maths), shot stability (#30) or the peak guard
(#32, cost-only when asked). Reference revision for all parity below is
ext/maths `6f0e266` (slew clamp included).

## What was built

- `state_aware/generators/sa_ptw.cpp`: `sa_scene_white` (frame reduction) and
  `sa_ptw_premap` (per-pixel Y-exact premap, request scale `hh`, 6-step mu
  bisection unrolled, cast direction GP5c and SkyFix as in the reference
  defaults).
- `state_aware/generators/sa_formation_v4.cpp`: v4 formation with shadow taper
  (#24) and sky/pastel gate (#28) as request scales, plus PTW input handling.
  With no fixes enabled it is bit-equal to `sa_formation` on every fixture at
  looks 1.25 and 1.5.
- `state_aware/v4_probe.cpp`: offline parity probe (current-frame white).
- `state_aware/stream_main.cpp`: new `V` stage; `V` uses ShotWhite by default
  (reference EMA, 0.005/frame slew clamp, hold on fallback frames), reset only
  on `sa_cutdetect` cuts (`max(hist,struct) > 0.45`); `frame` selectable as the
  10th argument. `chain_main.cpp`: `V` stage with `--v4`.
- Tools: `tools/state_aware/v4_parity.py`, `tools/state_aware/v4_observe.py`.

Build: `cmake --build cmake-build-director --config Release --target v4_probe state_aware_stream state_aware_chain` (inside the worktree only).

## v3 default byte-identical proof

- Chain `--order D>J>F --look 1.5`: identical SHA-256 from old and new binaries.
- Stream: all six clips, full 6 s `D>J>F` at look 1.25, identical SHA-256 from
  old and new binaries in all four observer runs.
- Pre-change baselines kept as `state_aware_{chain,stream}_v3base.exe` in the
  build output (originals in `G:/state-aware/v4/baseline_bin`).

## Per-fix fixture parity (max / p99 output nits vs float64 reference)

Native v3 itself differs from the float64 reference by up to ~1.3e-4 / 8e-5;
that is the scale below. Fixtures: `G:/state-aware/v4/parity/fixtures.json`
(41 rows).

| Fix | Result |
|---|---|
| #24 taper | Same as v3's own error (worst row ~5.1e-5 max / 2.6e-6 p99). Bit-identical to v3 at look 1.25; changes 99% of shadow-grid pixels at 1.5. |
| #28 sky/pastel | Worst row 1.4e-4 max / 8.2e-5 p99. Zero-weight pixels bit-identical to v3. |
| #25 PTW, premapped pixels | x' <= 1.2e-6, hh <= 1.7e-5. |
| #25 PTW, output | <= 6.2e-4 max / 2e-4 p99 (native white); <= 4.7e-4 with the Python per-frame white. |
| All three combined | <= 6.2e-4 max / 2e-4 p99. |

The tint `m` needs a cancellation-free fp32 difference: a plain fp32 version
was ~0.15% off, flipped one bisection step and gave errors up to 0.65 nits.

Scene white alone vs `scene_white()`: p95 threshold via the contract's log2
1024-bin histogram plus a 1024-bin linear refinement lands within ~1e-6 of the
exact percentile (`white_threshold_hist` match ~1e-8). First frames: white
chromaticity <= 5e-8 u'v', c <= 5e-5, D <= 4e-5. HG17.27 candidate/kept counts
exact; Minecraft 80.5 differs by 3 of 99,193 pixels from the threshold
approximation. The dark fixture falls back on both sides (19 vs 26 candidates,
both < 50).

## Per-stage GPU ms (1920x~800, mean of 19-29 probe iterations)

| Stage | ms |
|---|---|
| budget | 0.16-0.25 |
| scene_white | 2.7-3.6 |
| ptw_premap | 19.2-24.7 (probe measured 21.5/28.0 on the white clips) |
| formation_v4 | 1.3-2.1 |
| formation_v3 | 0.8-1.1 |

`scene_white` started at ~2.4 s from contended atomic CAS loops in the
second-level histogram; per-row histograms fixed it. The premap went from ~38
to ~20 ms after removing divisions. The premap (~19k FMAs, ~300 ex2/pixel) is
the real-time blocker; follow-ups are reduced-resolution solve, a PQ lookup, or
dropping the always-evaluated fallback path.

White source: chain/probe use the current frame's white; stream `V` uses
ShotWhite (slew 0.005/frame verbatim from 6f0e266; no flash flag — the reference
flash rule needs lookahead). Cut caveat: `sa_cutdetect` runs on linear BT.2020
but its 0.45 threshold was validated on gamma-encoded data; recalibrate or feed
it gamma.

ShotWhite stability (max log-LMS step, reference `check_shotwhite_clips.py`
measure): per-frame white 0.340/0.298 raw max on Minecraft/HG17.27;
native ShotWhite held max 0.00500010/0.00500008 vs reference held
0.00500000/0.00500000 (delta 6e-8). u'v' frame-to-frame max drops
0.032->0.0023 / 0.042->0.0009. Meets the 0.005 parity target.

## Observer effects, look 1.25 and 1.5 (evidence: `G:/state-aware/v4/observe/observe_all.json` plus `observe_{ptw,taper,sky}/observe.json` ablations)

Mean picture level moves <= 1e-4 nits everywhere. Per-fix ablations confirm
each fix moves only its own metric.

| Clip | Metric | v3 | v4 (all fixes) |
|---|---|---|---|
| Spider-Verse 12.88 s | shadow lift 1.25->1.5, mean / p95 max-channel nits | 0.284 / 1.21 | 0.004 / 0.0 |
| Spider-Verse 102.83 s | same | 0.412 / 1.16 | 0.003 / 0.0 |
| Minecraft 80.5 s | near-white tint 1.25 / 1.5 (source 0.084) | 0.105 / 0.126 | 0.068 / 0.039 |
| Hunger Games 17.27 s | same (source 0.087) | 0.108 / 0.130 | 0.070 / 0.041 |
| Hunger Games 71.03 s | sky median chroma gain 1.25 / 1.5 | 1.25 / 1.50 | 1.06 / 1.12 |
| Nocturne 75.28 s | same | 1.25 / 1.50 | 0.88 / 0.69 |

Raising look now makes near-whites whiter instead of more tinted, as decided.

Two regressions needing a maths decision (visible in the v4 column above):
- Sky hue p95 rises with all fixes: HG71.03 9.0->15.2 deg at 1.25,
  7.4->31.9 at 1.5; Nocturne 2.5->17.1 at 1.5. PTW causes most of it (stronger
  pull at higher looks rotates low-chroma pixels toward neutral); the sky gate
  alone adds a little (HG71.03 at 1.25: 9.0->10.7).
- Nocturne sky gain lands below 1 under PTW alone (0.88/0.69): desaturation,
  not protection.

## Review set

Rendered after the port passed parity (regressions flagged, not hidden):
`G:/state-aware/v4review/pair01..pair07_{A,B}.mkv` — v3 (`D>J>F`, look 1.25)
vs v4 (`D>J>V`, look 1.25, all three fixes, ShotWhite) on the six clips above
plus one identical control. Same verified method (seeded A/B, pair-max light,
6 s, HEVC Main10 PQ BT.2020, mastering + CLL/FALL SEI on every key frame).
Verification: passed, 14 files in 7 pairs, zero problems
(`G:/state-aware/director/v4-port-2-evidence/verification.json`).
Key: `G:/state-aware/v4review/key.json` (open after scoring). README gives only
`A / B / same` format.

Follow-ups for maths: (1) premap speed; (2) sky hue drift + Nocturne
desaturation; (3) cut-detector input calibration; (4) live flash flag.
