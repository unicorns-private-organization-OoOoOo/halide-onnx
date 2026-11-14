# Display-peak control verification

The user asked for the output peak to be a runtime input so higher-nit masters can be produced; their own display stays at 1000 nits.

## Change

`--display-peak N` (default 1000, domain `203 < N <= 10000`) is accepted by `state_aware_stream` (named suffix), `state_aware_chain`, `state_aware_gpu`, `calib_observe` (recorded per JSONL row as `display_peak`) and `v4_probe`. It replaces the hard-coded 1000-nit peak in:

- `sa_formation` and `sa_formation_v4`: tone ceiling, path-to-white allocation, channel clamps;
- `sa_ptw` premap target;
- `sa_detail_jd4`: headroom fade near the peak;
- `sa_detail` (PQ variants): channel limit;
- `sa_project`: final channel ceiling;
- `state_aware_gpu`: HDR10 mastering-display SEI and container side data.

Each generator takes a runtime `peak_nits` input, so one build serves all peaks. `AMP_MAX` and the budget factor are unchanged and independent; higher masters need `AMP_MAX` raised too.

## Default parity

The first build changed the default output by at most 1.5e-5 nit on about 2% of linear values, which showed up as one 10-bit code on 591 of 55,296,000 real-frame channel values. The other generators were not the cause. Specializing both formation outputs at `peak_nits == 1000` restores the compiler's former constant-folded arithmetic; afterwards:

- chain `F`, `V`, `D>J>V` textured outputs are byte-identical to the retained pre-change binaries;
- the stream's 12 real Walter Mitty frames (1920 wide) are byte-identical, with and without shot-white and budget 1.6;
- `state_aware_gpu` default `--dump-pq` on a real 0.5 s clip is byte-identical;
- explicit `--display-peak 1000` equals the omitted default.

Retained pre-change binaries: `cmake-build-director/display-peak-check/baseline/`.

## Peak behaviour

`python -B tools/state_aware/budget_control_check.py --bin-dir cmake-build-director/bin/Release --baseline-bin cmake-build-director/display-peak-check/baseline` passed (`cmake-build-director/display-peak-check/native-check.json`):

- Neutral analytic cases match `min(budget, AMP curve, peak)` at peaks 600, 1000, 2000 and 4000.
- Textured cases across `F`, `V`, `D>J>V` stay within budget and never exceed the peak. Maximum channels: 487.8 nit at peak 600, 1130.0 at 2000, 1643.7 at 4000, so output now really exceeds the former 1000-nit ceiling when allowed.
- 42 malformed or out-of-domain controls were rejected without output, including 16 display-peak cases (`nan`, `inf`, 203, 100, 10001, 1e38, junk, empty).
- GPU video: default mastering max luminance 1000 nit; `--display-peak 4000 --amp-max 4000 --budget-factor 8` wrote 4000 nit with measured MaxCLL 432 / MaxFALL 75 on that clip.
- The observer recorded `display_peak` 2000; the probe accepted the flag.

## Limits

Only the 1000-nit tier has been judged by eye; peaks above it are numerical checks, not perceptual validation. The Python research render tools still declare 1000-nit mastering and do not pass the flag; they are unchanged because the rated sessions were produced at 1000.
