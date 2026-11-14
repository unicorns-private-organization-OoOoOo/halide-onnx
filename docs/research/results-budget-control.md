# Runtime budget control: implementation and verification

## Scope and contract

The user authorized a new control for the scene-aware director. `--budget-factor` replaces the fixed 1.1 multiplier in the average-light budget:

`B = (budget_factor * 203) * mean(original-source linear BT.2020 luminance)`.

Default factor **1.1**, reference white **203 nit**, existing `AMP_MAX` default **700 nit**, and the final **1000-nit linear channel ceiling** are unchanged. A factor of 1.6 allows 60% additional frame-average light relative to the source mapped at 203 nit. It is an allowance, not a uniform exposure multiplier or a requested mean that must be reached.

`AMP_MAX` independently limits the additional fifth-power tone amplitude to `AMP_MAX - 203`. Either the average budget or this amplitude limit can bind. Values above 1000 are nominal tone endpoints; they do not raise the output channel ceiling.

The new factor is constant for each CLI invocation; the budget is recomputed per frame from the original source. This is a usable action for a later per-shot policy, not a trained director or a per-frame control-input implementation. No new rating session, film relabelling, training, or shipping-default selection was performed.

## Coherent native propagation

- `sa_budget(input, budget_factor, budget)` computes the new budget without changing reductions or scheduling.
- `sa_detail_jd4(input, source, g_star, g_max, budget_factor, amp_max, output)` uses the same source-derived budget in both passes. Both `A0` and `Ah` use `amp_max - 203` instead of a fixed 497; provisional `kh` retains the same original-source budget.
- Formation, path-to-white and final projection consume the selected budget. Formation/path-to-white and JD4 receive the same amplitude setting.
- All five native consumers were migrated and rebuilt: `state_aware_chain`, `state_aware_stream`, `state_aware_gpu`, `calib_observe`, `v4_probe`.
- There are no added image allocations, reductions, GPU readbacks or changes to the projection algorithm for this control.

JD4's forward estimates remain approximations; final projection is authoritative. Historical nondefault-AMP_MAX renders used a JD4 predictor fixed at 700. The new consistent predictor may change those nondefault results. The unchanged default pair, 1.1/700, was checked directly against saved binaries.

## CLI and render interfaces

### Raw stream

Existing positional arguments retain their positions. Append the new named flag after any supplied positional prefix:

```text
state_aware_stream 1920 1080 --budget-factor 1.6
state_aware_stream 1920 1080 "D>J>V" 1.6 4 1.0 1.25 1500 --budget-factor 1.6
```

These commands read raw GBR16 frames from stdin and write PQ GBR16 frames to stdout. The first uses existing defaults for every other argument; the second explicitly sets AMP_MAX to 1500. White-policy/log/dump arguments still follow the positional AMP_MAX; the budget suffix follows them if supplied. No placeholder log or dump paths are needed merely to set the budget.

### Other native consumers

- Chain: `--budget-factor 1.6 --amp-max 1500`; `--budget-from` still controls the original budget reference.
- GPU video: `--budget-factor 1.6 --amp-max 1500` alongside existing input/output options.
- Observer: the same named flags; each JSONL row records the actual float32 `budget_factor` and `amp_max`.
- Probe: `v4_probe W H INPUT.f32 OUTDIR LOOK FIXES [ITERATIONS] --budget-factor 1.6 --amp-max 1500`.

### Existing rendering tools

- `render_slider.py --budget-factor 1.6 --amp-max 1500` sets both controls for the existing seven LOOK levels. It does **not** silently turn the colour slider into a budget slider. The normal and detail-proof paths use identical controls. Per-level, per-shot and session provenance record both values; resume rejects different values.
- `render_calib2.py` accepts optional per-side `budget_factor` and `amp_max` in its plan settings. Required `emult` and `look` remain. Omitted controls mean 1.1/700; implicit and explicit defaults normalize to an identical-control pair. Example setting:

```json
{"emult": 1.0, "look": 1.25, "budget_factor": 1.6, "amp_max": 1500}
```

- Calibration `--verify-only` rejects a plan whose settings differ from the recorded key rather than verifying the old render as if it used the new controls.
- HDR10 light metadata remains shared across alternatives within each comparison. Existing rated media and keys were not modified.

## Numerical input domain

New scalar parsing rejects malformed and nonfinite values before output/device work:

- Budget factor: float32 finite and at least 1; float32 `factor * 203` must remain finite.
- AMP_MAX: float32 finite and at least 203; float32 `5 * (amp_max - 203)` must remain finite, preventing JD4's `5*A` from overflowing before its multiplication by `y^4`.

There is no arbitrary 1500-nit upper parameter bound. These are numerical-domain checks, not a claim of safety for every invalid image or other control. Practical tested combinations are listed below. Python plan validation uses the same float32 operations as the native guards.

## Exercised verification

Built with the existing Visual Studio Release configuration, sequentially:

```text
cmake --build cmake-build-director --config Release --target state_aware_chain state_aware_stream state_aware_gpu calib_observe v4_probe --parallel 1
```

Actual CMake executable: the configured CLion 2026.1 Windows CMake in `CMakeCache.txt`; no generator/configuration switch was made.

Repeatable native behavior check:

```text
python -B tools/state_aware/budget_control_check.py --bin-dir cmake-build-director/bin/Release
```

With the retained pre-change binaries:

```text
python -B tools/state_aware/budget_control_check.py --bin-dir cmake-build-director/bin/Release --baseline-bin cmake-build-director/budget-control-check/baseline
```

Observed results:

- Nine neutral/black cases matched the analytical output. These exercise zero input, factor 1, budget-bound output, amplitude-bound output, AMP_MAX 203, and a factor-10/AMP_MAX-1500 input reaching exactly 1000 nit after projection.
- Fifteen textured cases across `F`, `V`, and `D>J>V` had finite, nonnegative output, mean luminance within the source-derived budget (relative tolerance 1e-4), and no linear channel above 1000.01 nit.
- Explicit versus omitted defaults were byte-identical. Pre-change versus rebuilt defaults were byte-identical for all three orders in the behavior check, plus nine separately captured 128x96 textured/neutral/black cases.
- A real twelve-frame raw-stream default output and the corresponding GPU-resident default output each matched their own saved pre-change output byte-for-byte. This is old/new parity within each path, not a claim that the stream and GPU decoders are mutually identical.
- Twenty-six malformed/out-of-domain stream/chain cases and fifteen GPU/observer/probe cases were rejected without creating their outputs. Finite values whose scaled budget or JD4 derivative factor overflowed were included.
- A direct preformation dump check held the original input identical and changed budget alone, then AMP_MAX alone. JD4's detailed image changed in each case (maximum absolute changes 0.0004154 and 0.00002587 in normalized linear RGB), proving both settings reached the predictor before formation.
- The observer processed twelve real frames with factor 1.6 / AMP_MAX 1500; maximum mean/budget ratio was 0.64321, maximum linear channel 928.375 nit. Per-row controls were recorded correctly.
- Two GPU-resident renders with differing budget factors produced different PQ output, and both passed Main10/PQ/BT.2020/limited-range, timing, mastering-display and light-SEI checks.
- The actual slider CLI rendered seven 144-frame alternatives with factor 1.6 / AMP_MAX 1500. HDR10 checks passed and sampled D/J inputs were identical across LOOK levels. A separate normal/proof render pair was byte-identical.
- The actual calibration CLI rendered and verified four files in two pairs. Its implicit/explicit-default pair had identical file hashes. Changed budget/amplitude resume attempts and a changed-plan verification request were rejected without overwriting the earlier verification.

## Real-shot interaction example

Illustrative smoke only: all pixels in twelve 640x272 native PQ frames from one already available shot, inverse ST2084 and BT.2020 luminance. This is not a preference result or a corpus-wide effect estimate. Values include native PQ quantization and precede lossy video encoding.

| Budget factor | AMP_MAX | Mean luminance (nit) | p99.9 luminance (nit) | Peak channel (nit) |
|---:|---:|---:|---:|---:|
| 1.1 | 700 | 58.64 | 359.85 | 703.72 |
| 1.6 | 700 | 74.57 | 697.41 | 703.72 |
| 1.1 | 1500 | 58.73 | 359.85 | 873.15 |
| 1.6 | 1500 | 83.03 | 998.93 | 998.93 |

On this shot, increasing only AMP_MAX left p99.9 luminance unchanged; increasing the budget opened more highlight range. Another real shot produced identical output at factors 1.1 and 1.6 with AMP_MAX 700, illustrating the opposite binding limit. Do not infer whole-chain brightness monotonicity or independent additive preferences from these examples.

## Evidence and next experiment boundary

Local evidence: `cmake-build-director/budget-control-check/verification.json`, saved baseline binaries, native outputs, slider/calibration verification and provenance. Temporary normal/proof scratch outputs were removed. The retained rendered smoke clips are not a user rating set.

The next controlled comparison can hold colour and detail fixed, vary budget at fixed AMP_MAX, then vary AMP_MAX at fixed budget. A small crossed comparison must test their interaction before combining preferred values. A learned scene-aware policy still needs Loupe's failures and human preferences to agree on actual candidate renders; this change only supplies the correctly connected controls.
