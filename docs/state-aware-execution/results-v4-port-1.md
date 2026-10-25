# V4 port step 1: gamut-occupancy fit — acceptance failed

## Result and gate

The requested constants cannot satisfy the preference constraints with the current
reference occupancy statistic. **No constants were accepted or installed.** The
native v4 port has not started; there are no new review renders. Steps 2–4 remain
behind the requested step-1 gate, rather than silently weakening its acceptance
criteria or introducing clip-specific exceptions.

`origin/main` was merged into `scene-director`, and `ext/maths` was initialized at
`f75c27ec51c036b525d0801ec0ff28ff6263d856` before this experiment. The measurement
code is `tools/state_aware/fit_v4_gamut.py`. Final evidence:

- `G:/state-aware/director/v4-port-1/fit.json`
- `G:/state-aware/director/v4-port-1/full-frame-certificate.json`
- `G:/state-aware/director/v4-port-1/windows/` (content-addressed measurements;
  the signatures in `fit.json` select the current records)

## Reference, targets and measurement

The pinned `experiments/v4_formation/gamut_occupancy_look.py` defines source
occupancy as the fraction of pixels with relative luminance above 0.02 whose
BT.709 saturation `1 - min/max` is greater than 0.85. The experiment uses the
same float64 conversion and calls `occupancy()` to cross-check every nonempty
sample against the threshold-count calculation. SDR decode uses the existing
review geometry at width 1920, full-range gbrp16le / 65280, power 2.4 and the
reference's BT.709-to-BT.2020 matrix.

The reference is loaded before the legacy render helpers. An assertion requires
its `v3ref` dependency to resolve inside `ext/maths`, and the evidence records the
actual imported paths and SHA-256 values. A review caught the legacy helpers
preloading the sibling maths checkout during the first attempt; the final
measurements were regenerated after fixing import order and provenance. Both
references in the final evidence resolve to this worktree's pinned submodule.

All 34 calibration pairs plus the Barbie anchor were measured: **35 records,
28 unique windows, 537 sampled frames**. Calibration windows are six seconds;
Barbie uses the actual ten-second review beginning at 44.56 s, as recorded in
`G:/state-aware/director/review/README.txt`. Sources are resolved from the original
keys, not abbreviated movie labels. In particular, `calib/hg_look` starts at
**0.50 s**, not the unclear calibration-2 Hunger Games window at 17.27 s.

Sampling uses every twelfth frame plus a midpoint in every inventory-cut segment.
Occupancy pools lit-pixel counts within each segment; the clip's effective look
is the duration-weighted mean of its per-segment looks. Cuts are taken from the
inventory by source path, not an optional field in a copied key. Segment minima
and maxima are retained. The acceptance test on clip means is deliberately
weaker than requiring every individual shot to remain within tolerance; it still
fails. These are inventory cut segments, not manually annotated shot boundaries.

There are seven unique positive-1.25 windows, with two repeat-window aliases,
plus Barbie: ten target records representing eight independent windows. Explicit
A/B and explicit weak preferences are accepted symmetrically. Same, unclear,
no-preference and implied labels are not hard targets; the Minecraft `A-implied`
row is diagnostic only. The one 1.55 preference is not relabelled as a 1.25 win.
Barbie is an explicitly requested calibration anchor, not held-out validation.
The numerical tolerance for “near 1.15” is 0.01; the requested 1.25 tolerance is
0.02. The incompatibility below is much larger than the choice of Barbie tolerance.

The pinned measurement/fit run completed in 748.58 seconds and exited 1 because
the acceptance criteria failed. That is offline decode/reference/fit wall time,
not native formation cost.

## Formula and rejected fit

At the tested base look of 1.25, doc 04's formula

`look_eff = 1 + (look - 1) * (1 - lambda * smoothstep(phi0, phi1, phi))`

is equivalent to the reference's floor form with

`floor = 1.25 - 0.25 * lambda`.

This equivalence is only asserted at base look 1.25; a constant floor and a
constant lambda are not equivalent for arbitrary look inputs. The minimax search
varied `phi0`, `phi1` and lambda within the fraction/range bounds, using the
reference smoothstep and keeping the fitted saturation threshold at 0.85.

The deterministic search returned the following **rejected compromise**, not
production settings:

| Parameter | Value |
|---|---:|
| phi0 | 7.672995572e-11 |
| phi1 | 0.1172945823 |
| lambda | 0.3120618475 |
| Equivalent floor at look 1.25 | 1.1719845381 |
| Saturation threshold | 0.85 |
| Maximum tolerance-normalized residual | 3.3048216488 |

An objective at or below 1 would meet the clip-mean constraints. Optimizer
convergence is not treated as proof of feasibility or global optimality; the
separate monotone lower-bound certificate below is what rules out acceptance.

| Clip / preference records | Start s | Target | Provisional reference mean | Rejected fitted mean | Residual |
|---|---:|---:|---:|---:|---:|
| Spider-Verse — calib/sv_look, calib2/pair01 | 12.88 | 1.25 | 1.250000 | 1.229044 | -0.020956 |
| Nocturne — calib/noc_look, calib2/pair04 | 9.05 | 1.25 | 1.191189 | 1.183904 | -0.066096 |
| Hunger Games — calib/hg_look | 0.50 | 1.25 | 1.187005 | 1.186612 | -0.063388 |
| Civil War — calib2/pair05 | 12.80 | 1.25 | 1.227709 | 1.198607 | -0.051393 |
| Civil War — calib3/pair09 | 19.52 | 1.25 | 1.218241 | 1.183904 | -0.066096 |
| Hunger Games — calib3/pair10 | 71.03 | 1.25 | 1.183219 | 1.193530 | -0.056470 |
| Oppenheimer — calib3/pair11 | 33.50 | 1.25 | 1.249184 | 1.223346 | -0.026654 |
| Barbie Full Trailer — explicit anchor | 44.56 | 1.15 | 1.199483 | 1.183048 | +0.033048 |

“Provisional reference” uses phi0=0.05, phi1=0.25 and floor=1.15. All target rows
fail under the rejected fitted compromise. The full JSON also contains the
unconstrained windows, per-shot looks, occupancy curves, and the Python F-only
outside-BT.709 diagnostics at looks 1.15 and 1.25. Those diagnostics render a
stride-four spatial grid with the reference's own outside-709 predicate; they
are **not** the native JD4/video observer or a reproduction of the historical
5.1%/0.9% Barbie measurements, and were not used to fit the constants.

## Why more knee/floor tuning cannot fix this statistic

For the measured shot occupancies, a linear-program relaxation allows **any**
non-increasing function `look(phi)` in [1, 1.25], with look(0)=1.25. This is more
permissive than the proposed smoothstep family, including permission to go below
the reference's 1.15 floor. It keeps every explicit positive-1.25 clip mean at
or above 1.23 and minimizes Barbie's mean look.

At the reference saturation threshold 0.85, its minimum is **1.2274767964**.
Consequently no smoothstep knees, lambda or floor can reach Barbie 1.15 while
preserving those clip means on these measurements.

A diagnostic threshold scan from 0 to 1 in steps of 0.001 found no threshold
whose relaxed minimum reached even 1.16. Its best minimum was **1.2167601010**
at threshold 0.318; over near-boundary thresholds 0.800–0.999 the minimum was
**1.2248916246**. This is a finite-grid sensitivity result, not a claim of a
continuous-threshold proof, and no nonreference threshold was accepted.

### Full-frame, explicit-preference certificate

To rule out sparse temporal sampling as the explanation, the certificate mode
measured every decoded frame of **Hunger Games 71.03 s** (an explicit B/1.25
preference) and Barbie 44.56 s, using the pinned reference:

| Window | Geometry | Decoded frames | Inventory-cut segments |
|---|---|---:|---:|
| Hunger Games 71.03 s | 1920x804 | 143 | 8 |
| Barbie 44.56 s | 1920x960 | 239 | 9 |

Actual timestamps come from FFmpeg `showinfo`; clip weights use the decoded
frame counts rather than nominal durations. There is no spatial subsampling in
this certificate. Preserving **only this one** Hunger Games clip at mean look
>=1.23 already implies Barbie's mean look is **>=1.2219607843** for any such
monotone function. The optimal relaxed clip means were 1.2300000000 and
1.2219607843. The evidence includes all frame counts, shot occupancies, the
relaxed look values and LP duals. The run completed in 201.29 seconds.

This failure therefore does not depend on inferred Minecraft preferences, on the
smoothstep optimizer getting stuck, or on the every-twelfth-frame sampling.

## Reproduction and hand-off

Run from `tools/state_aware` in this worktree, using the pinned Python and the
worktree FFmpeg executable:

```text
python -B fit_v4_gamut.py --root G:/state-aware --output G:/state-aware/director/v4-port-1 --ffmpeg C:/converter-project/halide-onnx-scene-director/cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe --sample-every 12
python -B fit_v4_gamut.py --root G:/state-aware --output G:/state-aware/director/v4-port-1 --ffmpeg C:/converter-project/halide-onnx-scene-director/cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe --certificate-pair calib3/pair10
```

The first command deliberately exits 1 when the fit fails acceptance; the second
records the full-frame constraint certificate. All G: media I/O was serial.

**Required decision:** a revised maths statistic/model for #27, or an explicit
change to the requested port gate/scope. Merely retuning the current scalar's
knees or floor is not sufficient. No title-specific exceptions, relaxed targets,
preference relabelling, native formation changes, shot-stable port, peak-guard
port or user review pairs were introduced in this step.
