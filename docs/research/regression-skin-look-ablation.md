# First regression study: GPU skin-LOOK ablation

> Paused research study. The authoritative project goal and active TODOs are in [../GOAL.md](../GOAL.md).
> Preserve the media, key and saved judgments. No review-subset redesign is active; this study does
> not block RC-v1, and its human preference picks are not the model's training supervision.
> Workspace relocation: the checkout and artifacts now live under
> `C:/converter-project/halide-onnx-lib/.worktrees/scene-director/`. Absolute examples below record
> the original study location; current operating paths are in [../GOAL.md](../GOAL.md).
> Sealed manifests, logs and receipts retain their original bytes; do not rewrite them to match the move.

Approved by the user on 2026-11-16 as a research-only comparison, not a release/default change.
The current baseline is skin-LOOK 0.86; candidate is skin-LOOK off. This is an ablation, not a claim
that removing protection improves the converter. Existing historical mixed-setting sampled clean
renders are not the baseline for this study.

## Frozen inputs

- Manifest: `regression-gate-skin-look-ablation.json`, 30 exact six-second source windows / 11 titles.
- Manifest SHA-256: `71ed61186749a08404311581d73a48460f002dbc6fdbb5502f67ffdb0a191ccd`.
- Renderer SHA-256: `cf5261b0a64d8d7cafb4c4de0d07ab5a0d25373e6e7901ce68cc2cd03c893a28`.
- Both sides: GPU D>J>V, width 1920, gain 1.6, deband floor 4, E_MULT 1, LOOK 1.25, AMP_MAX 1500,
  budget 1.6, output peak 1000 nits, ptw/taper/sky enabled, white policy shot. Face cadence 12,
  coverage limit 0.5, EMA 0.5; skin-LOOK 0 disables face work in the current implementation.
- Source path/start/crop/cadence, file metadata, cache identities, and exact commands are recorded.
  Each completed render has a receipt containing media SHA-256, command, and ffprobe observations.
- Human review uses continuous six-second 10-bit BT.2020/PQ videos, not 12-frame metric samples.
  The metric sampler uses indices 0,12,...,132 separately and equally on each side.

## Commands and directories

PowerShell; these paths identify this study, not a placeholder candidate directory:

```powershell
& "C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe" -u -B "C:/converter-project/halide-onnx-scene-director/tools/state_aware/regression_render.py" render
& "C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe" -u -B "C:/converter-project/halide-onnx-scene-director/tools/state_aware/regression_gate.py" measure
& "C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe" -u -B "C:/converter-project/halide-onnx-scene-director/tools/state_aware/regression_gate.py" compare
& "C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe" -u -B "C:/converter-project/halide-onnx-scene-director/tools/state_aware/regression_render.py" prepare
& "C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe" -u -B "C:/converter-project/halide-onnx-scene-director/tools/state_aware/regression_review.py" check
```

Working directory: `C:/converter-project/halide-onnx-scene-director/`.
Study outputs: `C:/converter-project/halide-onnx-scene-director/cmake-build-director/regression-skin-look-20261116-r2/`.

- `media/default/` and `media/candidate/`: named renders and identity receipts.
- `metrics/`: per-side metrics, `comparison.json`, and `report.md`; comparison requires all 30 keys.
- `review/skin-look-ablation/`: blinded `pair01_A.mkv` / `pair01_B.mkv` through pair30, plus a media seal.
- `ratings/preferences.jsonl`: confirmed human judgments, separate from historical ratings.
- `review-results.json`: aggregate unblinded result, written only after all 30 judgments exist.
- `player/`: isolated mpv runtime (26 copied binaries, 214.2 MiB); `player/identity.json` records their
  SHA-256 hashes, source directory, and excluded local graphics-hook names.

Do not open the study's `key.json` or named side directories before rating if you want to stay blinded.
The review launcher displays only neutral pair IDs and A/B labels, not which setting each side uses.

## Human review (only after `check` says the set is sealed)

```powershell
& "C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe" -u -B "C:/converter-project/halide-onnx-scene-director/tools/state_aware/regression_review.py" review
```

Enable Windows HDR yourself and keep the same display/ambient configuration throughout. The launcher
uses mpv with a clean config, GPU-next/D3D11, explicit PQ/BT.2020, target-colorspace hint, a fixed
1000-nit target, and dynamic peak detection disabled equally on both sides. These options
request HDR output; they are not a measurement of physical panel luminance or proof that OS HDR is on.
The source PQ signal and display rendering remain distinct. Do not change OS/display settings mid-pair.

The default launcher uses an isolated, hash-checked copy of the installed `C:/mpv` runtime under
`C:/converter-project/halide-onnx-scene-director/cmake-build-director/regression-skin-look-20261116-r2/player/`.
It copies only mpv executables and runtime DLLs, excluding local graphics-hook names (`dxgi.dll`,
`d3d11.dll`, `d3d9.dll`, `opengl32.dll`, `reshade64.dll`); ReShade presets/shaders are not copied.
Initial creation copies 26 binaries (214.2 MiB). That copy already exists from the verified preview;
later launches verify `player/identity.json` hashes and reuse it rather than copying again.

The first preview showed ReShade loaded, not evidence that an effect altered pixels. The current
`C:/mpv/ReShadePreset.ini` has an empty `Techniques=` selection. That supports no selected effects in
this preset, but does not establish every earlier session's runtime state. The loading observation
alone does not invalidate existing ratings. Isolation prevents an overlay or later effect toggle
from entering this study. The original mpv installation, presets, and OS settings are untouched.

`--no-config` and `--load-scripts=no` disable configuration and automatic script loading; the explicit
study A/B script is still loaded. The isolated viewer was verified through screenshots and live
playlist/pause state: A/B labels, switching and no-save preview exit work. This verifies the player
surface, not the monitor's actual luminance or Windows HDR configuration.

- Tab or 1/2 switches sides while preserving playback time.
- a/b: clear A/B preference; Shift+A/B: slight preference; s: same; x: skip; q/Escape: stop.
- k/w/l/c/d/h/r toggle skin/whites/blacks/colour/detail/brightness/artefacts reason tags.
- The terminal accepts an optional note after a pick. Only confirmed judgments are saved.
- Relaunch the same command to resume; completed pairs are skipped. Skips are not counted as ties.
- `review --preview` opens one pair without saving a rating, for checking playback only.

After all 30 judgments:

```powershell
& "C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe" -u -B "C:/converter-project/halide-onnx-scene-director/tools/state_aware/regression_review.py" results
```

Report wins/losses/ties and title-bootstrap preference intervals per the research protocol. The
baseline remains unchanged regardless of automated output. Only the user can provide the A/B judgments
and authorize a subsequent shipping decision; an incomplete human review is never marked complete.

## Renderer revision 2: bounded demux termination

The initial renderer spent 428.633 seconds on the first six-second default clip, and a formation-only
half-second diagnostic timed out after 240 seconds. Static diagnosis found that the feeder continued
reading the remaining movie after `DemuxQueue` closed: `push` discarded packets without informing its
caller, and the render waited for `feeder.join()` at EOF.

The fix makes queue insertion return cancellation and stops the feeder. Queue ownership is isolated
in `state_aware/demux_queue.h`; `tests/test_demux_queue.cpp` covers producer cancellation on a full
queue, queued packet ownership, and closed/drained behavior. Only `state_aware_gpu` and this test
were built. `ctest -R '^demux_queue$' -C Release` passed.

After the fix, the same default render reports 7.699 seconds total. Both sides, metadata checks and
remuxes completed in 32.79 seconds. All 144 decoded default frames match the pre-fix output exactly
(`framemd5`). No formation settings or pixel math changed. The new binary is pinned above and the
study uses a fresh r2 output directory so earlier media/metric receipts cannot be silently reused.
The old incomplete diagnostic remains separate; no results are pooled across renderer identities.

## Completed automated stage; human review pending

The serial render/measure/prepare/check run completed in 2201.40 seconds. The sealed set contains
30 six-second pairs (60 HDR files) and all 30 expected metric comparisons, with no missing clips.
Human ratings were 0/30 at initial readiness; the later effectiveness check found **3/30 saved**.
Preview checks saved no judgments. No partial preference conclusion or default change is authorized.

| Research-screen outcome | Count |
|---|---:|
| Compared clips | 30 |
| Missing clips | 0 |
| Newly fired hard-damage flags | 0 |
| Strength-band regression clips | 0 |
| Relative chroma-peak trigger clips | 4 |

The automated research screen is **not passed** because four clips exceed the nominal 10% relative
chroma-peak rule. That uncalibrated visibility signal is not itself a human preference verdict.
Per-clip identities remain in the metric report, separate from the blinded review instructions.
One clip has no valid halo-region measurement (null diagnostic; an All-NaN aggregation warning),
not a proven zero-halo result. Halo is reported-only and was not used to waive or fire a hard flag.

## Review effectiveness check (after user reported no visible differences)

Exact decoded-frame hashes found **12/30 identical pairs** and 18 pairs with at least one differing
frame. All 30 pairs have matching frame timestamps; each contains 144 frames. Among the first five,
pair01/pair03/pair05 are identical, while pair02 differs in 36 frames and pair04 in 48. One other
pair differs in only two frames. These counts do not establish perceptual visibility or which side
is better. Saved evidence: `pair-difference-screen.json` in the study output directory.

The original sampled skin coverage is not interchangeable with the GPU's dynamic face/skin path,
so it was not used to infer which current renders differ. Equal MaxCLL/MaxFALL cannot distinguish
identical pixels from a localized chromatic change. The viewer saves time and pause state, switches
the playlist entry, and seeks `absolute+exact` before restoring playback.

**Recommendation: pause this low-information review rather than hunt for differences.** The three
saved judgments, original key, sealed media, and 30-pair protocol are unchanged. Any reduced review
needs an explicit eligibility amendment; do not silently drop pairs or present a subset as the
original 30-pair test. This skin-only ablation is not a prerequisite for the first SD-net RC contract,
training-target work, or backend/UI integration. Keep the current converter default unchanged.
