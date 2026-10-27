# RESUME: v4 default + SD-net steps a-d (stopped on request)

Stop point: step (d), the first SD-net training run. It was cancelled about 435 s in, with no output written to
`G:/state-aware/models/sd_net_v4_1`. Steps 1 and a–c are finished. Changes are uncommitted in the worktree and nothing is running.

## Done
1. **D>J>V is the default.**
   - `state_aware_stream`: ORDER is optional, default `D>J>V`. `D>J>F` selects v3.
   - `state_aware_gpu`: `--order` defaults to `D>J>V`. New V stage with `--v4-fixes` and `--white`.
   - `calib_observe`: optional ORDER argument.
   - `render_calib2.py`: new `--order` option.
   - ShotWhite moved to `state_aware/shot_white.{h,cpp}`.
   - `MODEL_CATALOG.md`: the JD4 row is updated. The SD and Loupe rows are not updated yet.
   - Built in `cmake-build-director`. The previous executables are kept as `*_prev4.exe` and `calib_observe_v3.exe`.
   - Stream checks: default output is byte-identical to the previous build's `D>J>V`, and `D>J>F` output is byte-identical to the previous build's (24 Minecraft frames).
   - GPU checks: `D>J>F` output is byte-identical to the previous build's. GPU `D>J>V` against stream `D>J>V`: MAE 0.0068 codes, max 6, p999 1 — the same level as F (`C:/tmp/v4def_gpu_parity.json`).
2. **(a) Feature tables measured.**
   - v4 table: `G:/state-aware/director/calibration-features-v4/`.
   - v3 table: `G:/state-aware/director/calibration-features-v3/`. It is identical (0 difference) to the old table.
   - Both cover 47 pairs (calib, calib2, calib3, calib4, v4review2): 27 unique windows, 324 samples.
3. **(b) Preference model fitted:** `G:/state-aware/sd-labels-v4/preference.json`.
   - 38 rows: 16 hard and 22 soft; 4 controls excluded.
   - Leave-one-title-out (LOTO) on hard rows: 13/16 at lambda 1 and 3, 14/16 at lambda 0.3.
   - Baselines on the same rows: majority side 12/16; "prefer the lower look" 6/10.
4. **(c) 220 shots relabelled:** `G:/state-aware/sd-labels-v4/manifest.json`, with windows in `windows/` and the log in `run.log`.
   - Label counts: 1.1×54, 1.15×11, 1.2×15, 1.25×39, 1.3×48, 1.35×35, 1.4×10, 1.45×2, 1.5×4, 1.55×2.
   - All 220 shots use detail 1.0.

## Next command (step d)
```
cd tools/state_aware
python -B sd_net.py --labels G:/state-aware/sd-labels-v4/manifest.json --output G:/state-aware/models/sd_net_v4_1
```
The run is NumPy-only (torch is broken in Python 3.13: `torch_cpu.dll` is missing) and takes about 10–20 min of CPU. It trains on 17 titles, holds out five, checks ONNX Runtime parity and writes `sd_net.{onnx,npz,json}` plus fixtures. Next, run the AOT compile-check (CPU, then CUDA, via `halide_onnx_bounded_run`):
```
B=cmake-build-director; M=G:/state-aware/models/sd_net_v4_1/sd_net.onnx
$B/bin/Release/halide_onnx_bounded_run.exe -- $B/bin/Release/halide_onnx_aot.exe --model $M --name sd_net --backend cpu --output-dir C:/tmp/sd_net_aot/cpu
$B/bin/Release/halide_onnx_bounded_run.exe -- $B/bin/Release/halide_onnx_aot.exe --model $M --name sd_net --backend cuda --output-dir C:/tmp/sd_net_aot/cuda --autoscheduler-plugin $B/_deps/halidesdk-src/lib/Release/autoschedule_anderson2021.dll --cuda-capability 75
```
The same graph with random weights already compiled for both CPU and CUDA. A pooled 1×1 tail had failed CUDA with "zero parallel tilings", so the network now outputs a 17×30 logit map and the host takes `look = 1.1 + 0.45·sigmoid(mean)`.

After that: write `docs/state-aware-execution/results-sd-net-3.md` and update the SD and Loupe catalog rows. In the JD4 row, the v4review2 tally should read "v4 4 + 1 weak, v3 1 weak".
