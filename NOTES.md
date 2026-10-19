# Notes

Open follow-ups to revisit.

## Memory

- GPU release is verified: the debug-runtime trace shows per-buffer `cuMemFree`, then `Releasing cached compilation`, then `cuCtxDestroy` on the final lease. `nvidia-smi` showed 1103 MiB used before and after repeated CUDA demo runs.
- Host leaks are unverified. The Halide SDK forces the release CRT (`MultiThreadedDLL`, `_ITERATOR_DEBUG_LEVEL=0`), so `_CrtDumpMemoryLeaks` is unavailable. Options: Application Verifier page heap, or a loop of Session create/run/close while sampling process private bytes.
- `halide_device_release` returns `void`, so final release failures cannot be observed.
- One unexplained full-suite run timed out (exit 124) while running `session_yunet_cuda`. Not reproduced in an isolated run or two later full runs. Treat it as a possible intermittent hang in the CUDA Session path.

## Backend portability beyond CUDA

Model maths and schedules are pure Halide codegen; no hand-written CUDA exists. The CUDA-specific seams:

- `src/emit_ir.cpp`: `make_cuda_target`, capability allowlist.
- `src/emitters/conv.cpp`: GPU refinements gate on the CUDA backend but use generic GPU scheduling; unverified on other APIs.
- `src/assemble.cpp`: Anderson2021 is CUDA-tuned; other GPU APIs likely need another autoscheduler and their own validation.
- `src/session.cpp`: `halide_cuda_device_interface()` for the capability query and final release. Dirty-flag, device-evidence and copy-back logic are backend-generic.
- `src/aot.cpp`: device-code existence check is PTX-specific.
- Shared runtime is generated from the CUDA target; a second GPU feature must be added to that one runtime.

## Test coverage

12 CTest tests (`onnx_ir`, `emitters_cpu/cuda`, `session_{yunet,branching}_{cpu,cuda}`, `media`, `yunet_post`, `bounded_run`, `cuda_target`, `cuda_configuration_rejection`), about 6.5k test lines. Line/branch coverage is unmeasured; likely weakest in `src/aot.cpp` diagnostics and `src/emitters/conv.cpp` refinement guards.

Candidate tools (external, not project dependencies):

1. OpenCppCoverage: uses existing Debug PDBs, no rebuild; `--sources src`, exclude `generated`; `--cover_children` to wrap the supervisor. Slow under the 10% CPU cap.
2. `dotnet-coverage`: native instrumentation needs `/PROFILE` link flag.
3. clang-cl with `-fprofile-instr-generate -fcoverage-mapping` and `llvm-cov`: most precise, needs a second toolchain/build dir.

## Media boundary

- `BgrConverter::convert(const AVFrame&)` is the public entry for callers with their own FFmpeg decoders. It keeps one reusable scaler, references BGR24 frames without copying, and converts other formats at their original size. `read_image` uses it.
- Multi-frame video decoding lives only in `benchmark/video_reader.*`. It is not part of the library.

## Benchmark

- Run outside other Jobs: `bin\halide_onnx_bounded_run.exe --benchmark -- bin\halide_onnx_benchmark.exe [--backend cpu|cuda|both] [--frames N]`. `--benchmark` keeps the memory, deadline and cleanup limits but removes the CPU cap, affinity, priority and single-thread environment. Compile workers accept benchmark Jobs, so depth 5 can JIT.
- `BENCHMARK_DEPTH` (0..5) is fixed at configure time. Depth 4 builds an extra `yunet_profile` model pair (`--profile`, `*.funcs.tsv` labels); depth 5 links the compiler and Halide.dll.
- The 900 s deadline still applies. A full trailer pass per backend plus the depth-4 profiled pass can exceed it; use `--frames`.
- `cmake-build-debug` compiles project code with `/Od`, so preprocessing and conversion timings are unoptimised. Generated Halide code is always optimised. Use a Release build directory for representative stage numbers.
- The supervisor cannot relink itself while it supervises a build; copy it elsewhere before rebuilding it.
- Depth-4 CUDA profiler times are host-side samples; asynchronous kernels are attributed to whichever Func waits. Depth 5 gives isolated, synchronised per-node times.
- Observation, not investigated: the CPU profile attributes about 10 ms/run to `halide_free` and about 15 ms/run to waiting for parallel tasks.

## Optimisation

Done (details and numbers in `benchmark/results/conv-investigation-notes.md`):

- `refine_gpu_convolutions` replaces Anderson2021's schedules for internal dense and depthwise convolutions with register-blocked, 32×4-tiled kernels. CUDA inference went from 8.22 to 4.04 ms per frame (Release, GTX 1650 SUPER); shipped kernel time went from 5.3 to 2.0 ms.
- 1×1 → depthwise fusion was rejected. Anderson's fused kernels were the slowest, and standalone kernels won.
- Anderson search settings were tried and rejected: other seeds are worse, and beam > 1 or `randomize_tilings=0` crash.

Open:

- Conv_0 (3→16, 3×3, stride 2) is now the largest kernel at about 350 µs. Its input reads are stride-2, so only half of each fetched cache line is used.
- Host stages after threading (CUDA pipelined about 109 fps, serial about 76 fps): BGR conversion about 2.5 ms, preprocessing about 2.4 ms and frame-threaded decode run concurrently and compete for cores, which pushes CUDA inference from 4.0 to about 6 ms. NVDEC with an NV12 download was slower (69 fps pipelined). A zero-copy path is the next step for that; see the next item.
- Zero-copy GPU input: NVDEC frame (CUDA NV12) → Halide CUDA kernel → 640×640 FP32 directly. This removes the download, the swscale conversion, the CPU preprocessing and the 1 ms input upload. It changes preprocessing maths (resize from YUV instead of swscale BGR), so it needs new reference data and an accuracy check against ORT.
- The schedule replacement depends on Halide internals (`FuncSchedule::deep_copy`, `StageSchedule::get_copy`, `Function::schedule()` assignment). Re-verify it on any Halide SDK upgrade.
- `cmake-build-release` (BENCHMARK_DEPTH=5) is the place to run benchmarks; baseline and tuned runs are in `benchmark/results/`.
- Weight pruning:
  - Unstructured sparsity gives no speed-up with dense Halide Conv loops.
  - Structured channel pruning shrinks the work, but it is a model change: it alters outputs, needs retraining and accuracy validation, and would invalidate the frozen ORT reference fixtures.
  - YuNet's weights are only about 230 KB, so weight size is not the bottleneck; activation traffic and compute are.
  - Treat pruning as a separate model-preparation step, not a compiler feature.
- Reduced precision (FP16 storage/compute on GPU) is another model-level change with the same validation requirements.
