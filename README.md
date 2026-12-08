# halide-onnx-lib

Compiles static FP32 ONNX graphs to Halide ahead of time, for the CPU (AVX2) and CUDA backends, and runs them through a small C++20 runtime. YuNet face detection is the only model in the tree.

Third-party dependencies: Halide 21.0.0 SDK and the BtbN FFmpeg 8.1.3 LGPL shared SDK. Both are pinned by URL and SHA-256 in CMake. Windows x64 with MSVC only.

## Building

```
cmake -S . -B cmake-build-release -G Ninja -DCMAKE_BUILD_TYPE=Release [-DBUILD_TESTING=ON] [-DBENCHMARK_DEPTH=0..5]
cmake --build cmake-build-release --parallel 1
```

| Cache variable | Default | Meaning |
|---|---|---|
| `HALIDE_ONNX_CUDA_CAPABILITY` | `75` | Minimum PTX compute capability. One of 30 32 35 50 61 70 75 80 86. Use a separate build dir per baseline. |
| `BENCHMARK_DEPTH` | `0` | Detail level of `halide_onnx_benchmark` (see Benchmarks). |
| `BENCHMARK_MEDIA` | trailer path | Default video for the benchmark. |
| `BUILD_TESTING` | `OFF` | Builds the CTest suite and its fixture models. |

All model generation runs under `halide_onnx_bounded_run`. That job supervisor caps generation at 4 GB of memory, 10% of the CPU on one core and 900 s. A cold build can hit the 900 s deadline; rerunning the same build resumes where it stopped.

## Adding a model

```cmake
halide_onnx_add_model(NAME yunet MODEL ext/pycode/models/face_detection_yunet_2023mar.onnx [PROFILE])
```

This produces:

- the link targets `yunet_cpu_model` and `yunet_cuda_model`;
- the headers `yunet_cpu.model.h` and `yunet_cuda.model.h`, which declare `const CompiledModel& halide_onnx::models::yunet_cpu()` and `yunet_cuda()`;
- the weight blobs `bin/yunet_{cpu,cuda}.weights.bin`.

`PROFILE` builds with Halide's sampling profiler and writes `*.funcs.tsv`, which maps Halide Func names to ONNX nodes.

Supported operators: Conv, Relu, Sigmoid, Add, MaxPool (2×2 stride 2), Reshape, Resize (nearest/asymmetric/floor with integer scales), Transpose. Anything outside that subset (dynamic shapes, other operators, external data) is rejected with a node-specific error.

The compiler CLI is `halide_onnx_aot`; run it with `--help` for options.

## Runtime API

```cpp
#include "halide_onnx/session.h"
#include "yunet_cuda.model.h"

using namespace halide_onnx;

const CompiledModel& model = models::yunet_cuda();
Session session(model, exe_dir / model.weights_filename);
TensorView input{model.inputs[0], std::span<const float>(data, count)};
RunTimings timings;                                         // optional
std::vector<OwnedTensor> outputs = session.run({&input, 1}, &timings);
session.close();
```

- **`CompiledModel`** (`compiled_model.h`): a static descriptor generated per model and backend. It holds the name, `Backend`, CUDA capability, target string, input/output `TensorSpec`s in ONNX row-major order, the weight table, SHA-256 hashes, and the `invoke` entry point.
- **`Session`**:
  - Loads and SHA-256-checks the weight blob once, from a file or, with `Session(model, std::span<const std::byte>)`, from memory (e.g. embedded in a binary).
  - Binds inputs by name in any order. Shapes must match exactly; FP32 contiguous only.
  - Returns freshly owned outputs on every `run`. `run_into(inputs, outputs)` is the positional, allocation-free variant: input pointers and caller-owned output buffers, in model order.
  - On CUDA it requires device-write evidence on every output, then copies back. It never falls back to CPU.
  - A failed input check leaves the session usable. A native Halide failure closes it.
  - `close()` is idempotent; the last CUDA session to close releases the device.
- **`RunTimings`**: when passed, `upload_ms`, `compute_ms` (device-synchronised) and `download_ms` are filled in. On CPU only `compute_ms` is set.

### Images (`image.h`)

- **`BgrImage`**: an owning 8-bit BGR frame backed by an FFmpeg `AVFrame`. `view()` returns a `BgrView` (data, width, height, row stride); `row(y)` gives a span of one row.
- **`read_image(path)`**: decodes the first frame of any format FFmpeg can decode.
- **`write_image(path, image)`**: writes `.png` or `.jpg`/`.jpeg`.
- **`BgrConverter::convert(const AVFrame&)`**: the entry point for callers that run their own FFmpeg decoding. It keeps one reusable converter, references BGR24 frames without copying, and converts every other format at its original size. swscale picks its own slice-thread count; output stays bit-exact.

### YuNet (`yunet.h`)

- **`preprocess_yunet(BgrView, TensorSpec)`**: BGR stretch-resize to 640×640, half-pixel bilinear, FP32 planar output. Rows are computed in parallel with `std::execution::par`; output is bit-exact.
- **`decode_yunet(outputs, width, height, DetectorOptions)`**: decodes the score, box and landmark heads, runs NMS and maps results back to image coordinates. Returns `Detection { xyxy, score, landmarks[5] }`.
- **`draw_boxes(BgrImage&, detections)`**: draws a 3-pixel red border around each detection.
- **`YunetDetector`**: the pass-through entry point. It owns a `Session` and a `BgrConverter`. No encoding or decoding happens in this layer.
  - **`detect(BgrView)`**: preprocess → inference → decode + NMS. Returns detections in image coordinates.
  - **`annotate(const AVFrame&)`**: converts any FFmpeg frame to BGR (BGR24 frames are referenced, not copied), detects, and draws the boxes on a private copy. Returns `Annotated { BgrImage image; std::vector<Detection> detections; }`. The caller's frame is never modified.
  - **`close()`**: closes the underlying session.

```cpp
YunetDetector detector(models::yunet_cuda(), exe_dir / "yunet_cuda.weights.bin");
Annotated out = detector.annotate(*frame);   // frame: your decoded AVFrame
// out.image.view() / out.detections
```

The demo `halide_onnx_demo [--image P] [--output P] [--backend cpu|cuda] [--score-threshold V]` wires all of this together.

## abcurve DLL package (Windows)

The build also produces `bin/abcurve.dll`: hazard, brake, choice_split and motor for the CPU and CUDA behind a C ABI (`halide_onnx/abcurve.h`), with a header-only C++20 wrapper (`halide_onnx/abcurve.hpp`). The weights are embedded in the DLL, and only plain C crosses its boundary, so Debug (`/MDd`) and Release consumers link the same binary. It needs the MSVC 2026 runtime (`MSVCP140.dll` 14.51 or newer) and, for CUDA, an NVIDIA driver.

On an x86-64 CPU with AVX2 and FMA, the four models' CPU outputs are bit-identical to ONNX Runtime 1.30's CPU execution provider. The CPU backend repeats ONNX Runtime's arithmetic op by op: MLAS's FMA3 logistic and exp kernels, its GEMM summation order for constant weights (fused multiply-adds in 256-wide K blocks, bias first), and the GRU's gate helpers. Other ONNX Runtime versions or CPUs may round differently. CUDA results are not bit-identical to the CPU.

`tools/abcurve/stress.py` checks this bit for bit and exits 1 on any difference. `tools/abcurve/compare.py` measures both backends and ONNX Runtime against a float64 ONNX Runtime reference. Both take `--dll <path to abcurve.dll>` and need numpy and onnxruntime; `compare.py` also needs onnx.

```
cmake --build cmake-build-release --target halide_onnx_abcurve
cpack --config cmake-build-release/CPackConfig.cmake -B dist     # dist/halide_onnx-0.1.0-win64.zip
```

Install and `cpack` do not build anything themselves, so build `halide_onnx_abcurve` first. The zip is a self-contained SDK: `README.md` at its root (from `cmake/abcurve_sdk_README.md`) covers requirements, CMake and non-CMake integration and the API; `docs/abcurve-models.md` documents every model's inputs and outputs; `examples/` holds the examples.

In the consuming project, with the extracted zip on `CMAKE_PREFIX_PATH` (or `halide_onnx_ROOT`):

```cmake
find_package(halide_onnx 0.1 CONFIG REQUIRED)
target_link_libraries(app PRIVATE halide_onnx::abcurve)
add_custom_command(TARGET app POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
    $<TARGET_RUNTIME_DLLS:app> $<TARGET_FILE_DIR:app> COMMAND_EXPAND_LISTS)
```

```cpp
#include <halide_onnx/abcurve.hpp>

abcurve::Session motor(abcurve::Model::Motor, abcurve::Backend::Cuda);   // throws abcurve::Error
abcurve::Buffers io(motor);                                              // sized from the model
// fill io.input(0..2): coarse [1,70,9], fine [1,54], dynamics [1,8]
motor.run(io);                                                           // io.output(0..1): encoded, coefficients
```

`examples/abcurve` (also in the zip under `examples/abcurve`) is a complete consumer: `abcurve_models.h` is a typed front end with fixed-size storage that checks every size against the DLL at startup and feeds motor's `encoded` straight into choice_split. Inside the extracted zip it finds the SDK by itself; elsewhere its CMakeLists takes `CMAKE_PREFIX_PATH` or the zip directly: `-DHALIDE_ONNX_PACKAGE=<path or URL of the zip>`.

## Tests

`ctest --test-dir cmake-build-debug -j 1` runs 12 tests:

- the ONNX reader and IR;
- per-operator maths against scalar oracles, on CPU and CUDA;
- the AOT sessions on YuNet and a branching graph, against frozen ONNX Runtime outputs (YuNet tolerance rtol 1e-3, atol 1e-4);
- media I/O and YuNet decoding;
- the job supervisor, CUDA targeting and capability rejection.

`tools/prepare_reference.py` regenerated the frozen fixtures once, offline. It is never run by the build.

## Benchmarks

```
bin\halide_onnx_bounded_run.exe --benchmark -- bin\halide_onnx_benchmark.exe [--backend cpu|cuda|both] [--frames N] [--warmup N] [--node-iterations N]
```

`--benchmark` keeps the memory, deadline and cleanup limits but drops the CPU cap. It must be the outermost job.

| `BENCHMARK_DEPTH` | Adds |
|---|---|
| 0 | End-to-end and inference FPS |
| 1 | Per-stage mean/p50/p95/p99/max: decode, BGR conversion, preprocess, inference, decode+NMS |
| 2 | CUDA upload / compute / download split |
| 3 | Peak private memory, process GPU memory (DXGI), CPU cores used |
| 4 | Halide profiler time per Func, grouped by ONNX node and operator (builds extra `yunet_profile` models) |
| 5 | Each ONNX node JIT-compiled on its own and timed in isolation (links the compiler) |

### YuNet results

Setup:

- **Machine:** GTX 1650 SUPER, driver 591.44, CUDA capability 75 build.
- **Build:** `cmake-build-release`.
- **Input:** `Doomsday_Trailer5.mov`, 1920×1080 at 23.976 fps.
- **Method:** 300 measured frames after 5 warmup frames; median of 3 runs.
- **Raw output:** `benchmark/results/`.

| Metric | CUDA before | CUDA now | CPU now |
|---|---|---|---|
| Inference | 8.22 ms | **4.04 ms** | 33.6 ms |
| Inference FPS | 122 | **247** | 29.7 |
| End-to-end FPS (decode → detections) | 35.0 | **43.8** | 18.8 |
| GPU kernel time per frame (Nsight Systems) | 5.30 ms | **1.99 ms** | — |
| Upload / compute / download | 1.24 / 6.61 / 0.37 ms | 1.06 / 2.65 / 0.32 ms | — |

These numbers used single-threaded decode, colour conversion and preprocessing: about 7 ms, 5 ms and 6 ms per 1080p frame. Run-to-run spread was 1–6%.

#### Host-side changes (end-to-end FPS, median of 3 runs)

| Change | CUDA serial | CUDA pipelined | CPU serial |
|---|---|---|---|
| Before host changes | 41.8 | 50.4 | 17.4 |
| + threaded swscale, parallel preprocessing | 49–63 | 72 | 16–19 |
| + frame-threaded software decode (`--decode-threads 0`) | **75.9** | **109.0** | 23.3 |
| NVDEC (`--hw-decode 1`) instead of software decode | 42.2 | 68.7 | 16.8 |

- **Pipelined:** `--pipelined 1` decodes, converts and preprocesses on a producer thread, with a queue two frames deep.
- **Per-frame host cost now:**
  - decode about 0.2 ms per call, because FFmpeg's frame threads decode ahead;
  - BGR conversion about 2.5 ms (swscale slice threads, still bit-exact);
  - preprocessing about 2.4 ms (rows run through `std::execution::par`, still bit-exact).
- **Noise:** spread was much larger in this session (up to ±25%), because decode, swscale and preprocessing threads compete with everything else on the host. With all those threads busy, CUDA inference rose from 4.0 to about 6.0 ms. The CPU backend gains nothing from pipelining, because its inference already uses every core.
- **NVDEC was slower:** each frame is downloaded as NV12 and converted on the CPU, and the decoder gets no frame-threading lookahead. Hardware decode only pays off if frames stay on the GPU through preprocessing.

"Before" is the Anderson2021 schedule alone. "Now" adds `refine_gpu_convolutions` (`src/emitters/conv.cpp`): every internal dense and depthwise Conv gets a hand schedule with a register-blocked 32×4 tile in place of Anderson's.

Largest remaining CUDA kernels:

| Kernel | Time per frame |
|---|---|
| Conv_0 (3→16, 3×3 stride 2, 320²) | 350 µs |
| Conv_15 | 132 µs |
| MaxPool_18 | 123 µs |
| Conv_2 | 115 µs |

The full investigation is in `benchmark/results/conv-investigation-notes.md`; open items are in `NOTES.md`.
