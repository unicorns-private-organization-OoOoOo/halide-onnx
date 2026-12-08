# halide_onnx abcurve SDK (Windows x64)

`abcurve.dll` runs the four abcurve models (hazard, brake, choice_split and motor) on the CPU or an NVIDIA GPU. The
weights are embedded in the DLL, so it is the only file your application ships. Its API is plain C, with a header-only
C++20 wrapper.

## Contents

| Path | |
|---|---|
| `bin/abcurve.dll` | the runtime; ship it next to your executable |
| `lib/abcurve.lib` | import library |
| `include/halide_onnx/abcurve.h` | C API |
| `include/halide_onnx/abcurve.hpp` | C++20 wrapper: `abcurve::Session`, `abcurve::Buffers`, `abcurve::Error` |
| `lib/cmake/halide_onnx/` | CMake package, target `halide_onnx::abcurve` |
| `docs/abcurve-models.md` | every model's inputs and outputs: names, shapes, order, meaning |
| `examples/abcurve/` | a complete CMake consumer, with a typed front end you can copy (`abcurve_models.h`) |
| `share/halide_onnx/licenses/` | third-party licences |

## Requirements

- Windows x64 with the Microsoft Visual C++ 2026 runtime (`MSVCP140.dll` 14.51 or newer; the VS 2026 redistributable).
- CPU backend: an x86-64 CPU with AVX2 and FMA.
- CUDA backend: an NVIDIA GPU of compute capability 7.5 or newer (Turing onwards) with a current driver. The CUDA toolkit
  is not needed. Opening a CUDA session fails without a capable GPU; it never falls back to the CPU on its own.

Because only plain C crosses the DLL boundary, Debug (`/MDd`) and Release builds of your project link the same DLL.

## Try the example

From the extracted SDK:

```
cmake -S examples/abcurve -B build-example
cmake --build build-example --config Release
build-example\Release\abcurve_example.exe          (add "cuda" to use the GPU)
```

With a single-config generator such as Ninja, the executable is `build-example\abcurve_example.exe`. It prints every
model's tensors, runs all four models and times motor + choice_split.

## Use it in your project

### CMake, SDK extracted on disk

Point `CMAKE_PREFIX_PATH` (or `halide_onnx_ROOT`) at the extracted folder, then:

```cmake
find_package(halide_onnx 0.1 CONFIG REQUIRED)
target_link_libraries(app PRIVATE halide_onnx::abcurve)

# abcurve.dll is the only runtime file: copy it next to the executable.
add_custom_command(TARGET app POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different $<TARGET_RUNTIME_DLLS:app> $<TARGET_FILE_DIR:app>
    COMMAND_EXPAND_LISTS)
```

### CMake, straight from the zip

The zip can come from a local path or a URL. CMake extracts it into the build tree:

```cmake
include(FetchContent)
FetchContent_Declare(halide_onnx_sdk
    URL "C:/sdks/halide_onnx-0.1.0-win64.zip"        # or https://...
    # URL_HASH SHA256=<sha256 of the zip>            # recommended for a URL
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(halide_onnx_sdk)
find_package(halide_onnx 0.1 CONFIG REQUIRED PATHS "${halide_onnx_sdk_SOURCE_DIR}" NO_DEFAULT_PATH)
target_link_libraries(app PRIVATE halide_onnx::abcurve)
```

Add the same POST_BUILD copy as above. `examples/abcurve/CMakeLists.txt` accepts this route too:
`-DHALIDE_ONNX_PACKAGE=<path or URL of the zip>`.

### Without CMake

Add `include/` to the include path, link `lib/abcurve.lib` and copy `bin/abcurve.dll` next to your executable. C
(C99 or later) uses `abcurve.h`; C++20 can use `abcurve.hpp`.

## API in brief

C++:

```cpp
#include <halide_onnx/abcurve.hpp>

abcurve::Session motor(abcurve::Model::Motor, abcurve::Backend::Cpu);   // throws abcurve::Error
abcurve::Buffers io(motor);                                             // storage sized from the model
// fill io.input(0), io.input(1), io.input(2): coarse [1,70,9], fine [1,54], dynamics [1,8]
motor.run(io);                                                          // io.output(0), io.output(1): encoded, coefficients

// Or use your own buffers, in model order:
motor.run({coarse, fine, dynamics}, {encoded, coefficients});
```

C:

```c
#include <halide_onnx/abcurve.h>

abcurve_session* hazard = NULL;
if (abcurve_open(ABCURVE_MODEL_HAZARD, ABCURVE_BACKEND_CPU, &hazard) != ABCURVE_OK) {
    fprintf(stderr, "abcurve: %s\n", abcurve_last_error());
    return 1;
}
float context[32] = {0}; /* your features */
float scores[2];
const float* inputs[] = {context};
float* outputs[] = {scores};
if (abcurve_run(hazard, inputs, 1, outputs, 1, NULL) != ABCURVE_OK) {
    fprintf(stderr, "abcurve: %s\n", abcurve_last_error());
}
abcurve_close(hazard);
```

Rules:

- Pass inputs and outputs in the model's order (see `docs/abcurve-models.md`). Each buffer holds exactly the tensor's
  `element_count` floats, row-major. Outputs must not overlap inputs.
- A run does not allocate. `abcurve::Buffers` or your own fixed arrays can be reused for every run.
- One session may be shared between threads; its runs are serialised. Do not close a session while a run is in
  flight.
- `ABCURVE_INVALID_ARGUMENT` (bad index, count or null buffer) leaves the session usable. `ABCURVE_ERROR` from a run
  closes it: later runs fail until you close it and open a new one. `abcurve_last_error()` describes the calling
  thread's most recent failure.
- At startup, compare `abcurve_abi_version()` with `ABCURVE_ABI_VERSION` to catch a header/DLL mismatch.
- On CUDA, the first run of a session captures a CUDA graph, so time it separately. Pass an `abcurve_timings*` to get
  upload, compute and download times. The last CUDA session to close releases the device.

## Models

| Model | Inputs (in order) | Outputs (in order) |
|---|---|---|
| hazard | `context` [1, 32] | `hazard` [1, 2] |
| brake | `context` [1, 32] | `duration` [1, 16], `coefficients` [1, 16, 5, 2], `frequency` [1, 16] |
| choice_split | `encoded` [1, 96], `unary_geometry` [1, 16, 16], `pairs` [1, 16, 20], `previous_valid` [1, 1] | `logits` [1, 16] |
| motor | `coarse` [1, 70, 9], `fine` [1, 54], `dynamics` [1, 8] | `encoded` [1, 96], `coefficients` [1, 16, 21, 2] |

motor's `encoded` output is choice_split's `encoded` input. `docs/abcurve-models.md` covers each tensor's meaning, value
range and layout, plus numerical accuracy: CPU outputs are bit-identical to ONNX Runtime 1.30's CPU execution provider
on AVX2/FMA CPUs.
