# GPU-resident NVDEC → Halide → NVENC path

## Delivered

`state_aware_gpu.exe` reads a video file and writes an HDR10 Matroska file:

`NVDEC CUDA NV12/P010 surface → Lanczos/crop + BT.709 linearisation → D>J>F → common projection → PQ P010 CUDA surface → hevc_nvenc`.

The same FFmpeg-created CUDA context and stream are used by Halide and NVENC.
Decoded/output planes are borrowed with `halide_cuda_wrap_device_ptr`; their
actual pitches are retained and they are detached, never freed by Halide.
NVDEC direct-surface mode avoids its default device-to-device output copy.
Input frames remain referenced until processing is synchronised; output frames
come from a CUDA/P010 hardware-frame pool retained by the encoder.

No uncompressed frame visits the CPU in the production path. Across the 18
production timing renders (2,592 frames), the application's frame-transfer
counter stayed at **zero**. This is a code-path counter, not a driver-level DMA
trace. The only result readback is two floats (8 bytes) once at EOF for final
MaxCLL/MaxFALL. Initial statistics and immutable resampling tables are uploaded
once. Per-frame CUDA stream synchronisation waits for completion without
transferring frame data.

Compressed input/output packets still pass through the CPU. Encoded packets
are spooled to a local temporary file, then muxed after the final GPU light
statistics are known. This is one rendering pass, not a second decode/render.
The compressed spool permits measured, clip-wide HDR10 metadata without a
per-frame statistics readback. No host-copy fallback is used for unsupported
hardware input formats.

## Build and run

Windows x64 MSVC, Halide 21.0.0, the pinned BtbN FFmpeg
`n8.1.3-9-g29e619e767-20260930`, GTX 1650 SUPER (4 GiB), driver 591.44.
CUDA driver API headers are needed at build time; no cudart or CUDA SDK library
is linked. Runtime libraries remain FFmpeg libav* and Halide, plus the system
NVIDIA driver loaded through `nvcuda.dll`.

From the scene-director worktree in a developer command prompt:

```text
cmake -S . -B cmake-build-director -DHALIDE_ONNX_BUILD_GPU_STREAM=ON
cmake --build cmake-build-director --config Release --target state_aware_gpu --parallel 1
```

`HALIDE_ONNX_CUDA_INCLUDE_DIR` can be set explicitly if `CUDA_PATH/include` is
not discoverable. The GPU target is opt-in; existing targets do not acquire a
CUDA SDK-header requirement when it is disabled.

```text
cmake-build-director\bin\Release\state_aware_gpu.exe --input "G:\trailers\Barbie\BARBIE (2023) - Full Trailer [4K Ultra HD].mkv" --output "G:\state-aware\director\gpu-resident\barbie.mkv" --order "D>J>F" --start 44.5552 --seconds 8 --width 1920 --crop 3840:1920:0:0
```

The default order is `D>J>F`; D/E/J/F stage tokens and the existing gain,
deband-floor, E_MULT, look and amplitude-request arguments are available.
`--crop` is `W:H:X:Y`; crop dimensions/offsets and output dimensions must be
even. Output height preserves aspect using the same ties-to-even rounding as
`render_ab.geometry`. Start/duration are container-relative; the first retained
video PTS is normalised to zero. This executable currently emits video only,
like `render_ab`.

Supported decoded surfaces are NV12 (8-bit 4:2:0) and P010 (10-bit 4:2:0).
The tested path is SDR BT.709, limited range, progressive video. HDR/BT.2020
inputs and other decoded formats are rejected rather than silently downloaded.
There is no CPU decoder fallback. Full-range input handling exists but was not
part of the parity measurements below.

`--dump-pq PATH` and `--dump-p010 PATH` are **diagnostic-only readback modes**.
They are off in all performance renders. Each requested frame download is
included in `frame_host_transfers`; neither option is a production prerequisite.

## Conversion details and parity

Input Lanczos3 coefficients are computed once, with widened support for
antialiased downsampling. Horizontal and vertical weights use swscale's
14-/12-bit coefficient lattices. Filtering, range conversion, per-channel
2.4 gamma and the existing BT.709→BT.2020 matrix run on the GPU.

Two pinned-reference conventions mattered:

- The legacy FFmpeg scale filter uses centred chroma when its chroma-location
  option is unspecified, even when the decoded frame says left. Matching that
  convention removed the initial colour-edge residuals. The native plan uses
  `(128,128)` in 1/256-luma-pixel units, deliberately matching the reference.
- The pinned gbrp16le conversion convention uses 65280, not 65535, as the RGB
  scale. Synthetic neutral/colour probes established this for the output
  conversion too. PQ P010 conversion uses the same scale, BT.2020nc matrix,
  limited-range codes and the default bicubic 2:1 chroma filter.

Relevant upstream implementation: [FFmpeg scale filter](https://github.com/FFmpeg/FFmpeg/blob/release/8.1/libavfilter/vf_scale.c)
and [swscale filter construction](https://github.com/FFmpeg/FFmpeg/blob/release/8.1/libswscale/utils.c).
Observed level probes are in `conversion-levels.json` under the evidence root.

Parity uses the exact same selected source frames, crop and output geometry.
The CPU reference uses `render_ab.decode_command` plus the current
`state_aware_stream`; native diagnostic PQ is compared **before lossy HEVC**.
The reference decode takes an explicit frame count: FFmpeg's `-t` at a
non-frame-aligned start can otherwise differ by one frame through output
clock rounding. Counts must match; the harness never silently truncates one
side. For Barbie at 44.5552 s, native first PTS was 44.586 s; FFmpeg's software
seek reported 0.031 s relative to its 44.555 s seek, the same source frame.

72 frames were compared: 12 frames for each of F and D>J>F on three cases.
Errors below are in 10-bit ST2084 RGB codes.

| Source / geometry | Order | Mean absolute error | p99.9 | Maximum |
|---|---|---:|---:|---:|
| Barbie Full Trailer, P010, 1920×960 | F | 0.00428 | 1 | 1 |
| Same | D>J>F | 0.00563 | 1 | 1 |
| Nocturne, NV12, 1920×872 | F | 0.00552 | 1 | 1 |
| Same | D>J>F | 0.00657 | 1 | 3 |
| Barbie, crop 3840×1602 at (0,100), 1920×800 | F | 0.00860 | 1 | 3 |
| Same | D>J>F | 0.01024 | 1 | 3 |

The cropped case also exercises a nonzero crop offset and the height-rounding
tie (800 rather than 802). These results are close numerical parity, **not
bit-identity**.

A second diagnostic compares the GPU's raw P010 output with swscale converting
the *same native PQ RGB input*. Across all six cases, mean absolute P010 sample
error was **0.01147–0.01315**, p99.9 **1**, maximum **1** code. Input conversion
and output packing are therefore measured separately from encoder behaviour.

Separately encoded lossy outputs are not pixel-identical: decoded RGB PQ mean
absolute differences were **1.96–3.69** codes, p99.9 **13.89–27.50**, maximum
**81.64**, across the six end-to-end cases. These are reported rather than
conflated with transform parity. As a codec-path isolation test, encoding
identical, explicitly BT.2020nc/PQ-tagged P010 through the native CUDA path and
FFmpeg's host-input NVENC path produced **zero decoded P010 difference** over
12 frames. An earlier untagged-raw-P010 isolation attempt caused FFmpeg to add
a YUV matrix conversion; it is marked invalid and excluded.

## HDR10 and residency checks

All parity and production outputs passed pinned ffprobe checks for HEVC Main
10, yuv420p10le, PQ (`smpte2084`), BT.2020 primaries, BT.2020nc and limited range.
`hevc_metadata` rewrites the SPS VUI. Mastering-display SEI (1000/0.0001 nits,
BT.2020/D65) and final measured content-light SEI are inserted before IRAP
slices; matching container side data is attached before the Matroska header.
The first and every reported key frame were checked for both SEIs.

Frame counts, frame rate, duration and zero first PTS were checked. Packet
counts must equal processed frame counts before success is reported. MaxCLL is
max channel light; MaxFALL is the maximum frame-mean of max channel light,
matching `render_ab`'s existing measurement definition after quantised PQ.

Observed input pitches include 4096 bytes for NV12 and 7680 bytes for P010;
output P010 uses 4096-byte pitches at width 1920. Those non-tight pitches are
wrapped directly. CUDA context identity is checked on decoded frame ownership.

## Steady-state timing at 1920

Same two-point method as the stream result: `(T8s − T4s)/(192 − 96)`.
Three serial repeats per case, no simultaneous G: reads or GPU jobs. Native
pipeline time includes NVDEC, GPU processing, P010 conversion, NVENC drain,
compressed spooling, GPU completion and the final 8-byte statistics readback.
Final compressed remux and process startup/teardown are also measured separately.

| Case | GPU pipeline median ms/frame (range) | GPU fps | Stream median ms/frame (range) | Median process-wall slope ms/frame |
|---|---:|---:|---:|---:|
| Barbie P010, 1920×960 | **19.71** (19.36–19.99) | **50.73** | 33.19 (24.76–35.56) | 19.45 |
| Nocturne NV12, 1920×872 | **20.52** (20.46–21.28) | **48.72** | 49.86 (47.38–52.28) | 21.12 |
| Barbie crop, 1920×800 | **17.81** (15.93–18.27) | **56.14** | 40.09 (32.96–51.45) | 17.26 |

Against the requested historical 30 ms stream baseline, the normal Barbie
resident pipeline has about **34% lower time per frame**. Against the
matched repeated stream measurements here, the median speedups are **1.68×,
2.43× and 2.25×** respectively. The stream comparator is timed between already
decoded gbrp16le files and excludes decode and final NVENC; the GPU number
includes both. Host/file I/O makes the stream slopes noisier. Process-wall and
pipeline slopes are independent two-point estimates, so small differences in
their ordering are timing noise, not negative remux time.

No production frame was forced through host memory. This does not yet sustain
60 fps on the full-height cases; no faster-runtime claim or new SD-net/API is
made here. JD4 stages and their settings were not changed by this transport work.

## Reproduction and artifacts

```text
python -B tools/state_aware/gpu_resident_check.py all --repeats 3 --output G:/state-aware/director/gpu-resident/final
```

Evidence root: `G:/state-aware/director/gpu-resident/`.

- `final/parity.json`: pre-encode PQ, raw P010 and decoded HEVC comparisons, commands and ffprobe observations.
- `final/benchmark.json`: all 18 production timing renders and matched stream runs.
- `final/summary.json`, `final/provenance.json`: aggregates and executable SHA-256 values.
- `final/nvenc-identical-p010-tagged.json`: valid identical-input encoder-path check.
- `final/*_parity.mkv` and `final/*s_r*.mkv`: rendered HDR10 outputs.

Implementation: `state_aware/gpu_main.cpp`, `gpu_color.h/.cpp`,
`generators/sa_gpu_io.cpp`, opt-in CMake target and the evidence harness.
Calibration set 2 was completed before these GPU runs; no relabelling or model
training occurred.
