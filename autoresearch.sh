#!/usr/bin/env bash
set -euo pipefail

cd /g/halide-onnx

powershell.exe -NoProfile -Command "& { cmd /c 'call \"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat\" && cd /d G:\halide-onnx && cmake --build cmake-build-release --target halide_onnx_test_emitters halide_onnx_abcurve_benchmark --parallel 4'; if (\$LASTEXITCODE -ne 0) { exit \$LASTEXITCODE } }"

# The benchmark itself fails (non-zero exit) when any model's CPU and CUDA outputs differ by more than 1e-3.
OUT=$(timeout 300 cmake-build-release/bin/halide_onnx_bounded_run.exe -- cmake-build-release/bin/halide_onnx_abcurve_benchmark.exe)
echo "$OUT" | grep -E 'wall|max_abs_diff'

echo "$OUT" | awk '
/\| wall/ {
    model = $1; backend = $2; p50 = ""; mn = "";
    for (i = 1; i <= NF; i++) {
        if ($i ~ /^p50=/) { v = $i; sub(/^p50=/, "", v); p50 = (v != "") ? v : $(i + 1) }
        if ($i ~ /^min=/) { v = $i; sub(/^min=/, "", v); mn = (v != "") ? v : $(i + 1) }
    }
    printf "METRIC %s_%s_p50_us=%s\n", model, backend, p50
    if (model == "motor") printf "METRIC %s_%s_min_us=%s\n", model, backend, mn
    total += p50
}
END { printf "METRIC total_p50_us=%.2f\n", total }'
