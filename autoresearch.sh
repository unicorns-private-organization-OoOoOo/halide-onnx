#!/usr/bin/env bash
set -euo pipefail

cd /g/halide-onnx

powershell.exe -NoProfile -Command "& { cmd /c 'call \"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat\" && cd /d G:\halide-onnx && cmake --build cmake-build-release --target halide_onnx_test_emitters halide_onnx_abcurve_benchmark --parallel 4'; if (\$LASTEXITCODE -ne 0) { exit \$LASTEXITCODE } }"
OUT=$(cmake-build-release/bin/halide_onnx_bounded_run.exe -- cmake-build-release/bin/halide_onnx_abcurve_benchmark.exe)
echo "$OUT"

MOTOR_CUDA_P50=$(echo "$OUT" | awk '/motor[[:space:]]+cuda/ { for(i=1;i<=NF;i++) if($i ~ /^p50=/) { sub(/^p50=/,"",$i); if ($i != "") print $i; else print $(i+1) } }')
MOTOR_CUDA_MIN=$(echo "$OUT" | awk '/motor[[:space:]]+cuda/ { for(i=1;i<=NF;i++) if($i ~ /^min=/) { sub(/^min=/,"",$i); if ($i != "") print $i; else print $(i+1) } }')
MOTOR_CPU_P50=$(echo "$OUT" | awk '/motor[[:space:]]+cpu/ { for(i=1;i<=NF;i++) if($i ~ /^p50=/) { sub(/^p50=/,"",$i); if ($i != "") print $i; else print $(i+1) } }')
MOTOR_CPU_MIN=$(echo "$OUT" | awk '/motor[[:space:]]+cpu/ { for(i=1;i<=NF;i++) if($i ~ /^min=/) { sub(/^min=/,"",$i); if ($i != "") print $i; else print $(i+1) } }')

echo "METRIC motor_cuda_p50_us=${MOTOR_CUDA_P50}"
echo "METRIC motor_cuda_min_us=${MOTOR_CUDA_MIN}"
echo "METRIC motor_cpu_p50_us=${MOTOR_CPU_P50}"
echo "METRIC motor_cpu_min_us=${MOTOR_CPU_MIN}"
