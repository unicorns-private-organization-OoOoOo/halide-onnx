"""Native --controller chain vs NumPy reference: features, gain map and final E>F output."""
import subprocess
import sys

import numpy as np

import controller_ref as C
import metrics as M
import stages as S

EXE = "C:/converter-project/halide-onnx-lib/cmake-build-release/bin/state_aware_chain.exe"
BIN = "C:/converter-project/halide-onnx-lib/cmake-build-release/bin"
path, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dump = "G:/state-aware/native/ctl"
subprocess.run([EXE, "--input", path, "--width", str(w), "--height", str(h), "--order", "E>F", "--controller",
                "--output", dump + ".out", "--dump-control", dump], check=True, cwd=BIN)
timing = subprocess.run([EXE, "--input", path, "--width", str(w), "--height", str(h), "--order", "E>F", "--controller",
                         "--iterations", "20"], check=True, cwd=BIN, capture_output=True, text=True).stdout.strip()
x = np.fromfile(path, np.float32).reshape(3, h, w).astype(np.float64)
features = C.features(x, x)
native_features = np.fromfile(dump + ".features", np.float32).reshape(16, 68, 120)
relative = max(np.abs(features[k] - native_features[k]).max() / (np.abs(features[k]).max() + 1e-12) for k in range(11))
gain = C.upsample(C.forward("G:/state-aware/models/controller_fixed.npz", features), w, h)
native_gain = np.fromfile(dump + ".gain", np.float32).reshape(h, w)
x0 = x.transpose(1, 2, 0)
B = S.budget_limit(x0)
xe = S.detail_pre(x0, S.code_step(8), gain=gain)[0]
reference = S.budget_project(S.formation(xe, A=S.budget_amplitude(xe, B))[0], B)[0]
native = np.fromfile(dump + ".out", np.float32).reshape(3, h, w).transpose(1, 2, 0)
d = np.abs(M.pq_codes(native) - M.pq_codes(reference))
print(f"features max rel {relative:.2e}  gain max abs {np.abs(gain - native_gain).max():.2e}")
print(f"PQ mean {d.mean():.4f}  p99 {np.percentile(d, 99):.4f}  max {d.max():.3f}  frac>0.25 {(d > 0.25).mean():.2e}")
print(timing)
