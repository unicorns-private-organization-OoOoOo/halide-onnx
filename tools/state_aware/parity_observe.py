"""SD1 parity: native sa_observe vs observe.py on real frames."""
import os
os.environ["SA_STREAM"] = ("C:/converter-project/halide-onnx-scene-director"
                           "/cmake-build-director/bin/Release/state_aware_stream.exe")
import subprocess
import tempfile
import threading
from pathlib import Path
import json

import numpy as np

import render_ab as R
import observe as O
import stages as S

PROBE = "C:/converter-project/halide-onnx-scene-director/cmake-build-director/bin/Release/observe_probe.exe"

inv = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
src = next(s for s in inv["sources"] if s["title"] == "alien_romulus" and "ROMULUS" in Path(s["path"]).name)
dec, h = R.decode_command(src, 29, 2.0)
size = R.WIDTH * h * 6
with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as t:
    subprocess.run(dec, stdout=t, stderr=subprocess.DEVNULL, check=True)
    rawp = t.name
print("decoded", Path(rawp).stat().st_size, flush=True)

p = subprocess.Popen([R.STREAM, str(R.WIDTH), str(h), "D>J>F", "1.6", "4", "1"], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

def feed():
    with open(rawp, "rb") as f:
        while c := f.read(1 << 20):
            try:
                p.stdin.write(c)
            except BrokenPipeError:
                return
    try:
        p.stdin.close()
    except BrokenPipeError:
        pass

th = threading.Thread(target=feed, daemon=True)
th.start()
pairs = []
with open(rawp, "rb") as f:
    while True:
        r = f.read(size)
        if len(r) != size:
            break
        o = p.stdout.read(size)
        if len(o) != size:
            break
        if len(pairs) < 4:
            pairs.append((r, o))
th.join()
p.wait()
Path(rawp).unlink(missing_ok=True)
print("streamed", len(pairs), "kept", flush=True)

for k, (raw, out) in enumerate(pairs):
    g0, b0, r0 = np.frombuffer(raw, "<u2").reshape(3, h, R.WIDTH).astype(np.float32) / S.SWSCALE_FULL_SCALE
    sdr01 = np.clip(np.stack([r0, g0, b0], -1), 0, 1)
    ref = 203.0 * (sdr01 ** 2.4) @ O.M709_2020F.T
    g1, b1, r1 = np.frombuffer(out, "<u2").reshape(3, h, R.WIDTH) >> 6
    oc = np.stack([R.PQ_NITS[r1], R.PQ_NITS[g1], R.PQ_NITS[b1]], -1).astype(np.float32)
    py = O.observe(ref.astype(np.float32), oc)
    with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as tf, tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as ts:
        f32p, s32p = tf.name, ts.name
    oc.astype(np.float32).tofile(f32p)
    sdr01.astype(np.float32).tofile(s32p)
    pr = subprocess.run([PROBE, str(R.WIDTH), str(h), f32p, s32p, "50"], capture_output=True, text=True)
    Path(f32p).unlink(missing_ok=True)
    Path(s32p).unlink(missing_ok=True)
    print("frame", k, "py", {kk: round(float(py[kk]), 4) for kk in
          ["edge_gain", "flat_gain", "outside_709", "outside_p3", "apl_ratio", "above_600"]},
          "cll", round(float(py["cll_sampled"]), 1), flush=True)
    print("frame", k, "native:", pr.stdout.strip(), ("ERR " + pr.stderr.strip()[-200:] if pr.returncode else ""), flush=True)
