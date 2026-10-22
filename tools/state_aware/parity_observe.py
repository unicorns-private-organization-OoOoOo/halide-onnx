"""SD1 parity wide: native sa_observe vs observe.py + rule decision agreement."""
import os
os.environ["SA_STREAM"] = ("C:/converter-project/halide-onnx-scene-director"
                           "/cmake-build-director/bin/Release/state_aware_stream.exe")
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
import json

import numpy as np

import render_ab as R
import observe as O
import stages as S

PROBE = "C:/converter-project/halide-onnx-scene-director/cmake-build-director/bin/Release/observe_probe.exe"
NAMES = ["edge_gain", "flat_x", "outside_709", "outside_p3", "apl_ratio", "above_600", "cll_full", "cll_half"]


def collect(source, start, seconds, every, order="D>J>F"):
    dec, h = R.decode_command(source, start, seconds)
    size = R.WIDTH * h * 6
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as t:
        subprocess.run(dec, stdout=t, stderr=subprocess.DEVNULL, check=True)
        rawp = t.name
    p = subprocess.Popen([R.STREAM, str(R.WIDTH), str(h), order, "1.6", "4", "1"], stdin=subprocess.PIPE,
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
        i = 0
        while True:
            r = f.read(size)
            if len(r) != size:
                break
            o = p.stdout.read(size)
            if len(o) != size:
                break
            if i % every == 0:
                pairs.append((r, o))
            i += 1
    th.join()
    p.wait()
    Path(rawp).unlink(missing_ok=True)
    return pairs, h


def main():
    inv = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    clips = json.loads(sys.argv[1])
    errs = {n: [] for n in NAMES}
    flips = {"edge": [0, 0], "o709": [0, 0]}
    nframes = 0
    for title, part, start in clips:
        source = next(s for s in inv["sources"] if s["title"] == title and part in Path(s["path"]).name)
        pairs, h = collect(source, start, 8.0, 4)
        for raw, out in pairs:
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
            pr = subprocess.run([PROBE, str(R.WIDTH), str(h), f32p, s32p, "20"], capture_output=True, text=True)
            Path(f32p).unlink(missing_ok=True)
            Path(s32p).unlink(missing_ok=True)
            nv = [float(v) for v in pr.stdout.strip().split()[:8]]
            refs = {"edge_gain": py["edge_gain"], "flat_x": -1.0, "outside_709": py["outside_709"],
                    "outside_p3": py["outside_p3"], "apl_ratio": py["apl_ratio"],
                    "above_600": py["above_600"], "cll_full": py["cll_sampled"], "cll_half": py["cll_sampled"]}
            for n, v, r in zip(NAMES, nv, [refs[k] for k in NAMES]):
                if not (np.isfinite(v) and np.isfinite(r)) or n == "flat_x":
                    continue
                if n in ("outside_709", "outside_p3", "above_600"):
                    errs[n].append(abs(v - r))
                elif abs(r) > 1e-9:
                    errs[n].append(abs(v - r) / abs(r))
            pe = np.isfinite(py["edge_gain"]) and py["edge_gain"] > 1.15
            ne = np.isfinite(nv[0]) and nv[0] > 1.15
            flips["edge"][0] += pe != ne
            flips["edge"][1] += 1
            po = np.isfinite(py["outside_709"]) and py["outside_709"] > 0.02
            no = np.isfinite(nv[2]) and nv[2] > 0.02
            flips["o709"][0] += po != no
            flips["o709"][1] += 1
            nframes += 1
    print("frames", nframes, flush=True)
    for n, v in errs.items():
        a = np.array(v, float)
        a = a[np.isfinite(a)]
        print(n, "n", len(a), "max", round(float(a.max()), 4) if len(a) else None,
              "p95", round(float(np.percentile(a, 95)), 4) if len(a) else None, flush=True)
    print("flips", flips, flush=True)


if __name__ == "__main__":
    main()
