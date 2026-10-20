"""Native parity for the state-aware Halide chain (system Python, numpy+scipy)."""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_orders as R
import stages as S

FRAMES = Path("G:/state-aware/frames/manifest.json")
NATIVE = Path("G:/state-aware/native")
NATIVE.mkdir(parents=True, exist_ok=True)


def pick_frames(n):
    entries = [e for e in json.loads(FRAMES.read_text()) if e["split"] != "test"]
    titles = sorted({e["title"] for e in entries})
    per = max(1, (n + len(titles) - 1) // len(titles))
    picked = []
    for t in titles:
        group = sorted([e for e in entries if e["title"] == t], key=lambda e: e["frame"])
        step = max(1, len(group) // per)
        picked += group[::step][:per]
        if len(picked) >= n:
            break
    return picked[:n]


def reference(order, x0, code):
    if order == "F":
        f, info = S.formation(x0, A=S.budget_amplitude(x0, S.budget_limit(x0)))
        return S.budget_project(f, S.budget_limit(x0))[0]
    return R.run_order(order + "|common", x0, code, S.formation_amplitude(x0), {})


def stats(a, b):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64)).ravel()
    return float(d.mean()), float(np.quantile(d, 0.99)), float(d.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--orders", default="F,E>F,F>E")
    ap.add_argument("--exe", required=True)
    ap.add_argument("--iterations", type=int, default=20)
    args = ap.parse_args()
    orders = [o.strip() for o in args.orders.split(",") if o.strip()]

    entries = pick_frames(args.frames)
    for order in orders:
        diffs, pqdiffs, exet, pyt = [], [], 0.0, 0.0
        for e in entries:
            x0 = S.load_frame(e["path"])
            h, w = x0.shape[:2]
            planar = x0.transpose(2, 0, 1).astype(np.float32)
            inp = NATIVE / f"in_{e['title']}_{e['frame']}.f32"
            outp = NATIVE / f"out_{order.replace('>', '_')}_{e['title']}_{e['frame']}.f32"
            planar.tofile(inp)
            cmd = [args.exe, "--input", str(inp), "--width", str(w), "--height", str(h),
                   "--order", order, "--output", str(outp), "--iterations", str(args.iterations)]
            t0 = time.perf_counter()
            r = subprocess.run(cmd, capture_output=True, text=True)
            exet += time.perf_counter() - t0
            if r.returncode != 0:
                print(f"[{order}] exe failed on {e}: {r.stderr.strip()}")
                continue
            print(f"[{order}] {e['title']}:{e['frame']} exe: {r.stdout.strip()}")
            got = np.fromfile(outp, dtype=np.float32).reshape(3, h, w).transpose(1, 2, 0)
            t0 = time.perf_counter()
            ref = reference(order, x0, S.code_step(8))
            pyt += time.perf_counter() - t0
            m = stats(ref, got)
            q = stats(S.pq_encode(np.clip(ref, 0, None)) * 1023.0,
                      S.pq_encode(np.clip(got, 0, None)) * 1023.0)
            diffs.append(m)
            pqdiffs.append(q)
            print(f"[{order}] {e['title']}:{e['frame']} nits mean/p99/max={m} pqcode={q}")
        d = np.array(diffs)
        q = np.array(pqdiffs)
        print(f"== {order}: frames={len(diffs)} nits mean/p99/max={d.max(axis=0) if len(d) else d} "
              f"pqcode={q.max(axis=0) if len(q) else q} exe_s={exet:.2f} py_s={pyt:.2f}")


if __name__ == "__main__":
    main()
