"""Director rule 1: probe E_MULT (excess-gain multiplier) per clip, keep best measured amp."""
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

import render_ab as R
import observe as O
import stages as S

STREAM = os.environ.get("SA_STREAM", R.STREAM)


def render_window(source, start, seconds, order, emult):
    decode, height = R.decode_command(source, start, seconds)
    size = R.WIDTH * height * 6
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        subprocess.run(decode, stdout=tmp, stderr=subprocess.DEVNULL, check=True)
        raw_path = tmp.name
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        out_path = tmp.name
    p = subprocess.Popen([STREAM, str(R.WIDTH), str(height), order, "1.6", "4", str(emult)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def feed():
        with open(raw_path, "rb") as f:
            while chunk := f.read(1 << 20):
                try:
                    p.stdin.write(chunk)
                except BrokenPipeError:
                    return
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    with open(raw_path, "rb") as f, open(out_path, "wb") as o:
        while True:
            raw = f.read(size)
            if len(raw) != size:
                break
            out = p.stdout.read(size)
            if len(out) != size:
                break
            o.write(out)
    t.join()
    p.wait()
    Path(raw_path).unlink(missing_ok=True)
    return out_path, height


def observe_file(source, start, seconds, every, raw_frames, height, order, emult):
    out_path, _ = render_window(source, start, seconds, order, emult)
    size = R.WIDTH * height * 6
    rows = []
    with open(raw_frames, "rb") as f, open(out_path, "rb") as o:
        i = 0
        while True:
            raw, out = f.read(size), o.read(size)
            if len(raw) != size or len(out) != size:
                break
            if i % every == 0:
                g, b, r = np.frombuffer(raw, "<u2").reshape(3, height, R.WIDTH).astype(np.float64) / S.SWSCALE_FULL_SCALE
                ref = 203.0 * (np.stack([r, g, b], -1) ** 2.4) @ O.M709_2020.T
                g, b, r = np.frombuffer(out, "<u2").reshape(3, height, R.WIDTH) >> 6
                rows.append(O.observe(ref, np.stack([R.PQ_NITS[r], R.PQ_NITS[g], R.PQ_NITS[b]], -1)))
            i += 1
    Path(out_path).unlink(missing_ok=True)
    eg = np.array([r["edge_gain"] for r in rows], float)
    eg = eg[np.isfinite(eg)]
    med = float(np.median(eg)) if len(eg) else float("nan")
    fr = np.array([r["edge_frac"] for r in rows], float)
    frac = float(np.median(fr[np.isfinite(fr)])) if np.isfinite(fr).any() else float("nan")
    return med, frac, len(eg), rows


def direct(source, start, seconds=4.0, every=8, order="D>J>F"):
    decode, height = R.decode_command(source, start, seconds)
    size = R.WIDTH * height * 6
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        subprocess.run(decode, stdout=tmp, stderr=subprocess.DEVNULL, check=True)
        raw_frames = tmp.name
    mult, best = 1.0, None
    trace = []
    for probe in range(5):
        med, frac, n, rows = observe_file(source, start, seconds, every, raw_frames, height, order, mult)
        trace.append((mult, med, frac, n))
        print(f"probe {probe}: emult={mult:.3f} edge={med:.4f} frac={frac:.4f} n={n}", flush=True)
        if best is None or (np.isfinite(med) and med < best[1]):
            best = (mult, med, rows)
        if not np.isfinite(med) or med <= 1.15 or frac < 0.05 or probe == 4:
            break
        mult *= 0.8
    Path(raw_frames).unlink(missing_ok=True)
    log = Path("G:/state-aware/director") / f"{source['title']}_{start}_rule1.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({"trace": trace, "best": best[:2]}, indent=1))
    return best, trace


def main():
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    clips = json.loads(sys.argv[1])
    for title, name_part, start in clips:
        source = next(s for s in inventory["sources"] if s["title"] == title and name_part in Path(s["path"]).name)
        (mult, med, _), trace = direct(source, start)
        print(title, start, "best", json.dumps({"emult": round(mult, 4), "edge": round(med, 4), "trace": [[round(m, 4), round(a, 4), round(f, 4), n] for m, a, f, n in trace]}), flush=True)


if __name__ == "__main__":
    main()
