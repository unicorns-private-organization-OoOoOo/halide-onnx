"""Director observer v0: measure the formed HDR output of a clip against its SDR reference (203 nit x source)."""
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as nd

import render_ab as R
import stages as S

M709_2020 = np.array([[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]])
M2020_XYZ = np.array([[0.6370, 0.1446, 0.1689], [0.2627, 0.6780, 0.0593], [0.0, 0.0281, 1.0610]])
M709_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
MP3_XYZ = np.array([[0.4866, 0.2657, 0.1982], [0.2290, 0.6917, 0.0793], [0.0, 0.0451, 1.0439]])
TO_709 = np.linalg.solve(M709_XYZ, M2020_XYZ)
TO_P3 = np.linalg.solve(MP3_XYZ, M2020_XYZ)
Y2020 = np.array([0.2627002, 0.6779981, 0.0593017])


def pq_encode(nits):
    y = np.clip(nits / 10000.0, 0.0, 1.0) ** 0.1593017578125
    return ((0.8359375 + 18.8515625 * y) / (1 + 18.6875 * y)) ** 78.84375 * 1023.0


def frames(command, height, stdin=None):
    size = R.WIDTH * height * 6
    process = subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    while len(chunk := process.stdout.read(size)) == size:
        g, b, r = np.frombuffer(chunk, "<u2").reshape(3, height, R.WIDTH)
        yield chunk, np.stack([r, g, b], -1)
    process.wait()


def shadow_noise(code, mask):
    high = code - nd.gaussian_filter(code, 1.0)
    return float(np.sqrt(np.mean(high[mask] ** 2))) if mask.sum() > 2000 else np.nan


def observe(ref_nits, out_nits):
    y_ref, y_out = ref_nits @ Y2020, out_nits @ Y2020
    ref_code, out_code = pq_encode(y_ref), pq_encode(y_out)
    flat = nd.maximum_filter(ref_code, 9) - nd.minimum_filter(ref_code, 9) < 12
    shadow = (nd.uniform_filter(y_ref, 9) < 5.0) & flat
    lit = y_out > 0.05
    w709, wp3 = out_nits @ TO_709.T, out_nits @ TO_P3.T
    tol = -1e-3 * y_out[..., None]
    out709 = (w709 < tol).any(-1) & lit
    outp3 = (wp3 < tol).any(-1) & lit
    n_ref, n_out = shadow_noise(ref_code, shadow), shadow_noise(out_code, shadow)
    area = float(shadow.mean())
    amp = n_out / max(n_ref, 0.4) if n_ref > 0 and area >= 0.01 else np.nan
    return {"cll_sampled": float(out_nits.max()), "fall_sampled": float(out_nits.max(-1).mean()),
            "apl_ratio": float(y_out.mean() / max(y_ref.mean(), 0.5)),
            "above_600": float((y_out > 600).mean()),
            "outside_709": float(out709.mean()), "outside_p3": float(outp3.mean()),
            "shadow_area": area, "shadow_noise_ref": n_ref, "shadow_noise_out": n_out,
            "shadow_noise_amp": amp}


def run(source, start, order, seconds, every):
    import tempfile
    decode, height = R.decode_command(source, start, seconds)
    size = R.WIDTH * height * 6
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        subprocess.run(decode, stdout=tmp, stderr=subprocess.DEVNULL, check=True)
        tmp_path = tmp.name
    p2 = subprocess.Popen([R.STREAM, str(R.WIDTH), str(height), order, "1.6", "4"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def feed():
        with open(tmp_path, "rb") as f:
            while chunk := f.read(1 << 20):
                try:
                    p2.stdin.write(chunk)
                except BrokenPipeError:
                    return
        try:
            p2.stdin.close()
        except BrokenPipeError:
            pass

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    rows, cost, i = [], 0.0, 0
    with open(tmp_path, "rb") as f:
        while True:
            raw = f.read(size)
            if len(raw) != size:
                break
            out = p2.stdout.read(size)
            if len(out) != size:
                break
            if i % every == 0:
                t = time.perf_counter()
                g, b, r = np.frombuffer(raw, "<u2").reshape(3, height, R.WIDTH).astype(np.float64) / S.SWSCALE_FULL_SCALE
                ref = 203.0 * (np.stack([r, g, b], -1) ** 2.4) @ M709_2020.T
                g, b, r = np.frombuffer(out, "<u2").reshape(3, height, R.WIDTH) >> 6
                rows.append(observe(ref, np.stack([R.PQ_NITS[r], R.PQ_NITS[g], R.PQ_NITS[b]], -1)))
                cost += time.perf_counter() - t
            i += 1
    feeder.join()
    p2.wait()
    Path(tmp_path).unlink(missing_ok=True)
    summary = {k: float(np.nanmedian([row[k] for row in rows])) for k in rows[0]}
    amps = np.array([r["shadow_noise_amp"] for r in rows], float)
    amps = amps[np.isfinite(amps)]
    summary["amp_p10"], summary["amp_p50"], summary["amp_p90"] = [float(np.percentile(amps, q)) for q in (10, 50, 90)] if len(amps) else (np.nan, np.nan, np.nan)
    summary["amp_n"] = len(amps)
    summary["cll_sampled"], summary["fall_sampled"] = max(r["cll_sampled"] for r in rows), max(r["fall_sampled"] for r in rows)
    summary["ms_per_frame"] = 1000 * cost / len(rows)
    log = Path("G:/state-aware/director") / f"{source['title']}_{start}_{order.replace('>', '_')}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("\n".join(json.dumps({k: round(float(v), 4) for k, v in r.items()}) for r in rows) + "\n")
    return summary

def main():
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    clips = json.loads(sys.argv[1])
    for title, name_part, start in clips:
        source = next(s for s in inventory["sources"] if s["title"] == title and name_part in Path(s["path"]).name)
        for variant, order in R.VARIANTS.items():
            print(title, start, variant, json.dumps({k: round(v, 4) for k, v in run(source, start, order, 4.0, 8).items()}), flush=True)


if __name__ == "__main__":
    main()
