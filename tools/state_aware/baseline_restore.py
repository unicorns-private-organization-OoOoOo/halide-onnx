"""R1 baseline (Kintsugi target): Python D(floor4)+J reference (= native per jd4_parity)
on degraded patches vs clean. Metrics in linear light: PSNR, banding, blockiness, detail."""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as nd

import joint_rule as J
import stages as S


def run_dj(patch16):
    x0 = np.clip(patch16.transpose(1, 2, 0).astype(np.float64) / S.SWSCALE_FULL_SCALE, 0, 1)
    code = 1.0 / 65280.0
    rule = J.Joint(x0, code, "floor4")
    xe, _ = rule.run(1.6, g_max=3.5)
    return (np.clip(xe, 0, 1) * 65280.0).astype("<u2").transpose(2, 0, 1)


def metrics(out, clean, deg):
    lin = lambda a: (np.clip(a.astype(np.float64) / 65280.0, 0, 1) ** 2.4)
    o, c, d = lin(out.transpose(1, 2, 0)), lin(clean.transpose(1, 2, 0)), lin(deg.transpose(1, 2, 0))
    psnr = lambda a, b: (10 * np.log10(1.0 / max(float(np.mean((a - b) ** 2)), 1e-12)))
    g = lambda a: a[1:, :, :] - a[:-1, :, :]
    eb = lambda a: float(np.sqrt(np.mean(g(a) ** 2)))
    rb = lambda a: float(np.abs(a[7::8] - a[6::8]).mean() / max(float(np.abs(g(a)).mean()), 1e-9))
    det = lambda a: float(np.sqrt(np.mean((a - nd.gaussian_filter(a, 1.0)) ** 2)))
    return {"psnr_out": round(psnr(o, c), 2), "psnr_deg": round(psnr(d, c), 2),
            "block_out": round(rb(o), 4), "block_deg": round(rb(d), 4), "block_clean": round(rb(c), 4),
            "det_out": round(det(o), 5), "det_deg": round(det(d), 5), "det_clean": round(det(c), 5)}


def main():
    base = Path("G:/state-aware/restore")
    ids = sorted((base / "degraded").glob("*.npy"))[: int(sys.argv[1]) if len(sys.argv) > 1 else 500]
    agg = {}
    for i, p in enumerate(ids):
        deg = np.load(p)
        clean = np.load(base / "clean" / p.name)
        out = run_dj(deg)
        m = metrics(out, clean, deg)
        for k, v in m.items():
            agg.setdefault(k, []).append(v)
        if i % 50 == 0:
            print(i, json.dumps(m), flush=True)
    print("N", len(agg.get("psnr_out", [])), flush=True)
    med = {k: float(np.median(v)) for k, v in agg.items()}
    for k, v in med.items():
        print(k, round(v, 4), flush=True)
    (base / "baseline.json").write_text(json.dumps(med, indent=1))


if __name__ == "__main__":
    main()
