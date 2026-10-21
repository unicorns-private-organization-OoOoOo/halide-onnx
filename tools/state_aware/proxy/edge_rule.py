"""Analytic edge rule for the two-basis E: w = 1 - alpha * smoothstep(lo, hi, |Sobel v| / 8), i.e. the narrow
residual takes over on strong edges. For each rule the JD4 strength is rescaled by bisection so detail_gain_s2
matches JD4 within 0.002; halo and the other metrics are then compared with JD4 and with the per-frame oracle
(records_1.3.jsonl / .json from proxy.headroom). Run: PYTHONPATH=. python -m proxy.edge_rule"""
import json

import numpy as np
import torch
import torch.nn.functional as F

from proxy import train as T
from proxy.cache import CACHE_DIR, load
from proxy.detail import GAMMA
from proxy.headroom import measure, narrow_basis, render_mix

CODE = 1.0 / 255.0
RULES = [(a, lo, hi) for a in (0.5, 1.0) for lo, hi in ((4, 12), (8, 24), (16, 48))]


def edge_map(cache):
    v = cache["y"].clamp_min(0).pow(1.0 / GAMMA)[None, None]
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=v.device, dtype=v.dtype).view(1, 1, 3, 3)
    p = F.pad(v, (1, 1, 1, 1), mode="replicate")
    gx, gy = F.conv2d(p, kx), F.conv2d(p, kx.transpose(2, 3))
    return (torch.sqrt(gx * gx + gy * gy) / 8.0)[0, 0]


def smoothstep(e0, e1, t):
    u = ((t - e0) / (e1 - e0)).clamp(0, 1)
    return u * u * (3 - 2 * u)


@torch.no_grad()
def matched(cache, strength, w, base1, ramp1, target):
    low, high = -0.5, 0.5
    for _ in range(14):
        mid = 0.5 * (low + high)
        got = measure(cache, *render_mix(cache, strength * float(np.exp(mid)), w, base1, ramp1))
        if float(got["d"]) < target:
            low = mid
        else:
            high = mid
    return measure(cache, *render_mix(cache, strength * float(np.exp(0.5 * (low + high))), w, base1, ramp1))


def main():
    run = T.RUN.parent / "pilot"
    table = json.loads((run / "calibration.json").read_text())
    oracle_rows = json.loads((run.parent / "headroom" / "records_1.3.json").read_text())
    oracle = {r["name"]: r for r in oracle_rows}
    names = list(oracle)
    results = {rule: [] for rule in RULES}
    for name in names:
        cache = load(T.read(name))
        base1, ramp1 = narrow_basis(cache)
        strength = table[name]["1.3"]["strength"]
        with torch.no_grad():
            ref = measure(cache, *render_mix(cache, strength, torch.ones_like(cache["y"]), base1, ramp1))
        edges = edge_map(cache)
        for rule in RULES:
            alpha, lo, hi = rule
            w = 1.0 - alpha * smoothstep(lo * CODE, hi * CODE, edges)
            got = matched(cache, strength, w, base1, ramp1, float(ref["d"]))
            results[rule].append({k: float(got[k]) - float(ref[k]) for k in ("d", "p99", "cvar", "drift", "contour", "o")}
                                 | {"rel_p99": float(got["p99"]) / max(float(ref["p99"]), 1e-9) - 1, "name": name})
        print(name, {f"{r}": round(results[r][-1]["rel_p99"] * 100, 1) for r in RULES}, flush=True)
    oracle_rel = [oracle[n]["mix_p99"] / max(oracle[n]["jd4_p99"], 1e-9) - 1 for n in names]
    lines = ["# Edge rule vs per-frame oracle (two-basis E, detail 1.3, 22 train frames)", "",
             f"Oracle: median halo p99 {100 * np.median(oracle_rel):+.1f} %", "",
             "| alpha | edge lo–hi (8-bit codes) | median Δp99 | frames improved | max |d err| | Δdrift mean | Δcontour mean | Δo mean |",
             "|---|---|---|---|---|---|---|---|"]
    for rule, rows in results.items():
        rel = [r["rel_p99"] for r in rows]
        lines.append(f"| {rule[0]} | {rule[1]}–{rule[2]} | {100 * np.median(rel):+.1f} % | {sum(x < 0 for x in rel)}/{len(rel)} | "
                     f"{max(abs(r['d']) for r in rows):.4f} | {np.mean([r['drift'] for r in rows]):+.4f} | "
                     f"{np.mean([r['contour'] for r in rows]):+.3f} | {np.mean([r['o'] for r in rows]):+.5f} |")
    text = "\n".join(lines) + "\n"
    (run.parent / "headroom" / "edge_rule.md").write_text(text, encoding="utf-8")
    (run.parent / "headroom" / "edge_rule.json").write_text(json.dumps({str(k): v for k, v in results.items()}, indent=1))
    print(text)


if __name__ == "__main__":
    main()
