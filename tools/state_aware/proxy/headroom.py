"""Headroom test for a two-basis E (astra M5 next, experiment 1): per frame, directly optimise a full-resolution
mixture map w between JD4's bilateral residual (space 8) and a narrow one (space 4) to minimise halo CVaR at
matched detail_gain_s2, with drift, contour and orthogonal energy held non-inferior to JD4. No predictor:
if even per-frame-optimal maps cannot cut halo p99 by >= 10 %, the basis family is rejected.
Run: PYTHONPATH=. python -m proxy.headroom [frames] [target]"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as nd

import stages as S
from proxy import train as T
from proxy.cache import CACHE_DIR, load
from proxy.detail import GAMMA, WGT, jd4_excess, ray_scale
from proxy.formation import amplitude, formation, project
from proxy.losses import contour_s1_smooth, detail_do, drift, halo_cvar, pq_encode_torch

STEPS = 200


def narrow_basis(cache, code=1.0 / 255.0):
    v = cache["y"].clamp_min(0).pow(1.0 / GAMMA).double().cpu().numpy()
    base = S.bilateral_grid(v, 4, 0.04)
    ramp = S.smoothstep(code, 2.0 * code, np.abs(nd.gaussian_filter(v - base, 0.7)))
    return torch.from_numpy(base).float().cuda(), torch.from_numpy(ramp).float().cuda()


def halo_p99(q, cache):
    over = torch.maximum(torch.maximum(q - cache["env_max"], cache["env_min"] - q), torch.zeros_like(q))[cache["halo_zone"]]
    return torch.quantile(over.float(), 0.99) if over.numel() else torch.tensor(float("nan"))


def render_mix(cache, strength, w, base1, ramp1):
    B = cache["B"]
    xd, y = cache["xd"], cache["y"]
    excess0, cap0 = jd4_excess(cache, strength, cache["A0"], 1.0)
    v = y.clamp_min(0).pow(1.0 / GAMMA)
    d0, d1 = v - cache["base_v"], v - base1
    with torch.no_grad():
        p = v + cache["ramp"] * torch.minimum(excess0, cap0) * d0
        provisional = ray_scale(xd, y, p.clamp(0, 1).pow(GAMMA), 1.0)
        yp = (provisional * provisional.new_tensor(WGT)).sum(-1).clamp_min(0)
        m1, m5 = yp.mean(), yp.pow(5).mean()
        A_hat = float(torch.clamp((B - 203.0 * m1) / m5, 0.0, 497.0))
        total = 203.0 * float(m1) + A_hat * float(m5)
        k_hat = min(1.0, B / total) if total > 0 else 1.0
    excess, _ = jd4_excess(cache, strength, A_hat, k_hat)
    increment = w * cache["ramp"] * d0 + (1.0 - w) * ramp1 * d1
    ceiling_v = torch.where(cache["m"] > 0, (y.clamp_min(0) / cache["m"].clamp_min(1e-12)).pow(1.0 / GAMMA), torch.zeros_like(y))
    cap = torch.where(increment.abs() > 0, 0.8 * (ceiling_v - v).clamp_min(0) / increment.abs().clamp_min(1e-30), torch.full_like(y, 2.5))
    gain = torch.minimum(torch.minimum(excess, cap), torch.full_like(excess, 2.5))
    xe = ray_scale(xd, y, (v + gain * increment).clamp(0, 1).pow(GAMMA), 1.0)
    chw = xe.permute(2, 0, 1)
    nits = project(formation(chw, amplitude(chw, B)), B).permute(1, 2, 0)
    yo = (nits * nits.new_tensor(WGT)).sum(-1)
    return yo, 1023.0 * pq_encode_torch(yo)


def measure(cache, yo, q):
    d, o = detail_do(q, cache["q_f"], cache["texture"])
    return {"d": d, "o": o, "drift": drift(yo, cache["y_f"]), "cvar": halo_cvar(q, cache["env_max"], cache["env_min"], cache["halo_zone"]),
            "contour": contour_s1_smooth(q, cache["ref_spread_h"], cache["ref_spread_w"], cache["flat"]), "p99": halo_p99(q, cache)}


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    target = sys.argv[2] if len(sys.argv) > 2 else "1.3"
    RUN = T.RUN.parent / "pilot"
    table = json.loads((RUN / "calibration.json").read_text())
    index = [i for i in json.loads((CACHE_DIR / "index_train.json").read_text()) if target in table[i["name"]]]
    picked = [index[i] for i in np.linspace(0, len(index) - 1, frames).astype(int)]
    out = RUN.parent / "headroom"
    out.mkdir(parents=True, exist_ok=True)
    records = out / f"records_{target}.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines() if line.strip()] if records.exists() else []
    done = {r["name"] for r in rows}
    for item in [i for i in picked if i["name"] not in done]:
        cache = load(T.read(item["name"]))
        base1, ramp1 = narrow_basis(cache)
        strength = table[item["name"]][target]["strength"]
        with torch.no_grad():
            ref = measure(cache, *render_mix(cache, strength, torch.ones_like(cache["y"]), base1, ramp1))
        z = torch.full_like(cache["y"], 6.0, requires_grad=True)
        s = torch.tensor(0.0, device="cuda", requires_grad=True)
        optimiser = torch.optim.Adam([{"params": [z], "lr": 0.1}, {"params": [s], "lr": 0.005}])
        lam, best, best_state = 0.0, float(ref["cvar"]), (z.detach().clone(), 0.0)
        for step in range(STEPS):
            w = torch.sigmoid(z)
            got = measure(cache, *render_mix(cache, strength * torch.exp(s), w, base1, ramp1))
            error = (got["d"] - ref["d"]) / 0.01
            feasible = abs(float(error)) <= 0.2 and all(
                float(got[k]) <= float(ref[k]) + 0.02 * max(abs(float(ref[k])), 1e-3) for k in ("drift", "contour", "o"))
            if feasible and float(got["cvar"]) < best:
                best, best_state = float(got["cvar"]), (z.detach().clone(), float(s))
            loss = got["cvar"] / max(float(ref["cvar"]), 1.0) + 0.1 * lam * error + 0.05 * error ** 2
            for key in ("drift", "contour", "o"):
                loss = loss + 5.0 * F.relu((got[key] - ref[key]) / max(abs(float(ref[key])), 1e-3)) ** 2
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            with torch.no_grad():
                s.clamp_(-0.5, 0.5)
            lam += float(error)
        z_best, s_best = best_state
        with torch.no_grad():
            final = measure(cache, *render_mix(cache, strength * float(np.exp(s_best)), torch.sigmoid(z_best), base1, ramp1))
        row = {"name": item["name"], "title": item["title"], **{f"jd4_{k}": float(v) for k, v in ref.items()},
               **{f"mix_{k}": float(v) for k, v in final.items()}, "w_mean": float(torch.sigmoid(z_best).mean())}
        rows.append(row)
        with open(records, "a") as sink:
            sink.write(json.dumps(row) + "\n")
        print(item["name"], {k: round(row[f"mix_{k}"] - row[f"jd4_{k}"], 4) for k in ("d", "p99", "cvar", "drift", "contour", "o")},
              "rel p99 %.1f%%" % (100 * (row["mix_p99"] / max(row["jd4_p99"], 1e-9) - 1)), "w_mean %.3f" % row["w_mean"], flush=True)
    (out / f"records_{target}.json").write_text(json.dumps(rows, indent=1))
    rel = [r["mix_p99"] / r["jd4_p99"] - 1 for r in rows if r["jd4_p99"] > 0]
    print(f"median halo p99 change {100 * np.median(rel):.1f}%  mean {100 * np.mean(rel):.1f}%  over {len(rel)} frames")


if __name__ == "__main__":
    main()
