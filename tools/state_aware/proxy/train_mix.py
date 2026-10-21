"""Learned full-resolution mixture w(x) between JD4's bilateral residual and the narrow residual (two-basis E).

Features per pixel: v, |Sobel v|, both detail residuals d0 and d1, both ramps. A 3-layer 3x3 CNN (16 channels)
predicts w = sigmoid(.) at full resolution, initialised at w = sigmoid(6) as in the oracle. Training target is
detail 1.3 at each frame's calibrated JD4 strength. The loss is halo CVaR relative to JD4, an augmented-Lagrangian
detail equality, and non-inferiority hinges on drift, contour and orthogonal energy. Validation re-bisects the
strength per frame to match detail exactly (proxy.edge_rule.matched) and reports halo p99 against JD4 and the
oracle. Run: PYTHONPATH=. python -m proxy.train_mix RUN"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from proxy import train as T
from proxy.cache import CACHE_DIR, load
from proxy.detail import GAMMA
from proxy.edge_rule import edge_map, matched
from proxy.headroom import measure, narrow_basis, render_mix

TARGET = "1.3"
RUN = Path("G:/state-aware/m5/runs") / (sys.argv[1] if len(sys.argv) > 1 else "mix")
EPOCHS, ACCUMULATE = 15, 4
SIDECAR = CACHE_DIR / "narrow"


def narrow(name, cache):
    path = SIDECAR / f"{name}.pt"
    for attempt in range(6):
        try:
            if path.exists():
                b, r = torch.load(path)
                return b.cuda().float(), r.cuda().float()
            b, r = narrow_basis(cache)
            SIDECAR.mkdir(parents=True, exist_ok=True)
            torch.save((b.half().cpu(), r.half().cpu()), path)
            return b, r
        except (OSError, RuntimeError):
            if attempt == 5:
                raise
            time.sleep(30)


def features(cache, base1, ramp1):
    v = cache["y"].clamp_min(0).pow(1.0 / GAMMA)
    planes = [v, edge_map(cache) * 20.0, (v - cache["base_v"]) * 50.0, (v - base1) * 50.0, cache["ramp"], ramp1]
    return torch.stack(planes)[None]


class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(6, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 16, 3, padding=1)
        self.c3 = nn.Conv2d(16, 1, 3, padding=1)
        nn.init.zeros_(self.c3.weight)
        nn.init.constant_(self.c3.bias, 6.0)

    def forward(self, x):
        return torch.sigmoid(self.c3(F.relu(self.c2(F.relu(self.c1(x))))))[0, 0]


def loss_terms(cache, ref, got):
    error = (got["d"] - ref["d"]) / 0.01
    loss = got["cvar"] / max(float(ref["cvar"]), 1.0)
    for key in ("drift", "contour", "o"):
        loss = loss + 5.0 * F.relu((got[key] - ref[key]) / max(abs(float(ref[key])), 1e-3)) ** 2
    return loss, error


@torch.no_grad()
def evaluate(model, index, table, oracle=None):
    rows = []
    for item in index:
        name = item["name"]
        if TARGET not in table[name]:
            continue
        cache = load(T.read(name))
        base1, ramp1 = narrow(name, cache)
        strength = table[name][TARGET]["strength"]
        ref = measure(cache, *render_mix(cache, strength, torch.ones_like(cache["y"]), base1, ramp1))
        w = model(features(cache, base1, ramp1))
        got = matched(cache, strength, w, base1, ramp1, float(ref["d"]))
        rows.append({"name": name, "title": item["title"], "d_err": float(got["d"] - ref["d"]),
                     "rel_p99": float(got["p99"]) / max(float(ref["p99"]), 1e-9) - 1,
                     **{f"d_{k}": float(got[k] - ref[k]) for k in ("cvar", "drift", "contour", "o")}, "w_mean": float(w.mean())})
    good = [r for r in rows if abs(r["d_err"]) <= 0.002 and np.isfinite(r["rel_p99"]) and np.isfinite(r["d_err"])]
    rel = [r["rel_p99"] for r in good]
    return rows, {"matched": len(good), "frames": len(rows), "median_rel_p99": float(np.median(rel)) if rel else float("nan"),
                  "improved": int(sum(x < 0 for x in rel)),
                  **{f"mean_d_{k}": float(np.mean([r[f"d_{k}"] for r in good])) if good else float("nan") for k in ("drift", "contour", "o")}}


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    table = json.loads((T.RUN.parent / "pilot" / "calibration.json").read_text())
    train_index = [i for i in json.loads((CACHE_DIR / "index_train.json").read_text()) if TARGET in table[i["name"]]]
    val_index = json.loads((CACHE_DIR / "index_validation.json").read_text())
    model = Mixer().cuda()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    lam = {i["name"]: 0.0 for i in train_index}
    log_strength = {i["name"]: torch.zeros((), device="cuda", requires_grad=True) for i in train_index}
    nuisance = torch.optim.Adam(list(log_strength.values()), lr=0.005)
    refs = {}
    log = open(RUN / "log.jsonl", "a")
    _, summary = evaluate(model, val_index, table)
    print("epoch 0", summary, flush=True)
    log.write(json.dumps({"epoch": 0, "validation": summary}) + "\n")
    rng = np.random.default_rng(0)
    for epoch in range(1, EPOCHS + 1):
        started, errors = time.time(), []
        optimiser.zero_grad()
        for step, k in enumerate(rng.permutation(len(train_index)), 1):
            item = train_index[k]
            name = item["name"]
            cache = load(T.read(name))
            base1, ramp1 = narrow(name, cache)
            strength = table[name][TARGET]["strength"]
            if name not in refs:
                with torch.no_grad():
                    refs[name] = {k2: float(v) for k2, v in measure(cache, *render_mix(cache, strength, torch.ones_like(cache["y"]), base1, ramp1)).items()}
            ref = refs[name]
            w = model(features(cache, base1, ramp1))
            got = measure(cache, *render_mix(cache, strength * torch.exp(log_strength[name]), w, base1, ramp1))
            got = {k2: torch.nan_to_num(v, nan=0.0) if k2 != "d" else v for k2, v in got.items()}
            ref_safe = {k2: (0.0 if not np.isfinite(v) else v) for k2, v in ref.items()}
            base_loss, error = loss_terms(cache, ref_safe, got)
            if not torch.isfinite(error):
                continue
            loss = base_loss + 0.1 * lam[name] * error + 0.05 * error ** 2
            (loss / ACCUMULATE).backward()
            lam[name] += float(error)
            errors.append(abs(float(error)) * 0.01)
            if step % ACCUMULATE == 0:
                optimiser.step()
                optimiser.zero_grad()
            nuisance.step()
            nuisance.zero_grad()
            with torch.no_grad():
                log_strength[name].clamp_(-0.5, 0.5)
        rows, summary = evaluate(model, val_index, table)
        record = {"epoch": epoch, "seconds": time.time() - started, "train_detail_error": float(np.mean(errors)), "validation": summary}
        print(record, flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
        torch.save(model.state_dict(), RUN / f"epoch_{epoch:02d}.pt")
        (RUN / f"validation_{epoch:02d}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
