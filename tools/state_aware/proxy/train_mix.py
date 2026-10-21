"""Learned full-resolution mixture w(x) between JD4's bilateral residual and the narrow residual (two-basis E).

Features per pixel: v, |Sobel v|, both residuals d0, d1 and both ramps. A 3-layer 3x3 CNN (16 channels) predicts
w = sigmoid(.) at full resolution, initialised at w = sigmoid(6). Training pairs every train still with each
detail target it can reach (1.2, 1.3, 1.4) at its calibrated JD4 strength, with a per-pair learnable
log-strength nuisance. The loss is halo CVaR relative to JD4, an augmented-Lagrangian detail equality, and
non-inferiority hinges on drift (weighted heavily), contour and orthogonal energy. An EMA of the weights is
kept, and the final epoch is fixed in advance: the report set is evaluated once, at the end, never during
training. Evaluation re-bisects strength per frame (proxy.edge_rule.matched) so detail matches JD4 to 0.002.
Run: PYTHONPATH=. python -m proxy.train_mix RUN [eval_index]"""
import copy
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

TARGETS = ("1.2", "1.3", "1.4")
RUN = Path("G:/state-aware/m5/runs") / (sys.argv[1] if len(sys.argv) > 1 else "mix")
EVAL_INDEX = sys.argv[2] if len(sys.argv) > 2 else "index_validation_report.json"
EPOCHS, ACCUMULATE, LR, EMA = 15, 4, 5e-4, 0.98
HINGE = {"drift": 20.0, "contour": 5.0, "o": 5.0}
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


def loss_terms(ref, got):
    error = (got["d"] - ref["d"]) / 0.01
    loss = got["cvar"] / max(float(ref["cvar"]), 1.0)
    for key, weight in HINGE.items():
        loss = loss + weight * F.relu((got[key] - ref[key]) / max(abs(float(ref[key])), 1e-3)) ** 2
    return loss, error


def calibration(names):
    path = RUN.parent / "calibration_all.json"
    table = json.loads(path.read_text()) if path.exists() else {}
    missing = [{"name": n} for n in names if n not in table]
    if missing:
        table.update(T.calibrate(missing))
        path.write_text(json.dumps(table, indent=1))
    return table


@torch.no_grad()
def evaluate(model, index, table):
    rows = []
    for item in index:
        name = item["name"]
        cache = load(T.read(name))
        base1, ramp1 = narrow(name, cache)
        w = model(features(cache, base1, ramp1))
        edges = edge_map(cache) > 4.0 / 255.0
        for target, entry in table[name].items():
            strength = entry["strength"]
            ref = measure(cache, *render_mix(cache, strength, torch.ones_like(cache["y"]), base1, ramp1))
            got = matched(cache, strength, w, base1, ramp1, float(ref["d"]))
            rows.append({"name": name, "title": item["title"], "target": target, "d_err": float(got["d"] - ref["d"]),
                         "rel_p99": float(got["p99"]) / max(float(ref["p99"]), 1e-9) - 1,
                         **{f"d_{k}": float(got[k] - ref[k]) for k in ("cvar", "drift", "contour", "o")},
                         **{f"ref_{k}": float(ref[k]) for k in ("drift", "p99")},
                         "edge_w_dev": float((1 - w)[edges].mean()) if edges.any() else 0.0})
    return rows


def report(rows, path):
    rng = np.random.default_rng(3)
    good = [r for r in rows if abs(r["d_err"]) <= 0.002 and np.isfinite(r["rel_p99"]) and np.isfinite(r["d_err"])]
    lines = ["# Learned mixer on the report set (final EMA weights, fixed epoch)", "",
             "Δ against JD4 at matched detail (|Δd| ≤ 0.002). CIs resample titles. Frames with an empty halo zone are excluded.", "",
             "| target | frames (matched/all) | titles | median Δp99 | mean Δp99 [95 % CI] | improved | mean Δdrift (nits) [CI] | Δdrift > 0 | mean Δcontour | mean Δo |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for target in TARGETS:
        sub = [r for r in good if r["target"] == target]
        everyone = [r for r in rows if r["target"] == target]
        if len(sub) < 3:
            lines.append(f"| {target} | {len(sub)}/{len(everyone)} | | n/a | | | | | | |")
            continue
        titles = sorted({r["title"] for r in sub})
        groups = [[r for r in sub if r["title"] == t] for t in titles]

        def ci(key):
            draws = rng.integers(0, len(groups), (4000, len(groups)))
            boot = [np.mean([r[key] for g in d for r in groups[g]]) for d in draws]
            return np.percentile(boot, 2.5), np.percentile(boot, 97.5)
        lo, hi = ci("rel_p99")
        dlo, dhi = ci("d_drift")
        rel = [r["rel_p99"] for r in sub]
        lines.append(f"| {target} | {len(sub)}/{len(everyone)} | {len(titles)} | {100 * np.median(rel):+.1f} % | "
                     f"{100 * np.mean(rel):+.1f} % [{100 * lo:+.1f}, {100 * hi:+.1f}] | {sum(x < 0 for x in rel)}/{len(rel)} | "
                     f"{np.mean([r['d_drift'] for r in sub]):+.4f} [{dlo:+.4f}, {dhi:+.4f}] | {sum(r['d_drift'] > 0 for r in sub)}/{len(sub)} | "
                     f"{np.mean([r['d_contour'] for r in sub]):+.2f} | {np.mean([r['d_o'] for r in sub]):+.5f} |")
    lines.append(f"\nMean |w − 1| on edges: {np.mean([r['edge_w_dev'] for r in rows]):.3f}.")
    text = "\n".join(lines) + "\n"
    Path(path).write_text(text, encoding="utf-8")
    return text


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    train_index = json.loads((CACHE_DIR / "index_train.json").read_text())
    eval_index = json.loads((CACHE_DIR / EVAL_INDEX).read_text())
    table = calibration([i["name"] for i in train_index + eval_index])
    pairs = [(i, t) for i in train_index for t in TARGETS if t in table[i["name"]]]
    model = Mixer().cuda()
    average = copy.deepcopy(model)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    lam = {f"{i['name']}|{t}": 0.0 for i, t in pairs}
    log_strength = {key: torch.zeros((), device="cuda", requires_grad=True) for key in lam}
    nuisance = torch.optim.Adam(list(log_strength.values()), lr=0.005)
    refs = {}
    log = open(RUN / "log.jsonl", "a")
    rng = np.random.default_rng(0)
    for epoch in range(1, EPOCHS + 1):
        started, errors, losses = time.time(), [], []
        optimiser.zero_grad()
        for step, k in enumerate(rng.permutation(len(pairs)), 1):
            item, target = pairs[k]
            name, key = item["name"], f"{item['name']}|{target}"
            cache = load(T.read(name))
            base1, ramp1 = narrow(name, cache)
            strength = table[name][target]["strength"]
            if key not in refs:
                with torch.no_grad():
                    ref = measure(cache, *render_mix(cache, strength, torch.ones_like(cache["y"]), base1, ramp1))
                refs[key] = {k2: (float(v) if np.isfinite(float(v)) else 0.0) for k2, v in ref.items()}
            w = model(features(cache, base1, ramp1))
            got = measure(cache, *render_mix(cache, strength * torch.exp(log_strength[key]), w, base1, ramp1))
            got = {k2: torch.nan_to_num(v, nan=0.0) if k2 != "d" else v for k2, v in got.items()}
            base_loss, error = loss_terms(refs[key], got)
            if not torch.isfinite(error):
                continue
            loss = base_loss + 0.1 * lam[key] * error + 0.05 * error ** 2
            (loss / ACCUMULATE).backward()
            lam[key] += float(error)
            errors.append(abs(float(error)) * 0.01)
            losses.append(float(base_loss))
            nuisance.step()
            nuisance.zero_grad()
            with torch.no_grad():
                log_strength[key].clamp_(-0.5, 0.5)
            if step % ACCUMULATE == 0:
                optimiser.step()
                optimiser.zero_grad()
                with torch.no_grad():
                    for a, p in zip(average.parameters(), model.parameters()):
                        a.mul_(EMA).add_(p, alpha=1 - EMA)
        strengths = np.array([float(v) for v in log_strength.values()])
        record = {"epoch": epoch, "seconds": time.time() - started, "train_detail_error": float(np.mean(errors)),
                  "train_artifact_loss": float(np.mean(losses)), "nuisance_abs_mean": float(np.abs(strengths).mean()),
                  "nuisance_at_limit": int((np.abs(strengths) >= 0.499).sum())}
        print(record, flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
        torch.save({"model": model.state_dict(), "ema": average.state_dict()}, RUN / f"epoch_{epoch:02d}.pt")
    rows = evaluate(average, eval_index, table)
    (RUN / "report_rows.json").write_text(json.dumps(rows, indent=1))
    print(report(rows, RUN / "report.md"))


if __name__ == "__main__":
    main()
