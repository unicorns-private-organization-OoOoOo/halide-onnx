"""M5: train a bounded residual multiplier on JD4's E-gain excess through the differentiable proxy.

m(x) = 1 + 0.5 (2 u(x) - 1), u = bilinear(sigmoid(CNN(features))) on the 120x68 grid; initialised at u = 0.5,
so the starting model is exactly JD4. Each (frame, target) uses the JD4 strength g* that reaches the target
detail, and an augmented-Lagrangian equality constraint keeps the controlled detail at that target while
the artifact loss is minimised against JD4's own metrics. Run: PYTHONPATH=. python -m proxy.train RUN."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from proxy.cache import CACHE_DIR, load
from proxy.losses import contour_s1_smooth, detail_do, drift, halo_cvar
from proxy.render import render

TARGETS = (1.2, 1.3, 1.4)
STRENGTHS = (1.0, 1.3, 1.6, 2.0, 2.4, 3.2, 4.0)
RUN = Path("G:/state-aware/m5/runs") / (sys.argv[1] if len(sys.argv) > 1 else "pilot")
EPOCHS, ACCUMULATE = 20, 8


class Controller(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean.view(1, -1, 1, 1))
        self.register_buffer("std", std.view(1, -1, 1, 1))
        self.c1 = nn.Conv2d(16, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 16, 3, padding=1)
        self.c3 = nn.Conv2d(16, 2, 1)
        nn.init.zeros_(self.c3.weight)
        nn.init.zeros_(self.c3.bias)

    def forward(self, features):
        x = (features[None] - self.mean) / self.std
        return torch.sigmoid(self.c3(F.relu(self.c2(F.relu(self.c1(x))))))[0]


def multiplier(control, h, w):
    u = F.interpolate(control[None, :1], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    return 1.0 + 0.5 * (2.0 * u - 1.0), control[0]


def metrics(cache, out):
    d, o = detail_do(out["q"], cache["q_f"], cache["texture"])
    return {"d": d, "o": o, "drift": drift(out["y"], cache["y_f"]),
            "halo": halo_cvar(out["q"], cache["env_max"], cache["env_min"], cache["halo_zone"]),
            "contour": contour_s1_smooth(out["q"], cache["ref_spread_h"], cache["ref_spread_w"], cache["flat"])}


@torch.no_grad()
def calibrate(index):
    """For each frame: JD4 detail over the strength grid, the strength reaching each target, and JD4's metrics there."""
    table = {}
    for item in index:
        cache = load(read(item["name"]))
        detail = []
        for s in STRENGTHS:
            d = metrics(cache, render(cache, s))["d"]
            detail.append(float(d))
        detail = np.array(detail)
        entry = {}
        if np.all(np.isfinite(detail)) and np.all(np.diff(detail) > 0):
            for t in TARGETS:
                if detail[0] <= t <= detail[-1]:
                    s = float(np.interp(t, detail, STRENGTHS))
                    ref = metrics(cache, render(cache, s))
                    entry[str(t)] = {"strength": s, **{k: float(v) for k, v in ref.items()}}
        table[item["name"]] = entry
        print("calibrated", item["name"], list(entry), flush=True)
    return table


def tv(u):
    return (u[:, 1:] - u[:, :-1]).abs().mean() + (u[1:] - u[:-1]).abs().mean()


SCALES = {"drift": 0.1, "halo": 10.0, "o": 0.1}
FLOORS = {"contour": 1.0, "halo": 1.0, "o": 0.01}


def objective(cache, ref, control, lam, rho):
    h, w = cache["y"].shape
    m, u = multiplier(control, h, w)
    out = render(cache, ref["strength"], multiplier=m)
    got = metrics(cache, out)
    artifact = got["drift"] / SCALES["drift"] + got["halo"] / SCALES["halo"] + got["o"] / SCALES["o"]
    for key, scale in (("contour", max(abs(ref["contour"]), FLOORS["contour"])),
                       ("halo", max(abs(ref["halo"]), FLOORS["halo"])), ("o", max(abs(ref["o"]), FLOORS["o"]))):
        artifact = artifact + 2.0 * F.relu((got[key] - ref[key]) / scale) ** 2
    error = (got["d"] - ref["d"]) / 0.01
    loss = artifact + lam * error + 0.5 * rho * error ** 2 + 0.01 * ((m - 1.0) ** 2).mean() + 0.01 * tv(u)
    return loss, error, got


def evaluate(model, index, table):
    rows = []
    with torch.no_grad():
        for item in index:
            cache = load(read(item["name"]))
            control = model(cache["features"])
            for t, ref in table[item["name"]].items():
                _, error, got = objective(cache, ref, control, 0.0, 0.0)
                rows.append({"name": item["name"], "title": item["title"], "target": t, "detail_error": float(error) * 0.01,
                             **{f"d_{k}": float(got[k]) - ref[k] for k in ("drift", "halo", "o", "contour")}})
    return rows


def summary(rows):
    keys = ("detail_error", "d_drift", "d_halo", "d_o", "d_contour")
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys} if rows else {}


def read(name, attempts=6):
    """G: is a USB drive that drops off the bus under load; wait for it to return."""
    for attempt in range(attempts):
        try:
            return torch.load(CACHE_DIR / f"{name}.pt")
        except (OSError, RuntimeError):
            if attempt == attempts - 1:
                raise
            time.sleep(30)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    train_index = json.loads((CACHE_DIR / "index_train.json").read_text())
    val_index = json.loads((CACHE_DIR / "index_validation.json").read_text())
    calibration = RUN / "calibration.json"
    if calibration.exists():
        table = json.loads(calibration.read_text())
    else:
        table = calibrate(train_index + val_index)
        calibration.write_text(json.dumps(table, indent=1))
    features = torch.stack([read(i["name"])["features"] for i in train_index])
    mean, std = features.mean((0, 2, 3)), features.std((0, 2, 3)).clamp_min(1e-6)
    model = Controller(mean, std).cuda()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    pairs = [(i, t) for i in train_index for t in table[i["name"]]]
    lam = {f"{i['name']}|{t}": 0.0 for i, t in pairs}
    rho = 1.0
    rng = np.random.default_rng(0)
    log = open(RUN / "log.jsonl", "a")
    start = 1
    if (RUN / "state.pt").exists():
        state = torch.load(RUN / "state.pt", weights_only=False)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        lam, start = state["lam"], state["epoch"] + 1
        rng = np.random.default_rng(state["epoch"])
        print("resumed after epoch", state["epoch"], flush=True)
    else:
        baseline = summary(evaluate(model, val_index, table))
        print("epoch 0 validation", baseline, flush=True)
        log.write(json.dumps({"epoch": 0, "validation": baseline}) + "\n")
    for epoch in range(start, EPOCHS + 1):
        if epoch == 11:
            for group in optimiser.param_groups:
                group["lr"] = 3e-4
        started = time.time()
        order = rng.permutation(len(pairs))
        optimiser.zero_grad()
        errors = []
        for step, k in enumerate(order, 1):
            item, t = pairs[k]
            cache = load(read(item["name"]))
            ref = table[item["name"]][t]
            key = f"{item['name']}|{t}"
            loss, error, _ = objective(cache, ref, model(cache["features"]), lam[key], rho)
            (loss / ACCUMULATE).backward()
            lam[key] += rho * float(error)
            errors.append(abs(float(error)) * 0.01)
            if step % ACCUMULATE == 0 or step == len(order):
                optimiser.step()
                optimiser.zero_grad()
        validation = summary(evaluate(model, val_index, table))
        record = {"epoch": epoch, "seconds": time.time() - started, "train_detail_error": float(np.mean(errors)),
                  "validation": validation}
        print(record, flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
        torch.save(model.state_dict(), RUN / f"epoch_{epoch:02d}.pt")
        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(), "lam": lam, "epoch": epoch},
                   RUN / "state.pt")


if __name__ == "__main__":
    main()
