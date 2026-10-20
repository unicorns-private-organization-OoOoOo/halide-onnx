"""Matched-detail sweep of E>F and F>E on the native GPU chain (common budget).

Each frame runs the native F baseline and every (order, gain) variant. Metrics are computed
against the native F output. The report compares the orders at equal achieved detail gain,
by linear interpolation of each artifact metric over achieved detail per scene."""
import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import metrics as M
import stages as S

EXE = "C:/converter-project/halide-onnx-lib/cmake-build-release/bin/state_aware_chain.exe"
WORK = Path("G:/state-aware/native/sweep")
GAINS = {"E>F": (1.3, 1.6, 2.0, 2.5), "F>E": (1.2, 1.4, 1.6, 1.9)}
ARTIFACTS = ("halo_overshoot_p99", "flat_step_p99", "contour_ref_s1", "drift_lowpass_mad_nits",
             "detail_orthogonal_s2", "max_channel_nits")


def native(x0_path, h, w, order, gain, tag):
    out = WORK / f"{tag}.out"
    subprocess.run([EXE, "--input", str(x0_path), "--width", str(w), "--height", str(h), "--order", order,
                    "--gain", str(gain), "--output", str(out)], check=True, capture_output=True)
    return np.fromfile(out, np.float32).reshape(3, h, w).transpose(1, 2, 0).astype(np.float64)


def frame(entry):
    x0 = S.load_frame(entry["path"])
    h, w = x0.shape[:2]
    tag = f"{entry['title']}_{entry['scene']}_{entry['frame']}"
    x0_path = WORK / f"{tag}.f32"
    x0.transpose(2, 0, 1).astype(np.float32).tofile(x0_path)
    code = S.code_step(entry["bit_depth"])
    base = native(x0_path, h, w, "F", 1.0, tag)
    rows = []
    for order, gains in GAINS.items():
        for gain in gains:
            out = native(x0_path, h, w, order, gain, tag)
            m = M.frame_metrics(x0, out, base, code)
            rows.append({"title": entry["title"], "scene": entry["scene"], "frame": entry["frame"],
                         "order": order, "gain": gain, **{k: m[k] for k in ("detail_gain_s2", *ARTIFACTS)}})
    x0_path.unlink()
    return rows


def matched(rows, targets):
    by = {}
    for r in rows:
        by.setdefault((r["title"], r["scene"], r["frame"], r["order"]), []).append(r)
    table = {}
    for (title, scene, f, order), rs in by.items():
        rs = sorted(rs, key=lambda r: r["detail_gain_s2"])
        d = np.array([r["detail_gain_s2"] for r in rs])
        if not np.all(np.isfinite(d)):
            continue
        for t in targets:
            if d[0] <= t <= d[-1]:
                for k in ARTIFACTS:
                    v = np.array([r[k] for r in rs], float)
                    if np.all(np.isfinite(v)):
                        table.setdefault((order, t, k), {})[(title, scene, f)] = float(np.interp(t, d, v))
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--output", default="G:/state-aware/runs/m3-sweep")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    entries = [e for e in json.loads(Path("G:/state-aware/frames/manifest.json").read_text())
               if e["split"] == "train" and e["kind"] == "still"]
    pick = [entries[i] for i in np.linspace(0, len(entries) - 1, args.frames).astype(int)]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool, open(out / "records.jsonl", "w") as sink:
        for done, frame_rows in enumerate(pool.map(frame, pick), 1):
            rows += frame_rows
            sink.write("".join(json.dumps(r) + "\n" for r in frame_rows))
            print(f"{done}/{len(pick)}", flush=True)
    targets = (1.2, 1.3, 1.4)
    table = matched(rows, targets)
    rng = np.random.default_rng(5)
    lines = ["# Matched-detail sweep (native chain, common budget, train stills)", "",
             "Artifact metrics interpolated to equal achieved detail gain s2, per frame. Δ = F>E − E>F, paired over frames achieving the target in both orders; 95 % bootstrap CI.", "",
             "| detail s2 | metric | E>F | F>E | Δ [95 % CI] | frames |", "|---|---|---|---|---|---|"]
    for t in targets:
        for k in ARTIFACTS:
            a, b = table.get(("E>F", t, k), {}), table.get(("F>E", t, k), {})
            keys = sorted(set(a) & set(b))
            if len(keys) < 3:
                lines.append(f"| {t} | {k} | n/a | n/a | n/a | {len(keys)} |")
                continue
            diff = np.array([b[x] - a[x] for x in keys])
            boot = diff[rng.integers(0, len(diff), (5000, len(diff)))].mean(1)
            lines.append(f"| {t} | {k} | {np.mean([a[x] for x in keys]):.4g} | {np.mean([b[x] for x in keys]):.4g} | "
                         f"{diff.mean():+.4g} [{np.percentile(boot, 2.5):+.4g}, {np.percentile(boot, 97.5):+.4g}] | {len(keys)} |")
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
