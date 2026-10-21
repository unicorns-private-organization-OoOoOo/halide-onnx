"""Joint D/E rule vs fixed-gain chains at matched achieved detail (native F + projection).

Families (each swept over its strength parameter):
  E>F, D>E>F, Dg>E>F     fixed gain, fully native
  J, JD, JDg             joint rule (joint_rule.py) in Python, then native F with B from x0
Metrics are against native F alone; each artifact metric is interpolated to matched
detail_gain_s2 per frame and compared paired against fixed-gain E>F."""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import joint_rule as J
import metrics as M
import stages as S

EXE = "C:/converter-project/halide-onnx-lib/cmake-build-release/bin/state_aware_chain.exe"
WORK = Path("G:/state-aware/native/joint")
FAMILIES = {"E>F": (1.3, 1.6, 2.0, 2.5), "D>E>F": (1.3, 1.6, 2.0, 2.5), "Dg>E>F": (1.3, 1.6, 2.0, 2.5),
            "J": (1.2, 1.4, 1.6, 1.9), "JD": (1.2, 1.4, 1.6, 1.9), "JDg": (1.2, 1.4, 1.6, 1.9)}
if os.environ.get("SA_FAMILIES"):
    FAMILIES = json.loads(os.environ["SA_FAMILIES"])
METRICS = ("halo_overshoot_p99", "flat_step_p99", "contour_ref_s1", "contour_ref_s2", "flat_noise",
           "drift_lowpass_mad_nits", "detail_orthogonal_s2", "max_channel_nits", "budget_use")
TARGETS = (1.2, 1.3, 1.4)


def retried(fn, attempts=5, wait=20.0):
    """G: is a USB drive that has dropped off the bus under load; give it time to return."""
    for attempt in range(attempts):
        try:
            return fn()
        except (OSError, ValueError, subprocess.CalledProcessError):
            if attempt == attempts - 1:
                raise
            time.sleep(wait)


def write(x, path):
    retried(lambda: x.transpose(2, 0, 1).astype(np.float32).tofile(path))


def native(path, h, w, order, gain, out, budget_from=None):
    order, _, floor = order.partition("@")
    command = [EXE, "--input", str(path), "--width", str(w), "--height", str(h), "--order", order,
               "--gain", str(gain), "--output", str(out)]
    if floor:
        command += ["--deband-floor", floor]
    if budget_from:
        command += ["--budget-from", str(budget_from)]

    def run():
        subprocess.run(command, check=True, capture_output=True)
        return np.fromfile(out, np.float32).reshape(3, h, w).transpose(1, 2, 0).astype(np.float64)
    return retried(run)


def frame(entry):
    x0 = S.load_frame(entry["path"])
    h, w = x0.shape[:2]
    tag = f"{entry['title']}_{entry['scene']}_{entry['frame']}"
    source, scratch, out = WORK / f"{tag}.x0", WORK / f"{tag}.xe", WORK / f"{tag}.out"
    write(x0, source)
    code = S.code_step(entry["bit_depth"])
    base = native(source, h, w, "F", 1.0, out)
    rows = []
    joints = {"J": None, "JD": "gauss", "JDg": "grain", "JD4": "floor4"}
    for family, values in FAMILIES.items():
        name, _, suffix = family.partition("@")
        rule = J.Joint(x0, code, joints[name]) if name in joints else None
        for value in values:
            extra = {}
            if rule is None:
                result = native(source, h, w, family, value, out)
            else:
                xe, extra = rule.run(value, g_max=float(suffix) if suffix else 2.0)
                write(xe, scratch)
                result = native(scratch, h, w, "F", 1.0, out, budget_from=source)
            m = M.frame_metrics(x0, result, base, code)
            rows.append({"title": entry["title"], "scene": entry["scene"], "frame": entry["frame"],
                         "family": family, "value": value, "detail_gain_s2": m["detail_gain_s2"],
                         **{k: m[k] for k in METRICS}, **extra})
    for path in (source, scratch, out):
        path.unlink(missing_ok=True)
    return rows


def matched(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["title"], r["scene"], r["frame"], r["family"]), []).append(r)
    table = {}
    for (title, scene, f, family), rs in groups.items():
        rs = sorted(rs, key=lambda r: r["detail_gain_s2"])
        d = np.array([r["detail_gain_s2"] for r in rs], float)
        if not np.all(np.isfinite(d)) or np.any(np.diff(d) <= 0):
            continue
        for t in TARGETS:
            if d[0] <= t <= d[-1]:
                for k in METRICS:
                    v = np.array([r[k] for r in rs], float)
                    if np.all(np.isfinite(v)):
                        table.setdefault((family, t, k), {})[(title, scene, f)] = float(np.interp(t, d, v))
    return table


def report(rows, path):
    table = matched(rows)
    rng = np.random.default_rng(7)
    lines = ["# Joint rule vs fixed-gain chains at matched detail", "",
             "Δ = family − fixed-gain E>F, paired over frames reaching the target in both; 95 % bootstrap CI resampling titles (n = frames/titles).", ""]
    for t in TARGETS:
        lines += [f"## detail_gain_s2 = {t}", "", "| metric | E>F | " + " | ".join(f"Δ {f}" for f in FAMILIES if f != "E>F") + " |",
                  "|---|---|" + "---|" * (len(FAMILIES) - 1)]
        for k in METRICS:
            ref = table.get(("E>F", t, k), {})
            cells = []
            for family in FAMILIES:
                if family == "E>F":
                    continue
                other = table.get((family, t, k), {})
                keys = sorted(set(ref) & set(other))
                if len(keys) < 3:
                    cells.append(f"n/a ({len(keys)})")
                    continue
                diff = np.array([other[x] - ref[x] for x in keys])
                titles = sorted({x[0] for x in keys})
                groups = [diff[[i for i, x in enumerate(keys) if x[0] == t]] for t in titles]
                draws = rng.integers(0, len(groups), (4000, len(groups)))
                boot = np.array([np.concatenate([groups[g] for g in d]).mean() for d in draws])
                cells.append(f"{diff.mean():+.3g} [{np.percentile(boot, 2.5):+.3g}, {np.percentile(boot, 97.5):+.3g}] n={len(keys)}/{len(titles)}t")
            mean_ref = np.mean(list(ref.values())) if ref else float("nan")
            lines.append(f"| {k} | {mean_ref:.4g} | " + " | ".join(cells) + " |")
        lines.append("")
    reach = {}
    for r in rows:
        reach.setdefault(r["family"], {}).setdefault((r["title"], r["scene"], r["frame"]), []).append(r["detail_gain_s2"])
    lines += ["## Detail reach (fraction of frames whose sweep spans each target)", "", "| family | " + " | ".join(str(t) for t in TARGETS) + " |", "|---|" + "---|" * len(TARGETS)]
    for family, frames in reach.items():
        spans = [np.mean([min(v) <= t <= max(v) for v in frames.values()]) for t in TARGETS]
        lines.append(f"| {family} | " + " | ".join(f"{s:.2f}" for s in spans) + " |")
    text = "\n".join(lines) + "\n"
    Path(path).write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="G:/state-aware/frames-v2/manifest.json")
    ap.add_argument("--split", default="train")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--output", default="G:/state-aware/runs/m4-joint")
    args = ap.parse_args()
    if os.environ.get("SA_FAMILIES"):
        print("families:", FAMILIES, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    entries = [e for e in json.loads(Path(args.manifest).read_text()) if e["split"] == args.split and e["kind"] == "still"]
    titles = sorted({e["title"] for e in entries})
    per = max(1, args.frames // len(titles))
    pick = []
    for title in titles:
        own = [e for e in entries if e["title"] == title]
        pick += [own[i] for i in np.linspace(0, len(own) - 1, min(per, len(own))).astype(int)]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    records = out / "records.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines() if line.strip()] if records.exists() else []
    done_keys = {(r["title"], r["scene"], r["frame"]) for r in rows}
    todo = [e for e in pick if (e["title"], e["scene"], e["frame"]) not in done_keys]
    with ProcessPoolExecutor(args.workers) as pool, open(records, "a") as sink:
        for done, frame_rows in enumerate(pool.map(frame, todo), 1):
            rows += frame_rows
            sink.write("".join(json.dumps(r) + "\n" for r in frame_rows))
            sink.flush()
            print(f"{done}/{len(todo)}", flush=True)
    print(report(rows, out / "report.md"))


if __name__ == "__main__":
    main()
