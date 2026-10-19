"""Aggregate records.jsonl into a scene-level report with bootstrap confidence intervals."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = [
    ("detail_gain_s1", "detail gain, fine (s1)", "higher"),
    ("detail_gain_s2", "detail gain (s2)", "higher"),
    ("detail_gain_s4", "detail gain, coarse (s4)", "higher"),
    ("detail_orthogonal_s2", "detail orthogonal energy (s2)", "lower"),
    ("detail_gain_s2_shadow", "detail gain s2, shadows", "higher"),
    ("detail_gain_s2_midtone", "detail gain s2, midtones", "higher"),
    ("detail_gain_s2_highlight", "detail gain s2, highlights", "higher"),
    ("contour_density", "contour steps per 1000 flat px", "lower"),
    ("flat_step_p99", "flat step p99 (PQ codes)", "lower"),
    ("flat_noise", "flat noise (PQ codes)", "lower"),
    ("halo_overshoot_p99", "halo overshoot p99 (PQ codes)", "lower"),
    ("halo_overshoot_max", "halo overshoot max (PQ codes)", "lower"),
    ("drift_mean_nits", "drift, frame mean (nits)", "zero"),
    ("drift_lowpass_mad_nits", "drift, low-pass MAD (nits)", "lower"),
    ("budget_use", "brightness budget use (1 = limit)", "lower"),
    ("max_channel_nits", "max channel (nits)", "lower"),
    ("chroma_ratio", "chroma ratio, median", "one"),
    ("chroma_ratio_p05", "chroma ratio, 5th percentile", "one"),
    ("hue_p95_deg", "hue deviation p95 (deg)", "lower"),
    ("flicker_mean", "flicker, mean (PQ codes)", "lower"),
    ("flicker_p95", "flicker, p95 (PQ codes)", "lower"),
]


def finite(values):
    return [v for v in values if v is not None and isinstance(v, (int, float)) and math.isfinite(v)]


def bootstrap(values, rng, resamples=10000):
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return float("nan"), float("nan")
    draws = rng.integers(0, values.size, size=(resamples, values.size))
    means = values[draws].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--copy-to")
    args = parser.parse_args()
    run = Path(args.run)
    records = [json.loads(line) for line in (run / "records.jsonl").read_text().splitlines() if line.strip()]
    rng = np.random.default_rng(11)
    scenes = defaultdict(lambda: defaultdict(list))
    timing = defaultdict(lambda: defaultdict(list))
    safety = defaultdict(lambda: defaultdict(int))
    for r in records:
        key = (r["source"], r["scene"])
        scenes[r["order"]][key].append(r)
        for stage, seconds in r["stage_seconds"].items():
            timing[r["order"]][stage].append(seconds)
        safety[r["order"]]["frames"] += 1
        safety[r["order"]]["nonfinite"] += r["nonfinite_count"] > 0
        safety[r["order"]]["negative"] += r["negative_count"] > 0
        safety[r["order"]]["over_peak"] += r["channel_over_peak_fraction"] > 0
        safety[r["order"]]["over_budget"] += r["budget_use"] > 1.0 + 1e-6
    orders = list(scenes)
    baseline = "F"
    shared = sorted(set.intersection(*(set(scenes[o]) for o in orders)))

    def scene_value(order, key, metric):
        values = finite([r.get(metric) for r in scenes[order][key]])
        return float(np.mean(values)) if values else None

    lines = [f"# Stage-order screening: {run.name}", "",
             f"{len(shared)} scenes, {len(records) // max(len(orders), 1)} frames per order. Scene value = mean over its "
             "frames; table cells = mean over scenes with a 95 % bootstrap interval (10,000 resamples of scenes). "
             f"Differences are paired against the baseline `{baseline}` (formation alone, same A0).", ""]
    lines += ["## Safety", "", "| Order | Frames | Non-finite | Negative | Channel > peak | Over budget |", "|---|---|---|---|---|---|"]
    for order in orders:
        s = safety[order]
        lines.append(f"| {order.replace('|', ' / ')} | {s['frames']} | {s['nonfinite']} | {s['negative']} | {s['over_peak']} | {s['over_budget']} |")
    lines += ["", "## Metrics (mean over scenes, 95 % CI)", ""]
    for metric, label, direction in METRICS:
        lines += [f"### {label} — better: {direction}", "", f"| Order | Mean [95 % CI] | Δ vs {baseline} [95 % CI] | Scenes |", "|---|---|---|---|"]
        for order in orders:
            pairs = [(scene_value(order, k, metric), scene_value(baseline, k, metric)) for k in shared]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if not pairs:
                lines.append(f"| {order.replace('|', ' / ')} | n/a | n/a | 0 |")
                continue
            own = [a for a, _ in pairs]
            delta = [a - b for a, b in pairs]
            lo, hi = bootstrap(own, rng)
            dlo, dhi = bootstrap(delta, rng)
            lines.append(f"| {order.replace('|', ' / ')} | {np.mean(own):.4g} [{lo:.4g}, {hi:.4g}] | {np.mean(delta):+.4g} [{dlo:+.4g}, {dhi:+.4g}] | {len(pairs)} |")
        lines.append("")
    lines += ["## Contour and noise of the baseline itself", ""]
    base_contour = finite([scene_value(baseline, k, "contour_density_base") for k in shared])
    base_noise = finite([scene_value(baseline, k, "flat_noise_base") for k in shared])
    lines += [f"Baseline contour density {np.mean(base_contour):.3g} per 1000 flat px; baseline flat noise {np.mean(base_noise):.3g} PQ codes.", ""]
    lines += ["## Worst scenes per order", "", "| Order | Metric | Scene (source, index) | Value |", "|---|---|---|---|"]
    for order in orders:
        for metric in ("halo_overshoot_max", "contour_density", "flicker_mean"):
            ranked = sorted(((scene_value(order, k, metric), k) for k in shared if scene_value(order, k, metric) is not None), reverse=True)[:2]
            for value, (source, index) in ranked:
                lines.append(f"| {order.replace('|', ' / ')} | {metric} | {Path(source).name[:40]}, {index} | {value:.3g} |")
    lines += ["", "## CPU time per frame (float64 NumPy reference, seconds)", "", "| Order | " + " | ".join(("D", "E_pre", "F", "E_post")) + " | Total |", "|---|---|---|---|---|---|"]
    for order in orders:
        means = {stage: float(np.mean(v)) for stage, v in timing[order].items()}
        lines.append(f"| {order.replace('|', ' / ')} | " + " | ".join(f"{means.get(s, 0):.2f}" for s in ("D", "E_pre", "F", "E_post")) + f" | {sum(means.values()):.2f} |")
    text = "\n".join(lines) + "\n"
    (run / "report.md").write_text(text, encoding="utf-8")
    if args.copy_to:
        Path(args.copy_to).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
