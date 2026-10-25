import argparse
import math
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, linprog

ROOT = Path(__file__).resolve().parents[2]
MATHS = ROOT / "ext/maths"
sys.path.insert(0, str(MATHS / "experiments/v4_formation"))
import gamut_occupancy_look as G

if Path(G.v3ref.__file__).resolve() != (MATHS / "experiments/v3_reference/v3ref.py").resolve():
    raise ImportError("Run this experiment in a fresh Python process with the pinned ext/maths reference")

import calib_features as C
import render_ab as R

BASE_LOOK = 1.25
THRESHOLDS = np.linspace(0.0, 1.0, 1001)
ROUNDS = ("calib", "calib2", "calib3", "calib4")


def targets(root, pairs):
    by_uid = {p["uid"]: p for p in pairs}
    selected = {}
    for row in (json.loads(line) for line in (root / "director/preferences.jsonl").read_text().splitlines() if line):
        pick = row.get("pick", "")
        if pick not in ("A", "B", "A-weak", "B-weak", "A-implied", "B-implied", "same", "unclear", "nopref"):
            raise ValueError(f"Unrecognised preference label: {pick}")
        if row.get("set") and pick in ("A", "B", "A-weak", "B-weak"):
            side = pick[0]
            other = "B" if side == "A" else "A"
            other_look = row.get(other, {}).get("look")
            if row.get(side, {}).get("look") == BASE_LOOK and other_look is not None and other_look != BASE_LOOK:
                uid = f"{row['set']}/{row['clip']}"
                if uid not in by_uid:
                    raise ValueError(f"Preference source not found: {uid}")
                selected[uid] = {"target": BASE_LOOK, "tolerance": 0.02, "preference": row}
    selected["anchor/barbie44"] = {"target": 1.15, "tolerance": 0.01,
                                  "preference": "Barbie Full Trailer 44.56 s: user preferred look 1.15"}
    return selected


def sample_plan(pair, stride):
    fps = pair["source"]["fps"]
    first = math.ceil(round(pair["start"], 3) * fps - 1e-6)
    end = math.ceil((round(pair["start"], 3) + pair["seconds"]) * fps - 1e-6)
    cuts = sorted({first, end} | {round(cut * fps) for cut in pair["source"].get("cuts", [])
                                 if first < round(cut * fps) < end})
    shots = [{"first_frame": a, "end_frame": b, "weight": (b - a) / (end - first)}
             for a, b in zip(cuts, cuts[1:])]
    indices = sorted(set(range(0, end - first, stride)) |
                     {(s["first_frame"] + s["end_frame"] - 1) // 2 - first for s in shots})
    return first, indices, shots


def decode_samples(pair, indices, work):
    command, height = R.decode_command(pair["source"], pair["start"], 0, frames=len(indices))
    vf = command.index("-vf") + 1
    command[vf] = "select='" + "+".join(f"eq(n\\,{i})" for i in indices) + "'," + command[vf]
    raw, err = work / "samples.gbr16", work / "decode.err"
    with open(raw, "wb") as out, open(err, "wb") as errors:
        status = subprocess.run(command, stdout=out, stderr=errors).returncode
    if status:
        raise RuntimeError(f"{pair['uid']}: decode failed ({status}): {err.read_text(errors='replace')[-2000:]}")
    expected = len(indices) * R.WIDTH * height * 6
    if raw.stat().st_size != expected:
        raise RuntimeError(f"{pair['uid']}: expected {expected} raw bytes, got {raw.stat().st_size}")
    return raw, height, command


def measure(pair, stride, config, output):
    signature, identity = C.window_signature(pair, config)
    path = output / "windows" / f"{signature[:20]}.json"
    if path.exists():
        record = json.loads(path.read_text())
        if record["signature"] == signature:
            return record, "cached"
    samples = []
    first, indices, shots = sample_plan(pair, stride)
    with tempfile.TemporaryDirectory(prefix="v4_gamut_fit_") as tmp:
        raw, height, command = decode_samples(pair, indices, Path(tmp))
        frame_codes = np.memmap(raw, mode="r", dtype="<u2", shape=(len(indices), 3, height, R.WIDTH))
        for index, offset in enumerate(indices):
            rgb = frame_codes[index][[2, 0, 1]].transpose(1, 2, 0).astype(np.float64) / 65280.0
            linear = np.clip(np.clip(rgb, 0.0, 1.0) ** 2.4 @ G.M709_TO_2020.T, 0.0, 1.0)
            c709 = linear @ G.M2020_TO_709.T
            mx, mn = c709.max(-1), c709.min(-1)
            y = linear @ G.v3ref.weights()
            saturation = np.where(mx > 0, 1 - np.clip(mn, 0, None) / np.maximum(mx, 1e-12), 0.0)
            lit = y > 0.02
            values = np.sort(saturation[lit])
            counts = values.size - np.searchsorted(values, THRESHOLDS, side="right")
            phi = G.occupancy(linear)
            if values.size and abs(phi - counts[850] / values.size) > 1e-14:
                raise ValueError("Reference occupancy differs from threshold counts")
            proxy = linear[::4, ::4]
            gamut = {}
            for look in (1.15, 1.25):
                rendered = G.v3ref.render(proxy, look=look)
                gamut[str(look)] = G.outside_709(rendered["out_nits"])
                del rendered
            shot = next(i for i, s in enumerate(shots) if s["first_frame"] <= first + offset < s["end_frame"])
            samples.append({"sample": index, "source_frame": first + offset, "shot": shot,
                            "seconds_from_start": offset / pair["source"]["fps"],
                            "lit_pixels": int(values.size), "phi_default": phi,
                            "above_threshold_counts": counts.tolist(), "reference_proxy_out709": gamut})
            del rgb, linear, c709, mx, mn, y, saturation, lit, values, proxy
        del frame_codes
    total_lit = sum(s["lit_pixels"] for s in samples)
    counts = np.sum([s["above_threshold_counts"] for s in samples], axis=0)
    pooled = counts / total_lit if total_lit else np.zeros_like(THRESHOLDS)
    for index, shot in enumerate(shots):
        members = [s for s in samples if s["shot"] == index]
        lit = sum(s["lit_pixels"] for s in members)
        shot["phi"] = (np.sum([s["above_threshold_counts"] for s in members], axis=0) / max(lit, 1)).tolist()
        shot["samples"] = [s["sample"] for s in members]
    record = {"signature": signature, "identity": identity, "height": height, "decode_command": command,
              "samples": samples, "shots": shots, "sample_count": len(samples), "lit_pixels": total_lit,
              "pooled_phi": pooled.tolist(),
              "mean_frame_phi": np.mean([np.asarray(s["above_threshold_counts"]) / max(s["lit_pixels"], 1)
                                         for s in samples], axis=0).tolist(),
              "reference_proxy_out709_mean": {str(look): float(np.mean([s["reference_proxy_out709"][str(look)]
                                                                        for s in samples]))
                                             for look in (1.15, 1.25)}}
    C.atomic_write(path, json.dumps(record, indent=1))
    return record, "measured"


def parameters(values):
    phi0, span, strength = values
    phi1 = phi0 + (1 - phi0) * span
    return phi0, phi1, strength, BASE_LOOK - (BASE_LOOK - 1) * strength


def predictions(phi, values):
    phi0, phi1, strength, floor = parameters(values)
    return BASE_LOOK - (BASE_LOOK - floor) * G.ss(phi0, phi1, np.asarray(phi))


def monotone_bound(phi, weights, preserved, barbie, minimum):
    knots, inverse = np.unique(phi, return_inverse=True)
    matrix = np.stack([np.bincount(inverse, weights=row, minlength=len(knots)) for row in weights])
    constraints = np.vstack((np.diff(np.eye(len(knots)), axis=0), -matrix[preserved]))
    limits = np.concatenate((np.zeros(len(knots) - 1), -np.asarray(minimum)))
    result = linprog(matrix[barbie], A_ub=constraints, b_ub=limits,
                     bounds=[(BASE_LOOK, BASE_LOOK) if p == 0 else (1, BASE_LOOK) for p in knots], method="highs")
    if not result.success:
        raise RuntimeError(f"Monotone relaxation failed: {result.message}")
    return result, knots, matrix


def fit(rows, selected):
    unique = {}
    for row in rows:
        if row["uid"] in selected:
            signature = row["signature"]
            if signature not in unique:
                unique[signature] = {"uids": [], "shots": row["shots"], **selected[row["uid"]]}
            unique[signature]["uids"].append(row["uid"])
    anchors = list(unique.values())
    target = np.array([a["target"] for a in anchors])
    tolerance = np.array([a["tolerance"] for a in anchors])
    curves = np.array([s["phi"] for a in anchors for s in a["shots"]])
    weights = np.zeros((len(anchors), len(curves)))
    offset = 0
    for i, anchor in enumerate(anchors):
        weights[i, offset:offset + len(anchor["shots"])] = [s["weight"] for s in anchor["shots"]]
        offset += len(anchor["shots"])
    barbie = next(i for i, a in enumerate(anchors) if "anchor/barbie44" in a["uids"])
    preserved = [i for i in range(len(anchors)) if i != barbie]

    lower_bounds = np.array([monotone_bound(curves[:, index], weights, preserved, barbie,
                                            target[preserved] - tolerance[preserved])[0].fun
                             for index in range(len(THRESHOLDS))])
    bounds = [(0, 1 - 1e-8), (1e-8, 1), (0, 1 - 1e-8)]
    index = 850
    objective = lambda values: float(np.max(np.abs(weights @ predictions(curves[:, index], values) - target) / tolerance))
    best = differential_evolution(objective, bounds, seed=20261026, tol=1e-10, popsize=24,
                                  maxiter=1500, polish=True)
    phi0, phi1, strength, floor = parameters(best.x)
    shot_looks = predictions(curves[:, index], best.x)
    fitted = weights @ shot_looks
    residuals = []
    for i, (anchor, value) in enumerate(zip(anchors, fitted)):
        mask = weights[i] > 0
        residuals.append({"pairs": anchor["uids"], "target": float(target[i]), "look_eff_mean": float(value),
                          "look_eff_min": float(shot_looks[mask].min()), "look_eff_max": float(shot_looks[mask].max()),
                          "phi_min": float(curves[mask, index].min()), "phi_max": float(curves[mask, index].max()),
                          "residual": float(value - target[i]), "tolerance": float(tolerance[i]),
                          "pass": bool(abs(value - target[i]) <= tolerance[i])})
    default_looks = np.array([G.look_eff(BASE_LOOK, float(p)) for p in curves[:, 850]])
    default = [{"pairs": a["uids"], "look_eff_mean": float(value), "target": float(t), "residual": float(value - t)}
               for a, value, t in zip(anchors, weights @ default_looks, target)]
    for row in rows:
        values = predictions([s["phi"][index] for s in row["shots"]], best.x)
        row["fitted_look_mean"] = float(np.dot([s["weight"] for s in row["shots"]], values))
        row["fitted_look_range"] = [float(values.min()), float(values.max())]
        row["fitted_look_per_shot"] = values.tolist()
        if row["uid"] in selected:
            row["residual"] = row["fitted_look_mean"] - selected[row["uid"]]["target"]
    return {"status": "passed" if all(r["pass"] for r in residuals) else "failed",
            "fit": {"phi0": phi0, "phi1": phi1, "lambda": strength, "floor": floor,
                    "sat_threshold": float(THRESHOLDS[index]), "objective": float(best.fun),
                    "objective_definition": "maximum tolerance-normalized residual of time-weighted per-shot look; unique windows equal weight",
                    "optimizer_success": bool(best.success), "optimizer_message": str(best.message)},
            "residuals": residuals, "reference_defaults": default,
            "saturation_sensitivity": {"range": [0, 1], "step": 0.001,
                                       "role": "diagnostic scan only; fitted SAT_T remains the reference 0.85",
                                       "relaxation": "arbitrary monotone non-increasing look(phi) in [1,1.25], look(0)=1.25; preserve clip means >=1.23; minimize Barbie mean",
                                       "barbie_lower_bounds": lower_bounds.tolist(),
                                       "default_threshold_barbie_lower_bound": float(lower_bounds[850]),
                                       "best_barbie_lower_bound": float(lower_bounds.min()),
                                       "best_bound_threshold": float(THRESHOLDS[np.argmin(lower_bounds)]),
                                       "thresholds_not_excluded_by_relaxation": THRESHOLDS[lower_bounds <= target[barbie] + tolerance[barbie] + 1e-9].tolist()}}


def full_occupancy(pair):
    source = pair["source"]
    command, height = R.decode_command(source, pair["start"], pair["seconds"])
    command[command.index("-loglevel") + 1] = "info"
    command[command.index("-vf") + 1] += ",showinfo"
    frames = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="v4_full_occupancy_") as tmp:
        log = Path(tmp) / "decode.log"
        with log.open("wb") as errors:
            decoder = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
            try:
                size = R.WIDTH * height * 6
                while payload := decoder.stdout.read(size):
                    if len(payload) != size:
                        raise RuntimeError(f"{pair['uid']}: partial frame {len(frames)}")
                    rgb = np.frombuffer(payload, "<u2").reshape(3, height, R.WIDTH)[[2, 0, 1]]
                    rgb = rgb.transpose(1, 2, 0).astype(np.float64) / 65280.0
                    linear = np.clip(np.clip(rgb, 0, 1) ** 2.4 @ G.M709_TO_2020.T, 0, 1)
                    phi = G.occupancy(linear)
                    lit = int(np.count_nonzero(linear @ G.v3ref.weights() > 0.02))
                    frames.append({"frame": len(frames), "lit_pixels": lit,
                                   "saturated_pixels": int(round(phi * lit)), "phi": phi})
                    del rgb, linear, payload
                status = decoder.wait(timeout=30)
            except BaseException:
                decoder.kill()
                decoder.wait()
                raise
            finally:
                decoder.stdout.close()
        text = log.read_text(errors="replace")
        if status or not frames:
            raise RuntimeError(f"{pair['uid']}: decode exit {status}, frames {len(frames)}: {text[-2000:]}")
        stamps = {int(n): float(t) for n, t in re.findall(r"n:\s*(\d+)\s+pts:.*?pts_time:\s*([-+0-9.eE]+)", text)}
        if not all(i in stamps for i in range(len(frames))):
            raise RuntimeError(f"{pair['uid']}: missing source timestamps")
    cuts = sorted({0} | {round(t * source["fps"]) for t in source["cuts"]})
    groups = {}
    for frame in frames:
        stamp = stamps[frame["frame"]]
        if not -0.001 <= stamp < pair["seconds"] + 0.05:
            raise RuntimeError(f"{pair['uid']}: unexpected relative timestamp {stamp}")
        frame["source_seconds"] = pair["start"] + stamp
        frame["source_frame"] = round(frame["source_seconds"] * source["fps"])
        cut = cuts[int(np.searchsorted(cuts, frame["source_frame"], side="right") - 1)]
        frame["inventory_cut_frame"] = cut
        groups.setdefault(cut, []).append(frame)
    shots = []
    for cut, members in groups.items():
        lit = sum(f["lit_pixels"] for f in members)
        saturated = sum(f["saturated_pixels"] for f in members)
        shots.append({"inventory_cut_frame": cut, "first_frame": members[0]["source_frame"],
                      "last_frame": members[-1]["source_frame"], "frames": len(members),
                      "weight": len(members) / len(frames), "lit_pixels": lit, "saturated_pixels": saturated,
                      "phi": saturated / lit if lit else 0.0})
    return {"uid": pair["uid"], "source_path": source["path"], "start": pair["start"], "seconds": pair["seconds"],
            "width": R.WIDTH, "height": height, "command": command, "frame_count": len(frames),
            "frames": frames, "shots": shots, "seconds_elapsed": time.perf_counter() - started}


def full_certificate(preserve, barbie, config, output):
    clips = [full_occupancy(preserve), full_occupancy(barbie)]
    phi = [s["phi"] for clip in clips for s in clip["shots"]]
    weights = np.zeros((2, len(phi)))
    n = len(clips[0]["shots"])
    weights[0, :n] = [s["weight"] for s in clips[0]["shots"]]
    weights[1, n:] = [s["weight"] for s in clips[1]["shots"]]
    result, knots, matrix = monotone_bound(phi, weights, [0], 1, [1.23])
    report = {"config": config, "threshold": 0.85, "clips": clips,
              "method": "Every decoded frame at full review geometry; source timestamps from FFmpeg showinfo; inventory-cut segments; frame-count-weighted mean look",
              "preserve_minimum": 1.23, "barbie_target": 1.15, "barbie_tolerance": 0.01,
              "barbie_mean_lower_bound": float(result.fun), "rules_out_requested_fit": bool(result.fun > 1.16),
              "knots": knots.tolist(), "relaxed_look_values": result.x.tolist(),
              "relaxed_clip_means": (matrix @ result.x).tolist(),
              "inequality_duals": result.ineqlin.marginals.tolist(),
              "lower_bound_duals": result.lower.marginals.tolist(), "upper_bound_duals": result.upper.marginals.tolist()}
    C.atomic_write(output / "full-frame-certificate.json", json.dumps(report, indent=1))
    print(json.dumps({"preserve": preserve["uid"], "frames": [c["frame_count"] for c in clips],
                      "barbie_mean_lower_bound": report["barbie_mean_lower_bound"],
                      "rules_out_requested_fit": report["rules_out_requested_fit"]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("G:/state-aware"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--sample-every", type=int, default=12)
    parser.add_argument("--certificate-pair")
    args = parser.parse_args()
    if args.sample_every < 1:
        parser.error("--sample-every must be positive")
    R.FFMPEG = args.ffmpeg
    inventory = json.loads((args.root / "inventory-v2.json").read_text())
    train = set(json.loads((Path(__file__).parent / "split.json").read_text())["train"])
    pairs = C.load_pairs(args.root, ROUNDS, inventory, train)
    inventory_by_path = {str(Path(s["path"])).lower(): s for s in inventory["sources"]}
    for pair in pairs:
        known = inventory_by_path[str(Path(pair["source"]["path"])).lower()]
        pair["source"] = {**pair["source"], "cuts": known["cuts"]}
    sources = [s for s in inventory["sources"] if s["title"] == "barbie" and s["role"] == "sdr"
               and "Full Trailer" in Path(s["path"]).name]
    if len(sources) != 1:
        raise ValueError(f"Expected one Barbie Full Trailer source, found {len(sources)}")
    pairs.append({"uid": "anchor/barbie44", "source": sources[0], "start": 44.56, "seconds": 10.0})
    selected = targets(args.root, pairs)
    revision = subprocess.run(["git", "-C", str(MATHS), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    config = {"reference_sha256": C.sha256(G.__file__), "reference_path": str(Path(G.__file__).resolve()),
              "formation_reference_sha256": C.sha256(G.v3ref.__file__),
              "formation_reference_path": str(Path(G.v3ref.__file__).resolve()),
              "inventory_sha256": C.sha256(args.root / "inventory-v2.json"),
              "ffmpeg_sha256": C.sha256(args.ffmpeg), "maths_revision": revision,
              "sample_every": args.sample_every, "thresholds": THRESHOLDS.tolist(), "source_scale": 65280,
              "reference_render_spatial_stride": 4,
              "sampling": "stride plus midpoint of each inventory-cut segment; rounded source-frame mapping"}
    args.output.mkdir(parents=True, exist_ok=True)
    if args.certificate_pair:
        if args.certificate_pair not in selected or selected[args.certificate_pair]["target"] != BASE_LOOK:
            parser.error("--certificate-pair must have an explicit 1.25 preference")
        preserve = next(p for p in pairs if p["uid"] == args.certificate_pair)
        certificate_config = {**config, "sample_every": 1, "thresholds": [0.85],
                              "reference_render_spatial_stride": None, "sampling": "all decoded frames"}
        full_certificate(preserve, pairs[-1], certificate_config, args.output)
        return 0
    (args.output / "windows").mkdir(exist_ok=True)
    records, rows = {}, []
    for number, pair in enumerate(pairs, 1):
        signature, _ = C.window_signature(pair, config)
        if signature in records:
            record, state = records[signature], "shared"
        else:
            record, state = measure(pair, args.sample_every, config, args.output)
            records[signature] = record
        rows.append({"uid": pair["uid"], "source_path": pair["source"]["path"], "start": pair["start"],
                     "seconds": pair["seconds"], "signature": signature, "sample_count": record["sample_count"],
                     "pooled_phi": record["pooled_phi"], "mean_frame_phi": record["mean_frame_phi"], "shots": record["shots"],
                     "reference_proxy_out709_mean": record["reference_proxy_out709_mean"]})
        print(f"{number}/{len(pairs)} {pair['uid']} {state} phi={record['pooled_phi'][850]:.6f}", flush=True)
    report = {"config": config, "aggregation": "source-lit-pixel occupancy within inventory-cut segments; time-weighted per-shot look over each review window",
              "gamut_diagnostic": "F-only Python reference on stride-4 source grid; no native JD4/video parity claim",
              "barbie_usage": "explicit user calibration anchor, not held-out validation", "targets": selected,
              "pair_count": len(rows), "unique_window_count": len(records),
              "sample_count": sum(r["sample_count"] for r in records.values()), "rows": rows, **fit(rows, selected)}
    C.atomic_write(args.output / "fit.json", json.dumps(report, indent=1))
    summary = {k: report[k] for k in ("status", "fit", "residuals", "pair_count", "unique_window_count", "sample_count")}
    summary["saturation_sensitivity"] = {k: v for k, v in report["saturation_sensitivity"].items()
                                         if k not in ("barbie_lower_bounds", "thresholds_not_excluded_by_relaxation")}
    print(json.dumps(summary, indent=1), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
