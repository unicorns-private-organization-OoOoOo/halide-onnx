"""Observer effects of the native v4 formation (D>J>V) against v3 (D>J>F) on the six #24/#25/#28 calibration windows.

python -B v4_observe.py --stream state_aware_stream.exe --baseline-stream OLD_state_aware_stream.exe --work DIR
                        --probe v4_probe.exe [--every 8] [--output observe.json]
Serial: one decode and one stream process at a time."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import v4_parity as P  # noqa: E402
import render_ab as R  # noqa: E402
import stages as S  # noqa: E402

v3ref = P.v3ref
ptw = P.ptw
assert Path(v3ref.__file__).resolve().is_relative_to(P.ROOT / "ext/maths"), v3ref.__file__
M709_2020 = np.array([[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]])
CLIPS = (("spider-man_across_the_spider-verse", 12.88, "shadows"),
         ("spider-man_across_the_spider-verse", 102.83, "shadows"),
         ("a_minecraft_movie", 80.5, "whites"),
         ("the_hunger_games_sunrise_on_the_reaping", 17.27, "whites"),
         ("the_hunger_games_sunrise_on_the_reaping", 71.03, "skies"),
         ("nocturne", 75.28, "skies"))
ORDERS = {"v3": "D>J>F", "v4": "D>J>V"}
LOOKS = (1.25, 1.5)


def find_source(title, start):
    for key in ("calib2", "calib3"):
        plan = json.loads(Path(json.loads(Path(f"G:/state-aware/{key}/key.json").read_text())["plan"]).read_text())
        for pair in plan["pairs"]:
            if pair["source"]["title"] == title and abs(float(pair["start"]) - start) < 0.01:
                return pair["source"], float(plan["seconds"])
    raise KeyError((title, start))


def decode(source, start, seconds, raw):
    command, height = R.decode_command(source, start, seconds)
    with open(raw, "wb") as out:
        subprocess.run(command, stdout=out, stderr=subprocess.DEVNULL, check=True)
    return height


def source_linear(chunk, height):
    g, b, r = np.frombuffer(chunk, "<u2").reshape(3, height, R.WIDTH).astype(np.float64) / S.SWSCALE_FULL_SCALE
    rgb = np.clip(np.stack([r, g, b], -1), 0, 1) ** 2.4
    return rgb @ M709_2020.T


def run_stream(exe, raw, height, order, look, every, fixes="ptw,taper,sky", policy="shot", log=None, digest=None):
    size = R.WIDTH * height * 6
    cmd = [str(exe), str(R.WIDTH), str(height), order, "1.6", "4", "1", str(look), "700"]
    if order.endswith("V"):
        cmd += [fixes, policy] + ([str(log)] if log else [])
    frames = []
    with open(raw, "rb") as src:
        proc = subprocess.Popen(cmd, stdin=src, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        i = 0
        while len(chunk := proc.stdout.read(size)) == size:
            if digest is not None:
                digest.update(chunk)
            if i % every == 0:
                g, b, r = np.frombuffer(chunk, "<u2").reshape(3, height, R.WIDTH) >> 6
                frames.append(np.stack([R.PQ_NITS[r], R.PQ_NITS[g], R.PQ_NITS[b]], -1)[::2, ::2].astype(np.float32))
            i += 1
        proc.wait()
    if proc.returncode:
        raise RuntimeError(f"{cmd} exit {proc.returncode}")
    return frames


def masks(x):
    y, z = v3ref.deviation(x)
    p1, p2 = v3ref.plane_coord(z)
    g1, g2 = v3ref.prefilter_plane(p1, p2)
    s = np.hypot(g1, g2)
    s0 = np.linalg.norm(z, axis=-1)
    wide = v3ref.wide_sector(p1, p2)
    nw = P.gated.smoothstep(0.6, 0.9, y) * (1 - P.gated.smoothstep(0.02, 0.08, s))
    sky = (1 - P.gated.smoothstep(0.12, 0.30, s0)) * P.gated.smoothstep(0.35, 0.60, y) * (1 - wide)
    core = v3ref.sky_pastel_weight(x)
    return {"nw": (nw > 0.5)[::2, ::2], "sky": (sky > 0.5)[::2, ::2], "core": (core >= 0.5)[::2, ::2],
            "z": z[::2, ::2]}


def luma(o):
    return o.astype(np.float64) @ v3ref.weights()


def tint(o):
    y = luma(o)
    return np.linalg.norm(o / np.maximum(y, 1e-9)[..., None] - 1.0, axis=-1)


def chroma_hue(o, z_in):
    _, z_out = v3ref.deviation(o.astype(np.float64) / 203.0)
    gain = np.linalg.norm(z_out, axis=-1) / np.maximum(np.linalg.norm(z_in, axis=-1), 1e-9)
    cos = np.sum(z_in * z_out, -1) / np.maximum(np.linalg.norm(z_in, axis=-1) * np.linalg.norm(z_out, axis=-1), 1e-12)
    return gain, np.degrees(np.arccos(np.clip(cos, -1, 1)))


def clip_metrics(srcs, out):
    m = {}
    for v in ORDERS:
        lift, nwt = [], {lk: [] for lk in LOOKS}
        gain, hue = {lk: [] for lk in LOOKS}, {lk: [] for lk in LOOKS}
        core_gain, core_hue = {lk: [] for lk in LOOKS}, {lk: [] for lk in LOOKS}
        for k, src in enumerate(srcs):
            o125, o15 = out[(v, 1.25)][k], out[(v, 1.5)][k]
            band = luma(out[("v3", 1.25)][k]) < 5.0
            if band.sum() > 100:
                lift.append(o15.max(-1)[band] - o125.max(-1)[band])
            for lk in LOOKS:
                o = out[(v, lk)][k]
                if src["nw"].sum() > 100:
                    nwt[lk].append(tint(o)[src["nw"]])
                if src["sky"].sum() > 100:
                    g, h = chroma_hue(o, src["z"])
                    gain[lk].append(g[src["sky"]])
                    hue[lk].append(h[src["sky"]])
                if src["core"].sum() > 100:
                    g, h = chroma_hue(o, src["z"])
                    core_gain[lk].append(g[src["core"]])
                    core_hue[lk].append(h[src["core"]])
        cat = lambda a: np.concatenate(a) if a else np.array([np.nan])
        lift = cat(lift)
        m[v] = {"shadow_dmaxch_mean": float(np.nanmean(lift)), "shadow_dmaxch_p95": float(np.nanpercentile(lift, 95)),
                "shadow_px": int(lift.size)}
        for lk in LOOKS:
            m[v][f"nearwhite_tint_{lk}"] = float(np.nanmean(cat(nwt[lk])))
            m[v][f"sky_gain_median_{lk}"] = float(np.nanmedian(cat(gain[lk])))
            m[v][f"sky_hue_p95_{lk}"] = float(np.nanpercentile(cat(hue[lk]), 95))
            m[v][f"sky_core_gain_median_{lk}"] = float(np.nanmedian(cat(core_gain[lk])))
            m[v][f"sky_core_hue_p95_{lk}"] = float(np.nanpercentile(cat(core_hue[lk]), 95))
            diffs = [np.abs(out[("v4", lk)][k] - out[("v3", lk)][k]).max(-1) for k in range(len(srcs))]
            m[v][f"v4_minus_v3_mean_nits_{lk}"] = float(np.mean([d.mean() for d in diffs]))
            m[v][f"apl_{lk}"] = float(np.mean([luma(out[(v, lk)][k]).mean() for k in range(len(srcs))]))
    src_nw = [tint(s["x"])[s["nw"]] for s in srcs if s["nw"].sum() > 100]
    m["source_nearwhite_tint"] = float(np.mean(np.concatenate(src_nw))) if src_nw else float("nan")
    return m


def white_stability(log):
    rows = np.loadtxt(log, ndmin=2)
    cut = rows[:, 1].astype(bool)
    def uvs(lms):
        return ptw.uv(lms @ ptw.M16i.T)
    res = {}
    for name, sl in (("per_frame", slice(2, 5)), ("shot", slice(7, 10))):
        uv = uvs(rows[:, sl])
        d = np.linalg.norm(np.diff(uv, axis=0), axis=-1)[~cut[1:]]
        res[name] = {"max_duv": float(d.max()) if d.size else 0.0, "p95_duv": float(np.percentile(d, 95)) if d.size else 0.0,
                     "conf_mean": float(rows[:, 6 if name == "per_frame" else 10].mean())}
    within = ~cut[1:]
    raw_log, held_log = np.log(rows[:, 2:5]), np.log(rows[:, 7:10])
    sw, ref_log = ptw.ShotWhite(), []
    for r, c in zip(rows, cut):
        ref_log.append(np.log(sw.update((r[2:5], float(r[5]), float(r[6])), cut=bool(c))[0]))
    ref_log = np.array(ref_log)
    for name, series in (("raw", raw_log), ("held_native", held_log), ("held_reference", ref_log)):
        d = np.abs(np.diff(series, axis=0)).max(1)[within]
        res[f"{name}_logLMS_step_max"] = float(d.max()) if d.size else 0.0
        res[f"{name}_logLMS_step_median"] = float(np.median(d)) if d.size else 0.0
    res["held_native_vs_reference_max_abs_logLMS"] = float(np.abs(held_log - ref_log).max())
    res["within_shot_steps"] = int(within.sum())
    res["cuts"] = int(cut.sum())
    res["fallback_frames"] = int((rows[:, 6] <= 0).sum())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--baseline-stream", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--output", default=None)
    ap.add_argument("--issues", default="shadows,whites,skies")
    ap.add_argument("--fixes", default="ptw,taper,sky")
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    report = []
    for title, start, issue in (c for c in CLIPS if c[2] in args.issues.split(",")):
        source, seconds = find_source(title, start)
        raw = work / "source.raw"
        height = decode(source, start, seconds, raw)
        size = R.WIDTH * height * 6
        srcs = []
        with open(raw, "rb") as f:
            i = 0
            while len(chunk := f.read(size)) == size:
                if i % args.every == 0:
                    x = source_linear(chunk, height)
                    srcs.append({**masks(x), "x": (203.0 * x[::2, ::2]).astype(np.float32)})
                    if i == 0:
                        frame = work / f"{title}_{start}_f0.f32"
                        P.write_planar(frame, x)
                i += 1
        out, row = {}, {"title": title, "start": start, "issue": issue, "frames": i, "height": height}
        for v, order in ORDERS.items():
            for lk in LOOKS:
                log = work / f"{title}_{start}_{lk}_shot.txt" if v == "v4" else None
                digest = hashlib.sha256() if (v == "v3" and lk == 1.25) else None
                out[(v, lk)] = run_stream(args.stream, raw, height, order, lk, args.every, fixes=args.fixes, log=log,
                                          digest=digest)
                if digest is not None:
                    base = hashlib.sha256()
                    run_stream(args.baseline_stream, raw, height, order, lk, 10 ** 9, digest=base)
                    row["v3_default_sha256_new"] = digest.hexdigest()
                    row["v3_default_sha256_baseline"] = base.hexdigest()
                    row["v3_default_byte_identical"] = digest.hexdigest() == base.hexdigest()
        row["metrics"] = clip_metrics(srcs, out)
        if issue == "whites" and "ptw" in args.fixes:
            row["white_stability_1.5"] = white_stability(work / f"{title}_{start}_1.5_shot.txt")
            res = P.probe(args.probe, P.read_planar(work / f"{title}_{start}_f0.f32", height, R.WIDTH, 3),
                          work / f"probe_{title}_{start}", 1.5, "ptw,taper,sky", 30)
            x0 = P.read_planar(work / f"{title}_{start}_f0.f32", height, R.WIDTH, 3)
            row["scene_white_parity_f0"] = P.white_parity(x0, res["white"])
            row["probe_ms"] = res["ms"]
        report.append(row)
        print(json.dumps(row), flush=True)
        raw.unlink(missing_ok=True)
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
