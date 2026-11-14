"""Loupe damage meters (docs/research/loupe-meters-protocol.md): preflight, detail-off baselines, per-render meters, aggregates."""
import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loupe_lint as L
import loupe_joint as J
import metrics as M
import render_ab as R
import render_calib2 as C
from loupe import title_group
from stages import WGT

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "cmake-build-director/loupe-meters"
SESSIONS = Path("G:/state-aware")
STREAM = ROOT / "cmake-build-director/bin/Release/state_aware_stream.exe"
CUT_PROBE = ROOT / "cmake-build-director/bin/Release/cut_probe.exe"
CVVDP_PY = Path("C:/converter-project/cvvdp-venv/Scripts/python.exe")
DISPLAY_CONFIG = ROOT / "cmake-build-director/cvvdp-rated/display_models.json"
THRESHOLDED = ("new_clipping", "shadow_crush", "skin_hue_drift", "skin_chroma_excess")
METER_KEYS = {"halo": "halo_overshoot_p99", "banding": "banding", "pumping": "pumping_max"}
SEED = 202611131
CUT_THRESHOLD = 0.45


def below_normal():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def setup_paths(ffmpeg):
    R.FFMPEG = ffmpeg
    R.STREAM = str(STREAM)


def key_of(rid):
    return rid.replace("/", "_")


def fmt(v):
    return "nan" if v is None else f"{v:.3f}"


def rated():
    rows = {}
    for name in J.EXPERIMENTS:
        key = json.loads((SESSIONS / name / "key/render.json").read_text())
        manifest = json.loads((SESSIONS / name / "manifest.json").read_text())
        files = {(s["id"], c["id"]): c["file"] for s in manifest["shots"] for c in s["candidates"]}
        verdicts = J.latest(SESSIONS / name / "ratings/critic.jsonl", lambda r: (r["shot_id"], r["candidate_id"]))
        for shot in key["shots"]:
            src = shot["source"]
            prov = shot.get("provenance") or {}
            cells = shot["cells"] if isinstance(shot["cells"], list) else list(shot["cells"].values())
            height = int(round(src["crop"][1] * 1920 / src["crop"][0] / 2)) * 2
            decode_cmd = (prov.get("decode_command") or shot.get("decode_command")
                          or prov.get("commands", {}).get("decode"))
            for cell in cells:
                row = verdicts.get((shot["id"], cell["candidate_id"]))
                if not row or row["verdict"] not in ("usable", "reject"):
                    continue
                setting = cell.get("setting", cell)
                cid = setting.get("id", cell.get("id"))
                cmd = (cell.get("commands") or prov.get("commands", {}).get(cid) or {}).get("stream")
                bf, amp = float(setting["budget_factor"]), float(setting["amp_max"])
                rid = f"{name}/{shot['id']}/{cell['candidate_id']}"
                if rid in rows:
                    rows[rid]["settings"].append([bf, amp])
                    rows[rid]["arms"].append(J.arm({"budget_factor": bf, "amp_max": amp}))
                    continue
                rows[rid] = dict(rid=rid, experiment=name, shot=shot["id"], candidate=cell["candidate_id"],
                                 source=src, verdict=row["verdict"],
                                 title=title_group(src.get("title_group") or src.get("title") or Path(src["path"]).name),
                                 file=str(SESSIONS / name / files[(shot["id"], cell["candidate_id"])]),
                                 issues=row.get("issues") or [], bf=bf, amp=amp, height=height,
                                 rate=src.get("rate") or prov.get("rate"),
                                 frames=src.get("frames") or prov.get("frames"), stream_cmd=cmd,
                                 decode_cmd=decode_cmd,
                                 seconds=float(src.get("seconds", 6.0)), settings=[[bf, amp]],
                                 arms=[J.arm({"budget_factor": bf, "amp_max": amp})])
    return [rows[rid] for rid in sorted(rows)]


def baseline_index(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["file"], []).append(r["rid"])
    return {file: {"name": key_of(rids[0]), "rids": rids} for file, rids in sorted(groups.items())}


def retry(fn):
    while True:
        try:
            return fn()
        except subprocess.TimeoutExpired:
            print("subprocess timeout, retrying", flush=True)


def decode_shot(rec, work, ffmpeg, ffprobe):
    rate = rec["rate"] or C.source_rate(ffprobe, rec["source"])
    if rec["decode_cmd"]:
        raw = work / "source.raw"
        def decode_once():
            with open(raw, "wb") as out:
                return subprocess.run([ffmpeg] + list(rec["decode_cmd"][1:]), stdout=out,
                                      stderr=subprocess.PIPE, timeout=600)
        p = retry(decode_once)
        if p.returncode:
            raise RuntimeError(f"decode exit {p.returncode}: {p.stderr.decode(errors='replace')[-500:]}")
        frames, rem = divmod(raw.stat().st_size, 1920 * rec["height"] * 6)
        if rem or not frames or (rec["frames"] and frames != rec["frames"]):
            raise RuntimeError(f"decode produced {frames} frames (+{rem} bytes), expected {rec['frames']}")
        return raw, rec["height"], frames, rate
    raw, height, frames, _ = C.decode_to_file(rec["source"], float(rec["source"]["start"]), rec["seconds"], rate, work)
    if height != rec["height"]:
        raise RuntimeError(f"decode height {height} != key height {rec['height']}")
    return raw, height, frames, rate


def render_one(raw, height, frames, rate, rec, name):
    out = WORK / "baselines" / f"{name}.mp4"
    if out.exists():
        return out
    work = WORK / "baselines" / "work" / name
    work.mkdir(parents=True, exist_ok=True)
    setting = {"emult": 1.0, "look": 1.25, "budget_factor": rec["bf"], "amp_max": rec["amp"]}
    if rec["stream_cmd"]:
        setting["emult"], setting["look"] = float(rec["stream_cmd"][6]), float(rec["stream_cmd"][7])
    C.ORDER = "V"
    cll, fall, _ = C.render_side(raw, height, frames, rate, setting, work / "base.hevc", work, name,
                                 white_log=work / "white.log")
    tmp = out.with_name(name + ".tmp.mp4")
    C.finish_side(work / "base.hevc", [cll, fall], rate, tmp)
    os.replace(tmp, out)
    shutil.rmtree(work)
    return out


def render_baseline(name, rec, ffmpeg, ffprobe):
    out = WORK / "baselines" / f"{name}.mp4"
    if out.exists():
        return out
    work = WORK / "baselines" / "work" / f"{name}_decode"
    work.mkdir(parents=True, exist_ok=True)
    raw, height, frames, rate = decode_shot(rec, work, ffmpeg, ffprobe)
    render_one(raw, height, frames, rate, rec, name)
    raw.unlink()
    shutil.rmtree(work)
    return out


def cambi(ffmpeg, dist, ref, log):
    feat = "name=cambi\\:full_ref=true\\:eotf=pq\\:enc_bitdepth=10"
    vf = (f"[0:v]format=yuv420p10le[d];[1:v]format=yuv420p10le[r];"
          f"[d][r]libvmaf=feature='{feat}':n_threads={min(8, os.cpu_count() or 1)}:log_fmt=json:log_path={log.name}")
    p = retry(lambda: subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(dist), "-i", str(ref),
                        "-lavfi", vf, "-f", "null", "-"], cwd=log.parent, capture_output=True, text=True, timeout=600))
    if p.returncode:
        raise RuntimeError(f"libvmaf exit {p.returncode}: {p.stderr[-500:]}")
    frames = json.loads(log.read_text())["frames"]
    diff = [f["metrics"]["cambi_full_reference"] for f in frames]
    nr = [f["metrics"]["cambi"] for f in frames]
    return {"banding": float(np.mean(diff)), "banding_max": float(np.max(diff)),
            "cambi_render": float(np.mean(nr)), "cambi_render_max": float(np.max(nr))}


VIS_DRIVER = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]);"
              "import loupe_regionmap as RM;"
              "RM.region_map(sys.argv[2], Path(sys.argv[3]), sys.argv[4], 'user_hdr_1000', Path(sys.argv[5]), False)")


def visibility(ffmpeg, render, baseline, key):
    work = WORK / "visibility" / key
    work.mkdir(parents=True, exist_ok=True)
    for tag, path in (("out", render), ("base", baseline)):
        link = work / f"{key}.{tag}.mp4"
        if not link.exists():
            try:
                os.link(path, link)
            except OSError:
                shutil.copyfile(path, link)
    retry(lambda: subprocess.run([str(CVVDP_PY), "-c", VIS_DRIVER, str(Path(__file__).resolve().parent), ffmpeg,
                    str(work), key, str(DISPLAY_CONFIG)], check=True, timeout=900))
    result = json.loads((work / f"{key}.regionmap.json").read_text())
    for tag in ("out", "base"):
        (work / f"{key}.{tag}.mp4").unlink(missing_ok=True)
    return result


def lint_height(rec):
    crop = rec["source"]["crop"]
    return int(round(L.W * crop[1] / crop[0] / 2)) * 2


def decode_pair(rec, baseline, ffmpeg, src):
    h, n = lint_height(rec), rec["frames"] or 144
    out = L.decode(ffmpeg, rec["file"], None, None, "bt2020", h, n)
    base = L.decode(ffmpeg, str(baseline), None, None, "bt2020", h, n)
    n = min(len(src), len(out), len(base))
    return src[:n], out[:n], base[:n]


def frame_meters(src, out, base, cuts):
    src01 = (src ** 2.4) @ L.M709_TO_2020.T
    y_out, y_base = L.pq_dec(out), L.pq_dec(base)
    p99, pmax = [], []
    for t in range(len(src)):
        masks = M.halo_masks(src01[t], 1 / 255)
        h = M.halo(M.pq_codes(y_out[t]), M.pq_codes(y_base[t]), masks["halo_zone"], masks["ring"])
        p99.append(h["halo_overshoot_p99"])
        pmax.append(h["halo_overshoot_max"])
    yl, ys = y_out @ WGT, 203.0 * (src01 @ WGT)
    ratio = yl.mean(axis=(1, 2)) / np.maximum(ys.mean(axis=(1, 2)), 1e-6)
    strength = {"strength_p999_stops": float(np.percentile(np.log2(np.maximum(yl, 1e-6) / 203.0), 99.9)),
                "strength_over203_fraction": float((yl > 203.0).mean()),
                "strength_mean_ratio": float(ratio.mean())}
    steps = np.abs(np.diff(np.log(np.maximum(ratio, 1e-6))))
    sm = ys.mean(axis=(1, 2))
    guard = np.abs(np.diff(sm)) / np.maximum(sm[:-1], 1e-6) > 0.05
    cutmask = np.zeros(len(src) - 1, bool)
    for c in cuts:
        if 1 <= c < len(src):
            cutmask[c - 1] = True
    keep = ~(guard | cutmask)
    return {"halo_overshoot_p99": float(np.nanmax(p99)), "halo_overshoot_max": float(np.nanmax(pmax)),
            "pumping_max": float(steps[keep].max()) if keep.any() else 0.0,
            "pumping_excluded_steps": int((~keep).sum()), **strength}


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def measure_one(rec, baseline, ffmpeg, cuts, src):
    rid = rec["rid"]
    print(f"  {rid} decode_pair", flush=True)
    src, out, base = decode_pair(rec, baseline, ffmpeg, src)
    corr = float(np.corrcoef(src.mean(axis=(1, 2, 3)), out.mean(axis=(1, 2, 3)))[0, 1])
    print(f"  {rid} lint", flush=True)
    lint = L.lint(src, out, skin=L.skin_mask(src))
    result = {"frames": len(src), "alignment_corr": corr,
              "fired": [r for r in lint["fired"] if r in THRESHOLDED], "lint_measures": lint["measures"]}
    print(f"  {rid} frame_meters", flush=True)
    result.update(frame_meters(src, out, base, cuts))
    print(f"  {rid} cambi", flush=True)
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        result.update(cambi(ffmpeg, rec["file"], baseline, Path(td) / "cambi.json"))
    print(f"  {rid} visibility", flush=True)
    vis = visibility(ffmpeg, rec["file"], baseline, key_of(rec["rid"]))
    result.update(region_p99=vis["region_p99"], region_max=vis["region_max"], jod=vis["jod"])
    return clean(result)


def maybe_delete_baseline(file, index):
    entry = index[file]
    if all((WORK / "measure" / f"{key_of(rid)}.json").exists() for rid in entry["rids"]):
        (WORK / "baselines" / f"{entry['name']}.mp4").unlink(missing_ok=True)


def source_cuts(src, work, tag):
    raw = work / f"{tag}.f32"
    raw.write_bytes(src.astype("<f4").tobytes())
    out = work / f"{tag}.cuts.txt"
    subprocess.run([str(CUT_PROBE), str(L.W), str(src.shape[1]), str(raw), str(out), "1"],
                   check=True, capture_output=True)
    rows = [l.split() for l in out.read_text().splitlines()]
    raw.unlink()
    out.unlink()
    return [int(f) for f, dh, ds in rows if int(f) >= 1 and max(float(dh), float(ds)) > CUT_THRESHOLD]


def preflight(args):
    rows = rated()
    index = baseline_index(rows)
    by_shot = {}
    for r in rows:
        by_shot.setdefault((r["experiment"], r["shot"]), []).append(r)
    (WORK / "baselines").mkdir(parents=True, exist_ok=True)
    (WORK / "preflight").mkdir(exist_ok=True)
    results = {}
    first = rows[0]
    try:
        with tempfile.TemporaryDirectory(dir=WORK) as td:
            m = cambi(args.ffmpeg, first["file"], first["file"], Path(td) / "cambi.json")
        results["cambi_pq_self"] = {"pass": m["banding_max"] == 0.0, "render": first["rid"], **m}
    except Exception as e:
        results["cambi_pq_self"] = {"pass": False, "error": str(e)}
    try:
        base = render_baseline(index[first["file"]]["name"], first, args.ffmpeg, args.ffprobe)
        h, n = lint_height(first), first["frames"] or 144
        src = L.decode(args.ffmpeg, first["source"]["path"], float(first["source"]["start"]),
                       first["source"]["crop"], "bt709", h, n)
        bframes = L.decode(args.ffmpeg, str(base), None, None, "bt2020", h, n)
        src01 = (src[:len(bframes)] ** 2.4) @ L.M709_TO_2020.T
        q = M.pq_codes(L.pq_dec(bframes))
        masks = M.halo_masks(src01[0], 1 / 255)
        halo = M.halo(q[0], q[0], masks["halo_zone"], masks["ring"])["halo_overshoot_p99"]
        vis = visibility(args.ffmpeg, base, base, "preflight_self")
        results["baseline_self"] = {"pass": halo == 0.0 and vis["region_p99"] == 0.0 and vis["region_max"] == 0.0,
                                    "render": first["rid"], "halo_p99": halo,
                                    "region_p99": vis["region_p99"], "region_max": vis["region_max"]}
    except Exception as e:
        results["baseline_self"] = {"pass": False, "error": str(e)}
    cuts, failures = {}, []
    for (exp, shot), rs in sorted(by_shot.items()):
        r = rs[0]
        h, n = lint_height(r), r["frames"] or 144
        src = L.decode(args.ffmpeg, r["source"]["path"], float(r["source"]["start"]), r["source"]["crop"], "bt709", h, n)
        out = L.decode(args.ffmpeg, r["file"], None, None, "bt2020", h, n)
        n = min(len(src), len(out))
        sm, om = src[:n].mean(axis=(1, 2, 3)), out[:n].mean(axis=(1, 2, 3))
        lags = {d: float(np.corrcoef(sm[max(0, d):n + min(0, d)], om[max(0, -d):n - max(0, d)])[0, 1]) for d in range(-2, 3)}
        corr, best = lags[0], max(lags, key=lags.get)
        if best != 0 and corr < 0.98:
            failures.append({"shot": f"{exp}/{shot}", "corr": corr, "best_lag": best})
        found = source_cuts(src[:n], WORK / "preflight", f"{exp}_{shot}")
        cuts[f"{exp}/{shot}"] = {"cuts": found, "count": len(found), "frames": n, "alignment_corr": corr, "best_lag": best}
        print(f"shot {exp}/{shot} corr {corr:.4f} cuts {len(found)}", flush=True)
    (WORK / "cuts.json").write_text(json.dumps(cuts, indent=1))
    results["alignment"] = {"pass": not failures, "clips": len(by_shot), "failures": failures}
    results["cut_counts"] = {"pass": len(cuts) == len(by_shot), "shots": len(cuts)}
    (WORK / "preflight.json").write_text(json.dumps(clean(results), indent=1))
    for name, r in results.items():
        print(f"{'PASS' if r['pass'] else 'FAIL'} {name}", flush=True)
    return all(r["pass"] for r in results.values())


def render(args):
    below_normal()
    setup_paths(args.ffmpeg)
    rows = rated()
    index = baseline_index(rows)
    (WORK / "baselines").mkdir(parents=True, exist_ok=True)
    shots = {}
    for r in rows:
        shots.setdefault((r["experiment"], r["shot"]), {})[r["file"]] = r
    items = sorted(shots.items())
    done = 0
    for i, ((exp, shot), by_file) in enumerate(items):
        if i % args.shards != args.shard:
            continue
        recs = sorted(by_file.values(), key=lambda r: r["rid"])
        names = [index[r["file"]]["name"] for r in recs]
        if all((WORK / "baselines" / f"{n}.mp4").exists() for n in names):
            continue
        work = WORK / "baselines" / "work" / f"{exp}_{shot}"
        work.mkdir(parents=True, exist_ok=True)
        raw, height, frames, rate = decode_shot(recs[0], work, args.ffmpeg, args.ffprobe)
        for r, n in zip(recs, names):
            render_one(raw, height, frames, rate, r, n)
            done += 1
            print(f"baseline {done} shot {i + 1}/{len(items)} {exp}/{shot} {n}", flush=True)
        raw.unlink()
        shutil.rmtree(work)
    (WORK / "baselines" / "index.json").write_text(json.dumps(index, indent=1))


def measure(args):
    below_normal()
    setup_paths(args.ffmpeg)
    rows = rated()
    if not (WORK / "baselines" / "index.json").exists():
        raise RuntimeError("baselines/index.json missing; run render first")
    if not (WORK / "cuts.json").exists():
        raise RuntimeError("cuts.json missing; run preflight first (cut counts before pumping)")
    index = json.loads((WORK / "baselines" / "index.json").read_text())
    cuts = json.loads((WORK / "cuts.json").read_text())
    (WORK / "measure").mkdir(exist_ok=True)
    shots = {}
    for r in rows:
        shots.setdefault((r["experiment"], r["shot"]), []).append(r)
    items = sorted(shots.items())
    done = 0
    for i, ((exp, shot), rs) in enumerate(items):
        if i % args.shards != args.shard:
            continue
        if all((WORK / "measure" / f"{key_of(r['rid'])}.json").exists() for r in rs):
            continue
        h, n = lint_height(rs[0]), rs[0]["frames"] or 144
        print(f"shot {exp}/{shot} src decode", flush=True)
        src = L.decode(args.ffmpeg, rs[0]["source"]["path"], float(rs[0]["source"]["start"]),
                       rs[0]["source"]["crop"], "bt709", h, n)
        for r in rs:
            outp = WORK / "measure" / f"{key_of(r['rid'])}.json"
            if outp.exists():
                continue
            baseline = WORK / "baselines" / f"{index[r['file']]['name']}.mp4"
            if not baseline.exists():
                raise RuntimeError(f"baseline missing for {r['rid']}; run render first")
            d = measure_one(r, baseline, args.ffmpeg, cuts[f"{exp}/{shot}"]["cuts"], src)
            d.update(rid=r["rid"], title=r["title"], experiment=r["experiment"], shot=r["shot"],
                     candidate=r["candidate"], verdict=r["verdict"], issues=r["issues"], settings=r["settings"],
                     budget_factor=r["bf"], amp_max=r["amp"], file=r["file"], baseline=str(baseline))
            tmp = outp.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1))
            os.replace(tmp, outp)
            maybe_delete_baseline(r["file"], index)
            done += 1
            print(f"measure {done} shot {i + 1}/{len(items)} {r['rid']} fired={d['fired']} halo={fmt(d['halo_overshoot_p99'])} "
                  f"banding={fmt(d['banding'])} pumping={fmt(d['pumping_max'])}", flush=True)


def classify(rows):
    by_shot = {}
    for r in rows:
        by_shot.setdefault((r["experiment"], r["shot"]), []).append(r)

    def dimmer(a, b):
        return a[0] <= b[0] and a[1] <= b[1] and a != b

    def any_dimmer(ra, rb):
        return any(dimmer(x, y) for x in ra["settings"] for y in rb["settings"])

    cls = {}
    for r in rows:
        if r["verdict"] == "usable":
            cls[r["rid"]] = "usable"
            continue
        usable = [o for o in by_shot[(r["experiment"], r["shot"])] if o["verdict"] == "usable"]
        cls[r["rid"]] = ("too_dim" if any(any_dimmer(r, o) for o in usable) else
                         "overshoot" if any(any_dimmer(o, r) for o in usable) else "undetermined")
    return cls


def false_alarms(rows, cls, data):
    usable = [r for r in rows if cls[r["rid"]] == "usable" and r["rid"] in data]
    titles = sorted({r["title"] for r in usable})
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(titles), (10000, len(titles)))
    out = {}
    for meter in THRESHOLDED:
        flags = {r["rid"]: meter in data[r["rid"]]["fired"] for r in usable}
        k = np.array([sum(flags[r["rid"]] for r in usable if r["title"] == t) for t in titles])
        n = np.array([sum(r["title"] == t for r in usable) for t in titles])
        frac = k[draws].sum(1) / n[draws].sum(1)
        lo, hi = np.quantile(frac, [0.025, 0.975])
        out[meter] = {"fraction": sum(flags.values()) / len(usable), "ci95": [float(lo), float(hi)],
                      "pass": bool(hi <= 0.10), "n": len(usable)}
    return out


def strength_fit(rows, cls, data):
    import torch
    ids = {r["rid"] for r in rows if cls[r["rid"]] in ("usable", "too_dim") and r["rid"] in data}
    features = {}
    for r in rows:
        if r["rid"] not in ids:
            continue
        d = data[r["rid"]]
        features[r["rid"]] = {"title": r["title"], "arms": r["arms"],
                              "mean": [d["strength_p999_stops"], d["strength_over203_fraction"], d["strength_mean_ratio"]],
                              "max": []}
    minimal = {rid: {"title": r["title"]} for rid, r in J.inventory()[0].items()}
    decs = [d for d in J.decisions(minimal) if d["kind"] == "usable" and d["ids"][0] in ids]
    design = J.Design(features, decs)
    torch.set_num_threads(1)
    titles = sorted({d["title"] for d in decs})
    folds = {}
    for t in titles:
        train = [d for d in design.decs if d["title"] != t]
        held = [d for d in design.decs if d["title"] == t]
        folds[t] = {}
        for m in ("A", "AL", "L"):
            lam = J.select_lambda(design, train, m)
            folds[t][m] = {"lambda": lam, "nll": J.title_score(J.fit(design, train, m, lam), held)["overall"]}
        print(f"strength fold {t} " + " ".join(f"{m}={folds[t][m]['nll']:.3f}" for m in ("A", "AL", "L")), flush=True)
    comp = {f"{a}-{b}": J.bootstrap([folds[t][a]["nll"] - folds[t][b]["nll"] for t in titles], SEED, 0.95)
            for a, b in (("AL", "A"), ("L", "A"))}
    return {"n_renders": len(ids), "folds": folds, "comparisons": comp, "pass": bool(comp["AL-A"]["hi"] < 0)}


def distributions(rows, cls, data):
    usable = [data[r["rid"]] for r in rows if cls[r["rid"]] == "usable" and r["rid"] in data]

    def stats(vals):
        vals = np.asarray(vals, float)
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            return None
        return {"n": int(vals.size), "median": float(np.median(vals)),
                "p90": float(np.percentile(vals, 90)), "max": float(vals.max())}

    return {meter: {"all": stats([d[key] for d in usable]),
                    "visible": stats([d[key] for d in usable if (d["region_p99"] or 0) > 0])}
            for meter, key in METER_KEYS.items()}


def case_studies(rows, cls, data):
    cases = [r for r in rows if r["rid"] in data and
             (cls[r["rid"]] in ("overshoot", "undetermined") or r["issues"] or r["shot"] == "v10")]
    listed = []
    for r in cases:
        d = data[r["rid"]]
        listed.append({"rid": r["rid"], "class": cls[r["rid"]], "issues": r["issues"], "fired": d["fired"],
                       **{k: d[k] for k in ("halo_overshoot_p99", "banding", "pumping_max", "strength_p999_stops",
                                            "strength_over203_fraction", "strength_mean_ratio",
                                            "region_p99", "region_max", "jod")},
                       "lint": {k: d["lint_measures"].get(k) for k in
                                ("near_peak_fraction", "shadow_crush", "skin_hue_shift", "skin_hue_block_worst",
                                 "skin_chroma_block_worst")}})
    silent = {m: not any(m in data[r["rid"]]["fired"] for r in cases) for m in THRESHOLDED}
    for meter, key in METER_KEYS.items():
        silent[meter] = not any((data[r["rid"]][key] or 0) > 0 for r in cases)
    return {"cases": listed, "silent_meters": [m for m, s in silent.items() if s]}


def analyze(args):
    rows = rated()
    data = {}
    for r in rows:
        p = WORK / "measure" / f"{key_of(r['rid'])}.json"
        if p.exists():
            data[r["rid"]] = json.loads(p.read_text())
    missing = [r["rid"] for r in rows if r["rid"] not in data]
    if missing:
        raise RuntimeError(f"{len(missing)} renders unmeasured, e.g. {missing[:3]}; run measure first")
    cls = classify(rows)
    counts = {c: sum(v == c for v in cls.values()) for c in ("usable", "too_dim", "overshoot", "undetermined")}
    frozen = {"usable": (44, None), "too_dim": (44, 11), "overshoot": (3, 3), "undetermined": (1, 1)}
    for c, (n, t) in frozen.items():
        titles = len({r["title"] for r in rows if cls[r["rid"]] == c})
        if counts[c] != n or (t is not None and titles != t):
            raise RuntimeError(f"class {c}: {counts[c]} renders / {titles} titles, protocol froze {n} / {t}")
    summary = {"protocol": "docs/research/loupe-meters-protocol.md", "counts": counts,
               "visibility_gate": "region_p99 > 0 (ColorVideoVDP raw render-vs-baseline difference)",
               "analysis1_false_alarms": false_alarms(rows, cls, data),
               "analysis2_strength": strength_fit(rows, cls, data),
               "analysis3_distributions": distributions(rows, cls, data),
               "analysis4_case_studies": case_studies(rows, cls, data)}
    (WORK / "summary.json").write_text(json.dumps(clean(summary), indent=1))
    print("class counts:", counts)
    print("analysis 1: false alarms on usable (pass = CI upper <= 10%)")
    for m, v in summary["analysis1_false_alarms"].items():
        print(f"  {m:20s} {v['fraction']:.3f} CI [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] {'PASS' if v['pass'] else 'FAIL'}")
    a2 = summary["analysis2_strength"]
    print(f"analysis 2: strength ({a2['n_renders']} renders, pass = AL-A CI below 0)")
    for k, v in a2["comparisons"].items():
        print(f"  {k:6s} {v['mean']:+.4f} CI [{v['lo']:+.4f}, {v['hi']:+.4f}]")
    print(f"  verdict: {'PASS' if a2['pass'] else 'FAIL'}")
    print("analysis 3: unthresholded meters on usable (all / visibility-gated)")
    for m, v in summary["analysis3_distributions"].items():
        for scope in ("all", "visible"):
            s = v[scope]
            print(f"  {m:8s} {scope:7s} " + (f"med {s['median']:.3f} p90 {s['p90']:.3f} max {s['max']:.3f} n={s['n']}" if s else "no samples"))
    a4 = summary["analysis4_case_studies"]
    print("analysis 4: case studies")
    for c in a4["cases"]:
        print(f"  {c['rid']:28s} {c['class']:12s} fired={c['fired']} halo={fmt(c['halo_overshoot_p99'])} "
              f"banding={fmt(c['banding'])} pumping={fmt(c['pumping_max'])} region_p99={fmt(c['region_p99'])}")
    print("  silent on all cases:", a4["silent_meters"] or "none")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("preflight", "render", "measure", "analyze"))
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    p.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.stage == "preflight":
        setup_paths(args.ffmpeg)
        sys.exit(0 if preflight(args) else 1)
    elif args.stage == "render":
        render(args)
    elif args.stage == "measure":
        measure(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
