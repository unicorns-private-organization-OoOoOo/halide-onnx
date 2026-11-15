"""Loupe synthetic damage injection (docs/research/loupe-synthetic-damage-protocol.md): preflight, generate, measure, analyze."""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loupe_lint as L
import loupe_meters as LM
import loupe_joint as J
import loupe as LP
import metrics as M
import loupe_structure as S
from stages import WGT

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "cmake-build-director/loupe-damage"
METERS_WORK = ROOT / "cmake-build-director/loupe-meters"
PEAK = 1000.0
SEED = 202611151
JOD_GATE = 9.6
REGION_GATE = 0.05
LOCAL = ("halo", "banding", "skin_hue", "skin_chroma")
FAMILIES = LOCAL + ("new_clipping", "shadow_crush")
LEVELS = {"halo": [0, 2, 4, 8, 16], "banding": [10, 8, 7, 6, 5], "skin_hue": [0, 2, 4, 8, 16],
          "skin_chroma": [1.0, 1.1, 1.2, 1.45, 1.8], "new_clipping": [None, 0.0005, 0.002, 0.005, 0.01],
          "shadow_crush": [1.0, 0.8, 0.6, 0.4, 0.2]}
TARGET = {"halo": "halo", "banding": "banding", "skin_hue": "skin_hue_drift",
          "skin_chroma": "skin_chroma_excess", "new_clipping": "new_clipping", "shadow_crush": "shadow_crush"}
SKIN_FAMILIES = ("skin_hue", "skin_chroma")
IDX = J.FRAMES
NFRAMES = len(IDX)


def setup(ffmpeg):
    LM.setup_paths(ffmpeg)
    LM.WORK = WORK


def shots():
    groups = {}
    for r in LM.rated():
        groups.setdefault((r["experiment"], r["shot"]), []).append(r)
    return [(f"{exp}_{shot}", sorted(rs, key=lambda r: r["rid"])) for (exp, shot), rs in sorted(groups.items())]


def sampled_cuts(cuts):
    return [t + 1 for t in range(NFRAMES - 1) if any(IDX[t] < c <= IDX[t + 1] for c in cuts)]


def codes_view(raw, height, frames):
    return np.frombuffer(raw, "<u2").reshape(frames, 3, height, 1920)


def frame_codes(view, t):
    return view[t][[2, 0, 1]].transpose(1, 2, 0).astype(np.float32) / 65535.0


def codes_to_raw(codes):
    return np.rint(codes[..., [1, 2, 0]].transpose(2, 0, 1) * 65535.0).astype("<u2").tobytes()


def clean_render(rec, ffmpeg, ffprobe, need_raw=False):
    key = LM.key_of(rec["rid"])
    clean = WORK / "clean" / f"{key}.mp4"
    if clean.exists() and not need_raw:
        return clean, None, rec["height"], NFRAMES
    work = WORK / "clean" / "work" / key
    work.mkdir(parents=True, exist_ok=True)
    raw_path, height, frames, _ = LM.decode_shot(rec, work, ffmpeg, ffprobe)
    fb = 1920 * height * 6
    if frames <= max(IDX):
        raise RuntimeError(f"{key}: decode produced {frames} frames, need {max(IDX) + 1}")
    chunks = []
    with open(raw_path, "rb") as f:
        for i in IDX:
            f.seek(i * fb)
            chunks.append(f.read(fb))
    raw = b"".join(chunks)
    raw_path.unlink()
    data = S.run_stream(str(LM.STREAM), raw, height, "D>J>V", rec["bf"], rec["amp"],
                        WORK / "clean" / f"{key}.stream.log")
    del raw, chunks
    if len(data) != NFRAMES * fb:
        raise RuntimeError(f"{key}: stream returned {len(data)} bytes for {NFRAMES} frames")
    if not clean.exists():
        S.encode(ffmpeg, data, height, clean)
    shutil.rmtree(work)
    return clean, data, height, NFRAMES


def build_masks(view, frames):
    stacks = {k: [] for k in ("halo_zone", "ring", "flat", "shadow")}
    for t in range(frames):
        x = L.pq_dec(frame_codes(view, t)) / 203.0
        hm, sm = M.halo_masks(x, 1 / 255), M.source_masks(x, 1 / 255)
        for k in ("halo_zone", "ring"):
            stacks[k].append(hm[k])
        for k in ("flat", "shadow"):
            stacks[k].append(sm[k])
    return {k: np.stack(v) for k, v in stacks.items()}


def skin_upsampled(skin, height):
    return np.stack([cv2.resize(m.astype(np.uint8), (1920, height),
                                interpolation=cv2.INTER_NEAREST).astype(bool) for m in skin])


def inject_frame(family, val, codes, mk, skin):
    if family == "halo":
        q = codes * 1023.0
        lum = q @ WGT
        sign = np.sign(lum - nd.gaussian_filter(lum, 2.0))
        q2 = q + (val * sign * mk["halo_zone"])[..., None]
        hi = 1023.0 * L.pq_enc(PEAK)
        clamped = int(((q2 < 0) | (q2 > hi)).sum())
        c2 = np.clip(q2, 0, hi) / 1023.0
        p99 = M.halo(M.pq_codes(L.pq_dec(c2)), M.pq_codes(L.pq_dec(codes)),
                     mk["halo_zone"], mk["ring"])["halo_overshoot_p99"]
        return c2, 0.0 if not np.isfinite(p99) else float(p99), 1, clamped
    if family == "banding":
        step = float(2 ** (10 - int(val)))
        q = codes * 1023.0
        q2 = np.where(mk["flat"][..., None], np.round(q / step) * step, q)
        clamped = int(((q2 < 0) | (q2 > 1023)).sum())
        q2 = np.clip(q2, 0, 1023)
        d = np.abs(q2 - q)[mk["flat"]]
        return q2 / 1023.0, float(d.sum()), int(d.size), clamped
    nits = L.pq_dec(codes)
    if family == "skin_hue":
        n2 = LP.ictcp_hue_rotate(nits, val, skin)
    elif family == "skin_chroma":
        n2 = nits.copy()
        if skin.any():
            v = LP.rgb_to_ictcp(nits[skin])
            v[:, 1:] *= val
            n2[skin] = LP.ictcp_to_rgb(v)
    elif family == "new_clipping":
        y = nits @ WGT
        k = max(1, int(round(val * y.size)))
        hit = np.zeros(y.size, bool)
        hit[np.argpartition(y.ravel(), -k)[-k:]] = True
        hit = hit.reshape(y.shape)
        n2 = nits.copy()
        n2[hit] *= (PEAK / np.maximum(y[hit], 1e-12))[..., None]
    else:
        n2 = nits.copy()
        n2[mk["shadow"]] *= val
    clamped = int(((n2 < 0) | (n2 > PEAK)).sum())
    n2 = np.clip(n2, 0, PEAK)
    if family == "new_clipping":
        return L.pq_enc(n2), float(hit.sum()), int(hit.size), clamped
    s0, s1 = L.ictcp(nits), L.ictcp(n2)
    c0 = np.hypot(s0[..., 1], s0[..., 2])
    if family == "skin_hue":
        m = skin & (c0 > 1e-6)
        d = np.degrees(np.angle(np.exp(1j * (np.arctan2(s1[..., 2][m], s1[..., 1][m])
                                             - np.arctan2(s0[..., 2][m], s0[..., 1][m])))))
        return L.pq_enc(n2), float(d.sum()), int(d.size), clamped
    if family == "skin_chroma":
        m = skin & (c0 > 1e-6)
        g = np.hypot(s1[..., 1][m], s1[..., 2][m]) / c0[m]
        return L.pq_enc(n2), float(g.sum()), int(g.size), clamped
    y0, y2 = nits @ WGT, n2 @ WGT
    m = mk["shadow"] & (y0 > 1e-9)
    return L.pq_enc(n2), float((y2[m] / y0[m]).sum()), int(m.sum()), clamped


def inject_pair(family, val, view, frames, masks, skin):
    out = bytearray()
    nums, dens, clamped = [], [], 0
    for t in range(frames):
        mk = {k: v[t] for k, v in masks.items()}
        c2, num, den, cl = inject_frame(family, val, frame_codes(view, t), mk,
                                       skin[t] if skin is not None else None)
        out += codes_to_raw(c2)
        nums.append(num)
        dens.append(den)
        clamped += cl
    realized = float(np.max(nums)) if family == "halo" else (sum(nums) / sum(dens) if sum(dens) else 0.0)
    return bytes(out), realized, clamped / (frames * view.shape[2] * 1920 * 3)


def preflight(args):
    items = shots()
    for sub in ("clean", "preflight", "masks"):
        (WORK / sub).mkdir(parents=True, exist_ok=True)
    results, cuts, coverage = {}, {}, {}
    for i, (key, recs) in enumerate(items):
        rec = recs[0]
        clean, _, _, _ = clean_render(rec, args.ffmpeg, args.ffprobe)
        h, n = LM.lint_height(rec), rec["frames"] or 144
        src = L.decode(args.ffmpeg, rec["source"]["path"], float(rec["source"]["start"]),
                       rec["source"]["crop"], "bt709", h, n)
        if len(src) <= max(IDX):
            raise RuntimeError(f"{key}: source decoded {len(src)} frames, need {max(IDX) + 1}")
        src_s = src[list(IDX)]
        base = L.decode(args.ffmpeg, str(clean), None, None, "bt2020", h, NFRAMES)
        sm, bm = src_s.mean(axis=(1, 2, 3)), base.mean(axis=(1, 2, 3))
        lags = {d: float(np.corrcoef(sm[max(0, d):NFRAMES + min(0, d)],
                                     bm[max(0, -d):NFRAMES - max(0, d)])[0, 1]) for d in range(-2, 3)}
        corr, best = lags[0], max(lags, key=lags.get)
        found = LM.source_cuts(src, WORK / "preflight", key)
        cuts[key] = {"cuts": found, "count": len(found), "frames": len(src),
                     "alignment_corr": corr, "best_lag": best, "pass": not (best != 0 and corr < 0.98)}
        skin = L.skin_mask(src_s)
        np.save(WORK / "masks" / f"{key}.npy", skin)
        ysrc = ((src_s ** 2.4) @ L.M709_TO_2020.T) @ WGT
        coverage[key] = {"skin_fraction": float(skin.mean()), "skin_pixels": int(skin.sum()),
                         "zero_skin": not skin.any(),
                         "shadow_fraction": float((ysrc < 36.0 / 203.0).mean()),
                         "highlight_fraction": float((ysrc > 0.85).mean())}
        if i == 0:
            vis = LM.visibility(args.ffmpeg, clean, clean, "preflight_self")
            with tempfile.TemporaryDirectory(dir=WORK) as td:
                cb = LM.cambi(args.ffmpeg, clean, clean, Path(td) / "cambi.json")
            fm = LM.frame_meters(src_s, base, base, sampled_cuts(found))
            results["identity"] = {"pass": bool(vis["jod"] == 10.0 and vis["region_p99"] == 0.0
                                                and vis["region_max"] == 0.0 and cb["banding_max"] == 0.0
                                                and fm["halo_overshoot_p99"] == 0.0),
                                   "shot": key, "jod": vis["jod"], "region_p99": vis["region_p99"],
                                   "region_max": vis["region_max"], "cambi": cb,
                                   "halo_p99": fm["halo_overshoot_p99"]}
        print(f"preflight shot {i + 1}/{len(items)} {key} corr {corr:.4f} cuts {len(found)} "
              f"skin {coverage[key]['skin_fraction']:.4f}", flush=True)
    results["alignment"] = {"pass": all(c["pass"] for c in cuts.values()),
                            "failures": [k for k, c in cuts.items() if not c["pass"]]}
    tol_key = next((k for k, c in coverage.items() if not c["zero_skin"]), items[0][0])
    rec = dict(items)[tol_key][0]
    clean, data, height, frames = clean_render(rec, args.ffmpeg, args.ffprobe, need_raw=True)
    view = codes_view(data, height, frames)
    masks = build_masks(view, frames)
    skin = skin_upsampled(np.load(WORK / "masks" / f"{tol_key}.npy"), height)
    if coverage[tol_key]["zero_skin"]:
        fam, val, tol = "banding", 6, None
    else:
        fam, val, tol = "skin_hue", 4.0, 0.5
    raw_a, realized, _ = inject_pair(fam, val, view, frames, masks, skin)
    raw_b, realized_b, _ = inject_pair(fam, val, view, frames, masks, skin)
    ok = raw_a == raw_b and realized == realized_b
    if tol is not None:
        ok = ok and abs(realized - val) <= tol
    results["injection_tolerance"] = {"pass": bool(ok), "shot": tol_key, "family": fam,
                                      "requested": val, "realized": realized, "tolerance": tol}
    results["determinism"] = {"pass": bool(raw_a == raw_b), "shot": tol_key, "family": fam, "seed": SEED}
    rt_raw = codes_to_raw(frame_codes(view, 0))
    rt_path = WORK / "preflight" / "roundtrip.mp4"
    S.encode(args.ffmpeg, rt_raw, height, rt_path)
    rt = L.decode(args.ffmpeg, str(rt_path), None, None, "bt2020", height, 1)
    rt_base = L.decode(args.ffmpeg, str(clean), None, None, "bt2020", height, 1)
    rt_err = float(np.max(np.abs(rt[0] - rt_base[0]))) if len(rt) == 1 and len(rt_base) == 1 else 1.0
    rt_path.unlink()
    results["encode_roundtrip"] = {"pass": bool(len(rt) == 1 and rt_err < 1e-3), "shot": tol_key,
                                   "max_abs_error": rt_err}
    if masks["halo_zone"].any():
        _, halo_real, _ = inject_pair("halo", 8.0, view, frames, masks, None)
        results["halo_tolerance"] = {"pass": bool(abs(halo_real - 8.0) <= 4.0), "shot": tol_key,
                                     "requested": 8.0, "realized": halo_real, "tolerance": 4.0,
                                     "halo_zone_pixels": int(masks["halo_zone"].sum())}
    else:
        results["halo_tolerance"] = {"pass": False, "shot": tol_key, "reason": "no halo_zone pixels",
                                     "halo_zone_pixels": 0}
    del raw_a, raw_b
    san_key = max(coverage, key=lambda k: coverage[k]["shadow_fraction"])
    if san_key != tol_key:
        del data, view, masks, skin
        rec = dict(items)[san_key][0]
        clean, data, height, frames = clean_render(rec, args.ffmpeg, args.ffprobe, need_raw=True)
        view = codes_view(data, height, frames)
        masks = build_masks(view, frames)
    if masks["shadow"].any():
        fam, val = "shadow_crush", 0.2
    else:
        san_key = max(coverage, key=lambda k: coverage[k]["highlight_fraction"])
        del data, view, masks
        rec = dict(items)[san_key][0]
        clean, data, height, frames = clean_render(rec, args.ffmpeg, args.ffprobe, need_raw=True)
        view = codes_view(data, height, frames)
        masks = build_masks(view, frames)
        fam, val = "new_clipping", 0.01
    raw_g, realized_g, _ = inject_pair(fam, val, view, frames, masks, None)
    gpath = WORK / "preflight" / "global_sanity.mp4"
    S.encode(args.ffmpeg, raw_g, height, gpath)
    del raw_g, data, view, masks
    vis = LM.visibility(args.ffmpeg, gpath, clean, "preflight_global")
    gpath.unlink()
    results["global_gate_sanity"] = {"pass": bool(vis["region_p99"] > REGION_GATE), "shot": san_key,
                                     "family": fam, "requested": val, "realized": realized_g,
                                     "region_p99": vis["region_p99"], "jod": vis["jod"],
                                     "cutoff": REGION_GATE}
    clip_key = max(coverage, key=lambda k: coverage[k]["highlight_fraction"])
    rec = dict(items)[clip_key][0]
    hc = LM.lint_height(rec)
    clean_c, data_c, height_c, frames_c = clean_render(rec, args.ffmpeg, args.ffprobe, need_raw=True)
    view_c = codes_view(data_c, height_c, frames_c)
    masks_c = build_masks(view_c, frames_c)
    raw_c, realized_c, _ = inject_pair("new_clipping", 0.01, view_c, frames_c, masks_c, None)
    cpath = WORK / "preflight" / "clipping_sanity.mp4"
    S.encode(args.ffmpeg, raw_c, height_c, cpath)
    out_c = L.decode(args.ffmpeg, str(cpath), None, None, "bt2020", hc, NFRAMES)
    src_c = L.decode(args.ffmpeg, rec["source"]["path"], float(rec["source"]["start"]),
                     rec["source"]["crop"], "bt709", hc, rec["frames"] or 144)[list(IDX)]
    lint_c = L.lint(src_c, out_c)
    cpath.unlink()
    del raw_c, data_c, view_c, masks_c
    npf = lint_c["measures"]["near_peak_fraction"]
    results["clipping_sanity"] = {"pass": bool(realized_c > 0 and npf > 0.001), "shot": clip_key,
                                  "requested": 0.01, "realized": realized_c, "near_peak_fraction": npf,
                                  "fired": lint_c["fired"]}
    results["skin_coverage"] = {"pass": True, "shots": len(coverage),
                                "zero_skin_shots": [k for k, c in coverage.items() if c["zero_skin"]]}
    (WORK / "cuts.json").write_text(json.dumps(cuts, indent=1))
    (WORK / "preflight.json").write_text(json.dumps(LM.clean(
        {"results": results, "coverage": coverage}), indent=1))
    for name, r in results.items():
        print(f"{'PASS' if r['pass'] else 'FAIL'} {name}", flush=True)
    return all(r["pass"] for r in results.values())


def generate(args):
    if not (WORK / "preflight.json").exists():
        raise RuntimeError("preflight.json missing; run preflight first")
    items = shots()
    for sub in ("clean", "damaged", "generate", "masks"):
        (WORK / sub).mkdir(parents=True, exist_ok=True)
    manifest = json.loads((WORK / "manifest.json").read_text()) if (WORK / "manifest.json").exists() else {}
    for i, (key, recs) in enumerate(items):
        if i % args.shards != args.shard:
            continue
        rec = recs[0]
        skin_lint = np.load(WORK / "masks" / f"{key}.npy")
        zero_skin = not skin_lint.any()
        skipped = list(SKIN_FAMILIES) if zero_skin else []
        manifest[key] = {**manifest.get(key, {}), "experiment": rec["experiment"], "shot": rec["shot"],
                         "title": rec["title"], "rid": rec["rid"], "bf": rec["bf"], "amp": rec["amp"],
                         "skin_fraction": float(skin_lint.mean()), "zero_skin": zero_skin,
                         "skipped": skipped, "seed": SEED}
        if all((WORK / "generate" / f"{key}.{f}.{l}.json").exists()
               for f in FAMILIES if f not in skipped for l in range(1, 5)):
            print(f"generate shot {i + 1}/{len(items)} {key} cached", flush=True)
            continue
        clean, data, height, frames = clean_render(rec, args.ffmpeg, args.ffprobe, need_raw=True)
        manifest[key].update(height=height, frames=frames)
        view = codes_view(data, height, frames)
        masks = build_masks(view, frames)
        skin = None if zero_skin else skin_upsampled(skin_lint, height)
        for family in FAMILIES:
            if family in skipped:
                continue
            for level in range(1, 5):
                stats = WORK / "generate" / f"{key}.{family}.{level}.json"
                out = WORK / "damaged" / f"{key}.{family}.{level}.mp4"
                if stats.exists() and out.exists():
                    continue
                val = LEVELS[family][level]
                raw, realized, clamp = inject_pair(family, val, view, frames, masks, skin)
                S.encode(args.ffmpeg, raw, height, out)
                del raw
                stats.write_text(json.dumps({"shot": key, "family": family, "level": level,
                                             "requested": val, "realized": realized,
                                             "clamping_fraction": clamp, "seed": SEED}, indent=1))
                print(f"generate shot {i + 1}/{len(items)} {key} {family} L{level} "
                      f"realized {realized:.4f} clamp {clamp:.5f}", flush=True)
        del data, view, masks, skin
        (WORK / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (WORK / "manifest.json").write_text(json.dumps(manifest, indent=1))


def measure_pair(src, out, base, dist, ref, cuts, skin, ffmpeg, vis_key, family):
    n = min(len(src), len(out), len(base))
    src, out, base = src[:n], out[:n], base[:n]
    corr = float(np.corrcoef(src.mean(axis=(1, 2, 3)), out.mean(axis=(1, 2, 3)))[0, 1])
    lint = L.lint(src, out, skin=skin)
    result = {"frames": n, "alignment_corr": corr,
              "fired": [r for r in lint["fired"] if r in LM.THRESHOLDED], "lint_measures": lint["measures"]}
    result.update(LM.frame_meters(src, out, base, cuts))
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        result.update(LM.cambi(ffmpeg, dist, ref, Path(td) / "cambi.json"))
    vis = LM.visibility(ffmpeg, dist, ref, vis_key)
    result.update(region_p99=vis["region_p99"], region_max=vis["region_max"], jod=vis["jod"])
    result["visible"] = bool(vis["jod"] < JOD_GATE) if family in LOCAL else bool(vis["region_p99"] > REGION_GATE)
    return LM.clean(result)


def cache_sources(args):
    (WORK / "sources").mkdir(exist_ok=True)
    items = shots()
    for i, (key, recs) in enumerate(items):
        cache = WORK / "sources" / f"{key}.npy"
        if cache.exists():
            continue
        rec = recs[0]
        h, n = LM.lint_height(rec), rec["frames"] or 144
        src = L.decode(args.ffmpeg, rec["source"]["path"], float(rec["source"]["start"]),
                       rec["source"]["crop"], "bt709", h, n)
        if len(src) <= max(IDX):
            raise RuntimeError(f"{key}: source decoded {len(src)} frames, need {max(IDX) + 1}")
        np.save(cache, src[list(IDX)])
        print(f"cache_sources {i + 1}/{len(items)} {key}", flush=True)


def measure(args):
    for name in ("manifest.json", "cuts.json", "preflight.json"):
        if not (WORK / name).exists():
            raise RuntimeError(f"{name} missing; run preflight and generate first")
    manifest = json.loads((WORK / "manifest.json").read_text())
    cuts = json.loads((WORK / "cuts.json").read_text())
    (WORK / "measure").mkdir(exist_ok=True)
    items = shots()
    for i, (key, recs) in enumerate(items):
        if i % args.shards != args.shard:
            continue
        if key not in manifest:
            raise RuntimeError(f"{key} missing from manifest.json; run generate first")
        entry = manifest[key]
        rec = recs[0]
        expected = [f"{key}.clean"] + [f"{key}.{f}.{l}" for f in FAMILIES if f not in entry["skipped"]
                                       for l in range(1, 5)]
        if all((WORK / "measure" / f"{name}.json").exists() for name in expected):
            continue
        clean = WORK / "clean" / f"{LM.key_of(rec['rid'])}.mp4"
        if not clean.exists():
            raise RuntimeError(f"clean render missing for {key}; run generate first")
        h, n = LM.lint_height(rec), rec["frames"] or 144
        cache = WORK / "sources" / f"{key}.npy"
        if cache.exists():
            src_s = np.load(cache)
        else:
            src = L.decode(args.ffmpeg, rec["source"]["path"], float(rec["source"]["start"]),
                           rec["source"]["crop"], "bt709", h, n)
            if len(src) <= max(IDX):
                raise RuntimeError(f"{key}: source decoded {len(src)} frames, need {max(IDX) + 1}")
            src_s = src[list(IDX)]
            cache.parent.mkdir(exist_ok=True)
            np.save(cache, src_s)
        base = L.decode(args.ffmpeg, str(clean), None, None, "bt2020", h, NFRAMES)
        skin = np.load(WORK / "masks" / f"{key}.npy")
        shot_cuts = sampled_cuts(cuts[key]["cuts"])
        for name in expected:
            outp = WORK / "measure" / f"{name}.json"
            if outp.exists():
                continue
            if name.endswith(".clean"):
                family, level = "clean", 0
                dist = ref = clean
                out = base
                extra = {"requested": None, "realized": 0.0, "clamping_fraction": 0.0}
            else:
                _, family, level = name.rsplit(".", 2)
                level = int(level)
                dist = WORK / "damaged" / f"{name}.mp4"
                ref = clean
                if not dist.exists():
                    raise RuntimeError(f"damaged render missing: {dist}; run generate first")
                out = L.decode(args.ffmpeg, str(dist), None, None, "bt2020", h, NFRAMES)
                stats = json.loads((WORK / "generate" / f"{name}.json").read_text())
                extra = {k: stats[k] for k in ("requested", "realized", "clamping_fraction")}
            d = measure_pair(src_s, out, base, dist, ref, shot_cuts, skin, args.ffmpeg, name, family)
            d.update(shot=key, experiment=rec["experiment"], title=rec["title"], family=family,
                     level=level, damaged=level > 0, label={"family": family, "damaged": level > 0},
                     visible=False if family == "clean" else d["visible"], **extra)
            tmp = outp.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1))
            os.replace(tmp, outp)
            if family != "clean":
                dist.unlink()
            print(f"measure shot {i + 1}/{len(items)} {name} visible={d['visible']} "
                  f"jod={LM.fmt(d['jod'])} fired={d['fired']}", flush=True)
        if all((WORK / "measure" / f"{name}.json").exists() for name in expected):
            clean.unlink(missing_ok=True)
    rows = []
    for p in sorted((WORK / "measure").glob("*.json")):
        r = json.loads(p.read_text())
        if r["family"] != "clean":
            rows.append(r)
            continue
        for family in FAMILIES:
            if family in manifest[r["shot"]]["skipped"]:
                continue
            rows.append({**r, "family": family, "requested": LEVELS[family][0],
                         "label": {"family": family, "damaged": False}})
    rows.sort(key=lambda r: (r["shot"], FAMILIES.index(r["family"]), r["level"]))
    with open(WORK / "pairs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"pairs.jsonl: {len(rows)} records", flush=True)


def boot_rate(items):
    if not items:
        return {"fraction": None, "ci95": [None, None], "n": 0}
    titles = sorted({LP.title_group(t) for t, _ in items})
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(titles), (10000, len(titles)))
    k = np.array([sum(f for t, f in items if LP.title_group(t) == t2) for t2 in titles])
    n = np.array([sum(LP.title_group(t) == t2 for t, _ in items) for t2 in titles])
    frac = k[draws].sum(1) / n[draws].sum(1)
    lo, hi = np.quantile(frac, [0.025, 0.975])
    return {"fraction": sum(f for _, f in items) / len(items), "ci95": [float(lo), float(hi)], "n": len(items)}


def flagged(r, meter):
    if meter == "halo":
        return (r["halo_overshoot_p99"] or 0) > 0
    if meter == "banding":
        return (r["banding"] or 0) > 0
    return meter in r["fired"]


def meter_value(r, meter):
    if meter == "halo":
        return r["halo_overshoot_p99"]
    if meter == "banding":
        return r["banding"]
    return r["lint_measures"].get({"skin_hue_drift": "skin_hue_shift", "skin_chroma_excess": "skin_chroma_gain",
                                   "new_clipping": "near_peak_fraction", "shadow_crush": "shadow_crush"}[meter])


def real_anchor():
    rows = LM.rated()
    cls = LM.classify(rows)
    data = {}
    for r in rows:
        p = METERS_WORK / "measure" / f"{LM.key_of(r['rid'])}.json"
        if p.exists():
            data[r["rid"]] = json.loads(p.read_text())
    missing = [r["rid"] for r in rows if r["rid"] not in data]
    if missing:
        raise RuntimeError(f"{len(missing)} real-anchor renders unmeasured in {METERS_WORK}; run loupe_meters first")
    stored = json.loads((METERS_WORK / "summary.json").read_text())
    fa = LM.false_alarms(rows, cls, data)
    match = {m: bool(np.allclose(fa[m]["fraction"], stored["analysis1_false_alarms"][m]["fraction"], atol=1e-9)
                     and np.allclose(fa[m]["ci95"], stored["analysis1_false_alarms"][m]["ci95"], atol=1e-9))
             for m in LM.THRESHOLDED}
    stored_cases = {c["rid"]: c["fired"] for c in stored["analysis4_case_studies"]["cases"]}
    v10 = {r["rid"]: {"fired": data[r["rid"]]["fired"],
                      "match": bool(data[r["rid"]]["fired"] == stored_cases.get(r["rid"]))}
           for r in rows if r["shot"] == "v10"}
    consistent = all(match.values()) and all(v["match"] for v in v10.values())
    return {"false_alarms": fa, "stored_false_alarms": stored["analysis1_false_alarms"],
            "false_alarm_match": match, "v10": v10, "consistent": bool(consistent)}


def analyze(args):
    pairs = [json.loads(l) for l in (WORK / "pairs.jsonl").read_text().splitlines() if l.strip()]
    manifest = json.loads((WORK / "manifest.json").read_text())
    by_name = {(r["shot"], r["family"], r["level"]): r for r in pairs}
    missing = []
    for key, entry in manifest.items():
        for family in FAMILIES:
            if family in entry["skipped"]:
                continue
            for level in range(5):
                if (key, family, level) not in by_name:
                    missing.append((key, family, level))
    if missing:
        raise RuntimeError(f"{len(missing)} pairs unmeasured, e.g. {missing[:3]}; run measure first")
    clean_all = [r for r in pairs if r["level"] == 0]
    clean = list({r["shot"]: r for r in clean_all}.values())
    anchor = real_anchor()
    visibility = {}
    for family in FAMILIES:
        levels = {}
        for level in range(5):
            rs = [r for r in pairs if r["family"] == family and r["level"] == level]
            jod = float(np.median([r["jod"] for r in rs])) if rs else None
            p99 = float(np.median([r["region_p99"] for r in rs])) if rs else None
            gate = (lambda r: r["jod"] < JOD_GATE) if family in LOCAL else (lambda r: r["region_p99"] > REGION_GATE)
            levels[level] = {"n": len(rs), "jod_median": jod, "region_p99_median": p99,
                             "visible_fraction": sum(gate(r) for r in rs) / len(rs) if rs else None}
        jods = [levels[l]["jod_median"] for l in range(5)]
        p99s = [levels[l]["region_p99_median"] for l in range(5)]
        mono = all(a is not None and b is not None and b <= a + 0.01 for a, b in zip(jods, jods[1:]))
        mono_p99 = all(a is not None and b is not None and b >= a - 1e-6 for a, b in zip(p99s, p99s[1:]))
        gate = (lambda l: levels[l]["jod_median"] < JOD_GATE) if family in LOCAL else \
               (lambda l: levels[l]["region_p99_median"] > REGION_GATE)
        crossing = next((l for l in range(1, 5) if levels[l]["jod_median"] is not None and gate(l)), None)
        visibility[family] = {"levels": levels, "jod_monotone": bool(mono),
                              "region_p99_monotone": bool(mono_p99), "crossing_level": crossing,
                              "gate": "jod<9.6" if family in LOCAL else "region_p99>0.05"}
    detection = {}
    for family in FAMILIES:
        meter = TARGET[family]
        levels = {}
        for level in range(1, 5):
            rs = [r for r in pairs if r["family"] == family and r["level"] == level and r["visible"]]
            rate = boot_rate([(r["title"], flagged(r, meter)) for r in rs])
            vals = [meter_value(r, meter) for r in rs]
            vals = [v for v in vals if v is not None and np.isfinite(v)]
            rate["meter"] = meter
            rate["meter_value_mean"] = float(np.mean(vals)) if vals else None
            levels[level] = rate
        fr = [levels[l]["fraction"] or 0.0 for l in range(1, 5)]
        detection[family] = {"meter": meter, "levels": levels,
                             "monotone": bool(all(b >= a - 0.05 for a, b in zip(fr, fr[1:])) and (fr[3] > fr[0] or fr[3] == 1.0)),
                             "saturates_at": next((l for l in range(1, 5) if fr[l - 1] == 1.0), None),
                             "top_fraction": fr[3]}
    specificity = {}
    for family in FAMILIES:
        meter = TARGET[family]
        clean_rate = boot_rate([(r["title"], flagged(r, meter)) for r in clean])
        others = {}
        for other in FAMILIES:
            if other == family:
                continue
            rs = [r for r in pairs if r["family"] == other and r["visible"]]
            others[other] = boot_rate([(r["title"], flagged(r, meter)) for r in rs])
        all_other = [r for r in pairs if r["level"] > 0 and r["family"] != family and r["visible"]]
        specificity[meter] = {"family": family, "clean": clean_rate,
                              "other_visible": boot_rate([(r["title"], flagged(r, meter)) for r in all_other]),
                              "by_family": others}
    verdicts = {}
    for family in FAMILIES:
        meter = TARGET[family]
        det, spec = detection[family], specificity[meter]
        specific = (spec["clean"]["fraction"] or 0) <= 0.10 and (spec["other_visible"]["fraction"] or 0) <= 0.10
        contradicted = (not anchor["consistent"]) or (spec["clean"]["ci95"][0] or 0) > 0.10
        if contradicted:
            verdict = "contradicted"
        elif det["monotone"] and specific and det["top_fraction"] > 0:
            verdict = "validated-on-synthetic"
        else:
            verdict = "not-validated"
        verdicts[meter] = {"family": family, "verdict": verdict,
                           "evidence": {"detection_monotone": det["monotone"],
                                        "top_level_detection": det["top_fraction"],
                                        "clean_flag_rate": spec["clean"]["fraction"],
                                        "other_visible_flag_rate": spec["other_visible"]["fraction"],
                                        "anchor_consistent": anchor["consistent"]}}
    summary = {"protocol": "docs/research/loupe-synthetic-damage-protocol.md",
               "seed": SEED, "pairs": len(pairs), "shots": len(manifest),
               "identity_jod_10": all(r["jod"] == 10.0 for r in clean_all),
               "zero_skin_shots": [k for k, e in manifest.items() if e["zero_skin"]],
               "analysis1_visibility": visibility, "analysis2_detection": detection,
               "analysis3_specificity": specificity, "analysis4_real_anchor": anchor,
               "analysis5_verdicts": verdicts}
    (WORK / "analysis.json").write_text(json.dumps(LM.clean(summary), indent=1))
    write_report(summary)
    for meter, v in verdicts.items():
        print(f"{meter:20s} {v['verdict']}", flush=True)


def write_report(a):
    lines = ["# Loupe synthetic damage: analysis", "",
             f"Protocol: `{a['protocol']}`. Pairs: {a['pairs']} over {a['shots']} shots. Seed {a['seed']}.",
             f"Identity control JOD 10 on all clean pairs: {a['identity_jod_10']}.",
             f"Zero-skin shots (skin families skipped): {', '.join(a['zero_skin_shots']) or 'none'}.", "",
             "## 1. Visibility monotonicity", "",
             "| family | gate | L0 JOD | L1 | L2 | L3 | L4 | JOD monotone | p99 monotone | crossing |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for family, v in a["analysis1_visibility"].items():
        lv = v["levels"]
        cells = " | ".join(LM.fmt(lv[l]["jod_median"]) for l in range(5))
        lines.append(f"| {family} | {v['gate']} | {cells} | {v['jod_monotone']} | "
                     f"{v['region_p99_monotone']} | {v['crossing_level']} |")
    lines += ["", "## 2. Detection (visible damaged pairs, title-bootstrap 95% CI)", "",
              "| family | meter | L1 | L2 | L3 | L4 | monotone | saturates |", "|---|---|---|---|---|---|---|---|"]
    for family, v in a["analysis2_detection"].items():
        cells = " | ".join(f"{v['levels'][l]['fraction']:.2f} "
                           f"[{v['levels'][l]['ci95'][0]:.2f},{v['levels'][l]['ci95'][1]:.2f}] "
                           f"n={v['levels'][l]['n']}" if v["levels"][l]["fraction"] is not None
                           else "no visible pairs" for l in range(1, 5))
        lines.append(f"| {family} | {v['meter']} | {cells} | {v['monotone']} | {v['saturates_at']} |")
    lines += ["", "## 3. Specificity", "",
              "| meter | clean rate [CI] | other-family visible rate [CI] |", "|---|---|---|"]
    def rate_cell(r):
        if r["fraction"] is None:
            return f"n/a n={r['n']}"
        return f"{r['fraction']:.3f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] n={r['n']}"
    for meter, v in a["analysis3_specificity"].items():
        lines.append(f"| {meter} | {rate_cell(v['clean'])} | {rate_cell(v['other_visible'])} |")
    lines += ["", "Cross-family flag rates (visible pairs):", ""]
    for meter, v in a["analysis3_specificity"].items():
        parts = [f"{f}={r['fraction']:.2f} (n={r['n']})" for f, r in v["by_family"].items()
                 if r["fraction"] is not None]
        lines.append(f"- {meter}: " + (", ".join(parts) or "no visible pairs"))
    anchor = a["analysis4_real_anchor"]
    lines += ["", "## 4. Real-anchor consistency", "",
              f"Consistent with loupe-meters results: {anchor['consistent']}.", "",
              "| meter | real usable flag rate [CI] | stored rate | match |", "|---|---|---|---|"]
    for meter, v in anchor["false_alarms"].items():
        s = anchor["stored_false_alarms"][meter]
        lines.append(f"| {meter} | {v['fraction']:.3f} [{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] | "
                     f"{s['fraction']:.3f} | {anchor['false_alarm_match'][meter]} |")
    for rid, v in anchor["v10"].items():
        lines.append(f"- v10 case {rid}: fired={v['fired']} match={v['match']}")
    lines += ["", "## 5. Verdicts (synthetic-detection claim only; no shipped gate)", "",
              "| meter | verdict | evidence |", "|---|---|---|"]
    for meter, v in a["analysis5_verdicts"].items():
        e = v["evidence"]
        lines.append(f"| {meter} | {v['verdict']} | monotone={e['detection_monotone']} "
                     f"top={LM.fmt(e['top_level_detection'])} clean={LM.fmt(e['clean_flag_rate'])} "
                     f"other={LM.fmt(e['other_visible_flag_rate'])} anchor={e['anchor_consistent']} |")
    (WORK / "report.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("preflight", "generate", "cache_sources", "measure", "analyze"))
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    p.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    LM.below_normal()
    setup(args.ffmpeg)
    if args.stage == "preflight":
        sys.exit(0 if preflight(args) else 1)
    elif args.stage == "generate":
        generate(args)
    elif args.stage == "cache_sources":
        cache_sources(args)
    elif args.stage == "measure":
        measure(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()