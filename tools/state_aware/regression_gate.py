"""v4.x regression gate, metric half (docs/research/regression-gate-protocol.md): measure a candidate render set against the current default and report per-clip regressions.

Render-set convention: one mp4 per shot named {experiment}_{shot}.mp4 at full 1920xH, BT.2020/PQ,
same window/crop/peak as the clean renders. Accepted forms: the 12-frame IDX sample
(loupe_joint.FRAMES), or a full render (more than max(IDX) frames), which is IDX-sampled and
re-encoded with the clean-render encoder into WORK/{side}/sampled. Shorter files are rejected.
Inputs and complete comparison coverage are bound to the approved frozen study manifest.
Halo/banding are measured against the default render (loupe-damage convention), so the default
side is 0 by construction; strength/lint/chroma are measured against the source. The blind A/B
is separate; this tool only reports metric regressions.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loupe_lint as L
import loupe_meters as LM
import loupe_damage as JD
import loupe_guard as G
import loupe_joint as J
import loupe_structure as S
import regression_set as RS

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "cmake-build-director/regression-gate"
DAMAGE_WORK = ROOT / "cmake-build-director/loupe-damage"
METERS_WORK = ROOT / "cmake-build-director/loupe-meters"
IDX = JD.IDX
NFRAMES = len(IDX)
BAND_LOW = 0.0
BAND_HIGH = 1.0
STRENGTH_TOL = 0.1
CHROMA_TOL = 0.1
HARD_CHOICES = LM.THRESHOLDED + ("halo", "banding")
VALIDATED = ("new_clipping", "shadow_crush", "skin_hue_drift", "skin_chroma_excess")
DAMAGE_METERS = ("halo", "banding", "pumping") + LM.THRESHOLDED
STRENGTH_KEYS = ("strength_p999_stops", "strength_over203_fraction", "strength_mean_ratio")


@contextmanager
def jd_work(path):
    old = JD.WORK
    JD.WORK = path
    try:
        yield
    finally:
        JD.WORK = old


def peak(evidence, region):
    return (((evidence or {}).get(region) or {}).get("visibility") or {}).get("peak")


def diff(a, b):
    return None if a is None or b is None else a - b


def frame_count(ffprobe, path):
    p = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                        "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)],
                       capture_output=True, text=True, timeout=600)
    if p.returncode:
        raise RuntimeError(f"ffprobe exit {p.returncode}: {p.stderr[-500:]}")
    return int(json.loads(p.stdout)["streams"][0]["nb_read_frames"])


def fingerprint(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


def sampled_render(render, key, rec, side, args):
    n = frame_count(args.ffprobe, render)
    if n == NFRAMES:
        return render, n
    if n <= max(IDX):
        raise RuntimeError(f"render has {n} frames; need {NFRAMES} (IDX sample) or more than {max(IDX)} (full render)")
    out = WORK / side / "sampled" / f"{key}.mp4"
    meta = out.with_suffix(".json")
    fp = fingerprint(render)
    if out.exists() and meta.exists() and json.loads(meta.read_text()) == fp:
        return out, n
    height = rec["height"]
    vf = (f"{J.SELECT},scale=1920:{height}:in_color_matrix=bt2020:in_range=tv:out_range=pc,"
          "format=gbrp16le")
    cmd = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(render),
           "-map", "0:v:0", "-an", "-sn", "-vf", vf, "-frames:v", str(NFRAMES),
           "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    raw = LM.retry(lambda: subprocess.run(cmd, capture_output=True, check=True, timeout=600)).stdout
    if len(raw) != NFRAMES * 1920 * height * 6:
        raise RuntimeError(f"IDX sample decoded {len(raw)} bytes, expected {NFRAMES * 1920 * height * 6}")
    out.parent.mkdir(parents=True, exist_ok=True)
    S.encode(args.ffmpeg, raw, height, out)
    meta.write_text(json.dumps(fp))
    return out, n


def source_frames(key, rec, args):
    cache = args.clips[key]["source_cache"]
    path = ROOT / cache["path"]
    if RS.digest(path) != cache["sha256"]:
        raise RuntimeError(f"source frame cache changed: {key}")
    return np.load(path)


def shot_cuts(key, rec):
    for path, k in ((DAMAGE_WORK / "cuts.json", key),
                    (METERS_WORK / "cuts.json", f"{rec['experiment']}/{rec['shot']}")):
        if path.exists():
            cuts = json.loads(path.read_text())
            if k in cuts:
                return JD.sampled_cuts(cuts[k]["cuts"])
    return None




def probe_guard(rec, render, side, args):
    if not G.PROBE.exists():
        raise RuntimeError(f"probe missing: {G.PROBE}; build halide_onnx_chroma_critic_probe first")
    link = WORK / side / "probe" / "clean" / f"{LM.key_of(rec['rid'])}.mp4"
    link.parent.mkdir(parents=True, exist_ok=True)
    if not (link.exists() and os.path.samefile(link, render)):
        link.unlink(missing_ok=True)
        try:
            os.link(render, link)
        except OSError:
            shutil.copyfile(render, link)
    with jd_work(link.parent.parent):
        return G.measure_shot(rec, args.ffmpeg, args.ffprobe)


def guard(key, rec, render, side, directory, args):
    evidence, fraction = probe_guard(rec, render, side, args)
    return evidence, fraction, "probe"


def measure_clip(key, rec, side, directory, args):
    h = LM.lint_height(rec)
    src_s = source_frames(key, rec, args)
    frozen_mask = args.clips[key]["skin_mask"]
    masks = ROOT / frozen_mask["path"]
    if RS.digest(masks) != frozen_mask["sha256"]:
        raise RuntimeError(f"source skin mask changed: {key}")
    skin = np.load(masks)
    cuts = shot_cuts(key, rec)
    render = directory / f"{key}.mp4"
    if not render.exists():
        raise RuntimeError(f"render missing: {render}")
    receipt = RS.provenance(render, key, side, args.manifest_sha256)
    default_receipt = RS.provenance(Path(args.default_dir) / f"{key}.mp4", key, "default", args.manifest_sha256)
    input_render = render
    render, render_frames = sampled_render(render, key, rec, side, args)
    if side == "default":
        base_path = render
    else:
        dp = WORK / "default" / f"{key}.json"
        if not dp.exists():
            raise RuntimeError("default metrics missing; measure the default set first")
        d = json.loads(dp.read_text())
        if d.get("error") or not d.get("render"):
            raise RuntimeError(f"default unavailable: {d.get('error')}")
        base_path = Path(d["render"])
        if not base_path.exists():
            raise RuntimeError(f"default render missing: {base_path}")
    out = L.decode(args.ffmpeg, str(render), None, None, "bt2020", h, NFRAMES)
    if len(out) != NFRAMES:
        raise RuntimeError(f"render decoded {len(out)} frames, expected {NFRAMES} (IDX sample convention)")
    base = out if side == "default" else L.decode(args.ffmpeg, str(base_path), None, None, "bt2020", h, NFRAMES)
    lint = L.lint(src_s, out, skin=skin)
    result = {"fired": lint["fired"], "lint_measures": lint["measures"]}
    result.update(LM.frame_meters(src_s, out, base, cuts or []))
    if side == "default":
        result.update(banding=0.0, banding_max=0.0)
    else:
        with tempfile.TemporaryDirectory(dir=WORK) as td:
            result.update(LM.cambi(args.ffmpeg, render, base_path, Path(td) / "cambi.json"))
    evidence, fraction, gsrc = guard(key, rec, render, side, directory, args)
    result["chroma"] = {"global_peak": peak(evidence, "global"), "skin_peak": peak(evidence, "skin"),
                        "skin_fraction": fraction, "source": gsrc, "evidence": evidence}
    result.update(shot=key, rid=rec["rid"], experiment=rec["experiment"], title=rec["title"],
                  manifest_sha256=args.manifest_sha256, video_sha256=receipt["video_sha256"],
                  baseline_sha256=default_receipt["video_sha256"],
                  render=str(render), input_render=str(input_render), render_stat=fingerprint(input_render),
                  directory=str(directory) if directory else None,
                  base=str(base_path), frames=len(out), render_frames=render_frames,
                  cuts=None if cuts is None else len(cuts), error=None)
    return LM.clean(result)


def measure_set(side, directory, items, args):
    outdir = WORK / side
    outdir.mkdir(parents=True, exist_ok=True)
    done = 0
    for i, (key, recs) in enumerate(items):
        outp = outdir / f"{key}.json"
        rec = recs[0]
        result = {"shot": key, "rid": rec["rid"], "experiment": rec["experiment"],
                  "title": rec["title"], "render": None, "directory": str(directory),
                  "manifest_sha256": args.manifest_sha256, "error": None}
        try:
            receipt = RS.provenance(directory / f"{key}.mp4", key, side, args.manifest_sha256)
            baseline = RS.provenance(Path(args.default_dir) / f"{key}.mp4", key, "default", args.manifest_sha256)
            if outp.exists():
                old = json.loads(outp.read_text())
                if (not old.get("error") and old.get("manifest_sha256") == args.manifest_sha256
                        and old.get("video_sha256") == receipt["video_sha256"]
                        and old.get("baseline_sha256") == baseline["video_sha256"]
                        and old.get("input_render") == str(directory / f"{key}.mp4")):
                    continue
            if args.limit and done >= args.limit:
                break
            done += 1
            result = measure_clip(key, rec, side, directory, args)
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
        tmp = outp.with_suffix(".tmp")
        tmp.write_text(json.dumps(LM.clean(result), indent=1))
        os.replace(tmp, outp)
        print(f"measure {side} {i + 1}/{len(items)} {key} error={result['error']}", flush=True)


def measure(args):
    WORK.mkdir(parents=True, exist_ok=True)
    LM.below_normal()
    LM.setup_paths(args.ffmpeg)
    LM.WORK = WORK
    G.WORK = WORK
    items = [(c["key"], [c["record"]]) for c in args.study["clips"]
             if not args.clip or c["key"] == args.clip]
    if not items:
        raise ValueError(f"clip not in frozen manifest: {args.clip}")
    measure_set("default", Path(args.default_dir), items, args)
    measure_set("candidate", Path(args.candidate_dir), items, args)


def meter_value(r, meter):
    if meter == "pumping":
        return r.get("pumping_max")
    return JD.meter_value(r, meter)


def strength_band(dp, cp, tol):
    if dp is None or cp is None:
        return None
    if cp < BAND_LOW and (dp >= BAND_LOW or cp < dp - tol):
        return "too_dim"
    if cp > BAND_HIGH and (dp <= BAND_HIGH or cp > dp + tol):
        return "overshoot"
    return None


def compare_clip(key, d, c, hard, args):
    regs = []
    newly = [m for m in hard if JD.flagged(c, m) and not JD.flagged(d, m)]
    if newly:
        regs.append("hard_damage:" + ",".join(newly))
    band = strength_band(d.get("strength_p999_stops"), c.get("strength_p999_stops"), args.strength_tol)
    if band:
        regs.append("strength:" + band)
    chroma, chroma_regs = {}, []
    for region in ("global", "skin"):
        dp = peak((d.get("chroma") or {}).get("evidence"), region)
        cp = peak((c.get("chroma") or {}).get("evidence"), region)
        chroma[region] = {"default": dp, "candidate": cp, "delta": diff(cp, dp)}
        if cp is not None and dp is not None and cp > dp * (1.0 + args.chroma_tol):
            chroma_regs.append(region)
    if chroma_regs:
        regs.append("chroma_peak:" + ",".join(chroma_regs))
    return {"shot": key, "title": c.get("title"),
            "strength_deltas": {k: diff(c.get(k), d.get(k)) for k in STRENGTH_KEYS},
            "damage": {m: {"default": meter_value(d, m), "candidate": meter_value(c, m),
                           "delta": diff(meter_value(c, m), meter_value(d, m))} for m in DAMAGE_METERS},
            "fired": {"default": d.get("fired"), "candidate": c.get("fired")},
            "newly_fired": newly, "strength_band": band, "chroma": chroma, "regressions": regs}


def load_side(side, key):
    p = WORK / side / f"{key}.json"
    return json.loads(p.read_text()) if p.exists() else None


def compare(args):
    hard = [m.strip() for m in args.hard_meters.split(",") if m.strip()]
    unknown = sorted(set(hard) - set(HARD_CHOICES))
    if unknown:
        raise RuntimeError(f"unknown hard meters {unknown}; choose from {HARD_CHOICES}")
    keys = [c["key"] for c in args.study["clips"]]
    clips, missing = [], []
    for key in keys:
        d, c = load_side("default", key), load_side("candidate", key)
        absent = [s for s, r in (("default", d), ("candidate", c)) if r is None]
        errors = {s: r["error"] for s, r in (("default", d), ("candidate", c)) if r and r.get("error")}
        for side, row, directory in (("default", d, args.default_dir), ("candidate", c, args.candidate_dir)):
            if row is None or side in errors:
                continue
            try:
                receipt = RS.provenance(Path(directory) / f"{key}.mp4", key, side, args.manifest_sha256)
                baseline = RS.provenance(Path(args.default_dir) / f"{key}.mp4", key, "default", args.manifest_sha256)
                if (row.get("manifest_sha256") != args.manifest_sha256 or
                        row.get("video_sha256") != receipt["video_sha256"] or
                        row.get("baseline_sha256") != baseline["video_sha256"]):
                    raise ValueError("metrics do not match current frozen render pair")
            except (OSError, ValueError, KeyError) as e:
                errors[side] = str(e)
        if absent or errors:
            missing.append({"shot": key, "missing": absent, "errors": errors})
            continue
        clips.append(compare_clip(key, d, c, hard, args))
    regressed = [c for c in clips if c["regressions"]]
    a = {"thresholds": {"band_low": BAND_LOW, "band_high": BAND_HIGH, "strength_tol": args.strength_tol,
                        "chroma_peak_tol": args.chroma_tol},
         "hard_meters": hard,
         "manifest_sha256": args.manifest_sha256, "study": args.study["id"], "research_only": True,
         "aggregate": {"shots": len(keys), "compared": len(clips), "regressed_clips": len(regressed),
                       "regressions": sum(len(c["regressions"]) for c in clips), "missing": len(missing),
                       "by_rule": {"hard_damage": sum(1 for c in clips if c["newly_fired"]),
                                   "strength_band": sum(1 for c in clips if c["strength_band"]),
                                   "chroma_peak": sum(1 for c in clips if any(
                                       r.startswith("chroma_peak") for r in c["regressions"]))}},
         "pass": bool(clips) and not regressed and not missing,
         "clips": clips, "missing_clips": missing}
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "comparison.json").write_text(json.dumps(LM.clean(a), indent=1))
    write_report(a)
    print(f"compare: {a['aggregate']['compared']}/{a['aggregate']['shots']} clips, "
          f"{a['aggregate']['regressed_clips']} regressed, {len(missing)} missing, "
          f"pass={a['pass']}", flush=True)
    sys.exit(0 if a["pass"] else 1)


def write_report(a):
    t, g = a["thresholds"], a["aggregate"]
    lines = ["# Regression gate: metric regression (v4.x)", "",
             "Metric half of the gate only; the blind A/B is separate and needs the user.",
             f"Usable strength band: p999_stops in [{t['band_low']}, {t['band_high']}] "
             f"(worsening tolerance {t['strength_tol']} stops when both sides are outside).",
             f"Chroma peak increase tolerance: {t['chroma_peak_tol']} (global/skin visibility peak).",
             f"Research-screen hard damage meters: {', '.join(a['hard_meters'])}.",
             "Halo/banding are relative to the default render (default side 0 by construction);",
             "strength/lint/chroma are relative to the source. Chroma guard is a nominal ranking signal.", "",
             f"- clips: {g['compared']}/{g['shots']} compared, {g['missing']} missing/unmeasured",
             f"- regressed clips: {g['regressed_clips']} ({g['regressions']} regression reasons)",
             f"- by rule: hard damage {g['by_rule']['hard_damage']}, strength band {g['by_rule']['strength_band']}, "
             f"chroma peak {g['by_rule']['chroma_peak']}",
             f"- metric gate: {'PASS' if a['pass'] else 'FAIL'} "
             "(pass requires every clip compared with no regression)", "",
             "| shot | title | Δp999 stops | Δover203 | Δmean ratio | halo | banding | pumping | new hard flags | Δglobal peak | Δskin peak | regressions |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in a["clips"]:
        s, dm, ch = c["strength_deltas"], c["damage"], c["chroma"]
        lines.append(f"| {c['shot']} | {c['title']} | {LM.fmt(s['strength_p999_stops'])} "
                     f"| {LM.fmt(s['strength_over203_fraction'])} | {LM.fmt(s['strength_mean_ratio'])} "
                     f"| {LM.fmt(dm['halo']['candidate'])} | {LM.fmt(dm['banding']['candidate'])} "
                     f"| {LM.fmt(dm['pumping']['candidate'])} | {', '.join(c['newly_fired']) or '-'} "
                     f"| {LM.fmt(ch['global']['delta'])} | {LM.fmt(ch['skin']['delta'])} "
                     f"| {'; '.join(c['regressions']) or '-'} |")
    if a["missing_clips"]:
        lines += ["", "## Missing / unmeasured", ""]
        for m in a["missing_clips"]:
            detail = ", ".join(m["missing"] + [f"{s}: {e}" for s, e in m["errors"].items()])
            lines.append(f"- {m['shot']}: {detail}")
    (WORK / "report.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=RS.MANIFEST)
    p.add_argument("--clip", help="measure one frozen clip; compare always requires the complete set")
    p.add_argument("stage", choices=("measure", "compare"))
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    p.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    p.add_argument("--candidate-dir", help="receipt-bound candidate directory; defaults to frozen study media/candidate")
    p.add_argument("--default-dir", help="receipt-bound baseline directory; defaults to frozen study media/default")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--hard-meters", default=",".join(VALIDATED),
                   help="comma-separated hard damage flags (default: synthetic-validated meters)")
    p.add_argument("--chroma-tol", type=float, default=CHROMA_TOL,
                   help="relative chroma-peak increase tolerance, fraction (0.1 = 10%%)")
    p.add_argument("--strength-tol", type=float, default=STRENGTH_TOL)
    args = p.parse_args()
    global WORK
    args.study, args.manifest_sha256 = RS.load(args.manifest)
    args.clips = {c["key"]: c for c in args.study["clips"]}
    if tuple(args.study["metric_frames"]) != tuple(IDX):
        raise ValueError("metric sampling differs from frozen manifest")
    WORK = RS.work(args.study) / "metrics"
    args.default_dir = args.default_dir or str(RS.media(args.study, "default"))
    args.candidate_dir = args.candidate_dir or str(RS.media(args.study, "candidate"))
    if args.stage == "measure":
        measure(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
