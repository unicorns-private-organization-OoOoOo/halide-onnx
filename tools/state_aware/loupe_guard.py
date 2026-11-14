"""Loupe chromatic-visibility guard: per-shot source-vs-clean-render chroma-critic evidence and aggregate summary."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loupe_lint as L
import loupe_meters as LM
import loupe_damage as JD

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "cmake-build-director/loupe-guard"
PROBE = ROOT / "cmake-build-director/bin/Debug/halide_onnx_chroma_critic_probe.exe"
IDX = JD.IDX
REP = len(IDX) // 2
SOURCE_WHITE = 203.0
VISIBLE_PEAK = 1.0
METRICS = {"visibility": ("peak", "exceedance_fraction", "masked_response_mean"),
           "radial": ("signed_mean", "positive_mean", "regularized_log_mean"),
           "hue": ("chord_mean", "reliable_abs_angle_mean", "absolute_difference_mean")}


def shots():
    groups = {}
    for rec in LM.rated():
        groups.setdefault((rec["experiment"], rec["shot"]), []).append(rec)
    return [(f"{exp}_{shot}", sorted(rs, key=lambda r: r["rid"])[0])
            for (exp, shot), rs in sorted(groups.items())]


def decode_clean(ffmpeg, path, height, frames):
    vf = f"scale=1920:{height}:in_color_matrix=bt2020:in_range=tv:out_range=pc,format=gbrp16le"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path), "-map", "0:v:0",
           "-an", "-sn", "-frames:v", str(frames), "-vf", vf, "-f", "rawvideo", "pipe:1"]
    raw = LM.retry(lambda: subprocess.run(cmd, capture_output=True, check=True, timeout=600)).stdout
    return JD.codes_view(raw, height, frames)


def probe_frame(src_abs, out_abs, mask, height):
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        paths = {}
        for name, arr in (("source", src_abs), ("render", out_abs), ("mask", mask)):
            paths[name] = Path(td) / f"{name}.raw"
            arr.tofile(paths[name])
        cmd = [str(PROBE), str(paths["source"]), str(paths["render"]),
               "--raw", "1920", str(height), "--skin", str(paths["mask"]), "--json"]
        p = subprocess.run(cmd, capture_output=True, timeout=600)
        if p.returncode:
            raise RuntimeError(f"probe exit {p.returncode}: {p.stderr.decode(errors='replace')[-500:]}")
        return json.loads(p.stdout)


def measure_shot(rec, ffmpeg, ffprobe):
    key = LM.key_of(rec["rid"])
    h_lint, n = LM.lint_height(rec), rec["frames"] or 144
    src = L.decode(ffmpeg, rec["source"]["path"], float(rec["source"]["start"]),
                   rec["source"]["crop"], "bt709", h_lint, n)
    if len(src) <= max(IDX):
        raise RuntimeError(f"source decoded {len(src)} frames, need {max(IDX) + 1}")
    skin = JD.skin_upsampled(L.skin_mask(src[list(IDX)]), rec["height"])
    del src
    clean, _, height, frames = JD.clean_render(rec, ffmpeg, ffprobe)
    out = JD.frame_codes(decode_clean(ffmpeg, clean, height, frames), REP)
    work = WORK / "work" / key
    work.mkdir(parents=True, exist_ok=True)
    try:
        raw_path, height, frames, _ = LM.decode_shot(rec, work, ffmpeg, ffprobe)
        fb = 1920 * height * 6
        if frames <= max(IDX):
            raise RuntimeError(f"source decoded {frames} frames, need {max(IDX) + 1}")
        with open(raw_path, "rb") as f:
            f.seek(IDX[REP] * fb)
            chunk = f.read(fb)
        raw_path.unlink()
        if len(chunk) != fb:
            raise RuntimeError(f"short source frame read: {len(chunk)} != {fb}")
        src_frame = JD.frame_codes(JD.codes_view(chunk, height, 1), 0)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    src_abs = ((src_frame ** 2.4) @ L.M709_TO_2020.T * SOURCE_WHITE).astype("<f4")
    out_abs = L.pq_dec(out).astype("<f4")
    mask = skin[REP].astype("<f4")
    return probe_frame(src_abs, out_abs, mask, height), float(mask.mean())


def score(args):
    if not PROBE.exists():
        raise RuntimeError(f"probe missing: {PROBE}; build halide_onnx_chroma_critic_probe first")
    LM.setup_paths(args.ffmpeg)
    LM.WORK = WORK
    JD.WORK = WORK
    (WORK / "score").mkdir(exist_ok=True)
    items = shots()
    done = 0
    for i, (key, rec) in enumerate(items):
        if i % args.shards != args.shard:
            continue
        if args.limit and done >= args.limit:
            break
        done += 1
        outp = WORK / "score" / f"{key}.json"
        if outp.exists():
            continue
        result = {"shot": key, "title": rec["title"], "rid": rec["rid"], "experiment": rec["experiment"],
                  "frame": IDX[REP], "frame_index": REP, "height": rec["height"],
                  "budget_factor": rec["bf"], "amp_max": rec["amp"],
                  "skin_fraction": None, "evidence": None, "error": None}
        try:
            result["evidence"], result["skin_fraction"] = measure_shot(rec, args.ffmpeg, args.ffprobe)
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
        tmp = outp.with_suffix(".tmp")
        tmp.write_text(json.dumps(LM.clean(result), indent=1))
        os.replace(tmp, outp)
        ev = result["evidence"] or {}
        peak = ((ev.get("global") or {}).get("visibility") or {}).get("peak")
        print(f"score {i + 1}/{len(items)} {key} peak={LM.fmt(peak)} error={result['error']}", flush=True)


def regions(rows, name):
    return [(r["evidence"].get(name) or {}) for r in rows]


def values(regs, group, key):
    return [(reg.get(group) or {}).get(key) for reg in regs]


def dist(vals):
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if not v.size:
        return None
    q = np.percentile(v, [25, 50, 75, 90])
    return {"n": int(v.size), "min": float(v.min()), "p25": float(q[0]), "median": float(q[1]),
            "p75": float(q[2]), "p90": float(q[3]), "max": float(v.max()), "mean": float(v.mean())}


def region_stats(regs):
    stats = {g: {k: dist(values(regs, g, k)) for k in keys} for g, keys in METRICS.items()}
    stats["coverage"] = dist([reg.get("coverage") for reg in regs])
    stats["profile_set_status"] = dict(Counter((reg.get("visibility") or {}).get("profile_set_status")
                                               for reg in regs))
    stats["visible"] = sum(1 for p in values(regs, "visibility", "peak")
                           if p is not None and p >= VISIBLE_PEAK)
    stats["any_exceedance"] = sum(1 for e in values(regs, "visibility", "exceedance_fraction")
                                  if e is not None and e > 0)
    stats["measured"] = sum(1 for reg in regs if reg.get("coverage") is not None)
    return stats


def stat_line(name, d):
    if d is None:
        return f"| {name} | 0 | - | - | - | - | - | - |"
    return (f"| {name} | {d['n']} | {LM.fmt(d['min'])} | {LM.fmt(d['p25'])} | {LM.fmt(d['median'])} "
            f"| {LM.fmt(d['p75'])} | {LM.fmt(d['p90'])} | {LM.fmt(d['max'])} |")


def write_report(a):
    lines = ["# Loupe chromatic-visibility guard", "",
             "Source vs clean D>J>V render scored by the chroma-critic probe on absolute-linear BT.2020 RGB",
             f"(source: BT.709 gamma-2.4 at {SOURCE_WHITE:.0f}-nit white; render: PQ-decoded nits),",
             f"representative frame {a['frame']} of {a['frames_sampled']}, full 1920xH frames,",
             "YuNet skin mask upsampled from lint resolution.", "",
             f"- shots: {a['scored']} scored / {a['shots']} total, {len(a['errors'])} errors",
             f"- model-visible chromatic change (visibility peak >= {a['visible_peak_threshold']}): "
             f"global {a['global']['visible']}/{a['scored']}, skin {a['skin']['visible']}/{a['scored']}",
             f"- any threshold exceedance: global {a['global']['any_exceedance']}, skin {a['skin']['any_exceedance']}",
             f"- skin region measured on {a['skin']['measured']}/{a['scored']} shots", "",
             "Descriptive guard-signal summary (nominal research critic config); not a verdict.", ""]
    for name in ("global", "skin"):
        st = a[name]
        lines += [f"## {name.capitalize()}", "",
                  "| metric | n | min | p25 | median | p75 | p90 | max |",
                  "|---|---|---|---|---|---|---|---|"]
        for group, keys in METRICS.items():
            lines += [stat_line(f"{group}.{k}", st[group][k]) for k in keys]
        lines += [stat_line("coverage", st["coverage"]), "",
                  f"profile_set_status: {st['profile_set_status']}", ""]
    lines += ["## Skin coverage (mask fraction of frame)", "", stat_line("skin_fraction", a["skin_fraction"]),
              "", "## Per-shot (sorted by global peak)", "",
              "| shot | title | global peak | skin peak | skin fraction |", "|---|---|---|---|---|"]
    for r in sorted(a["per_shot"], key=lambda r: -(r["global_peak"] or 0)):
        lines.append(f"| {r['shot']} | {r['title']} | {LM.fmt(r['global_peak'])} "
                     f"| {LM.fmt(r['skin_peak'])} | {LM.fmt(r['skin_fraction'])} |")
    if a["errors"]:
        lines += ["", "## Errors", ""] + [f"- {e['shot']}: {e['error']}" for e in a["errors"]]
    (WORK / "report.md").write_text("\n".join(lines) + "\n")


def analyze(args):
    rows = [json.loads(p.read_text()) for p in sorted((WORK / "score").glob("*.json"))]
    ok = [r for r in rows if r.get("evidence")]
    a = {"shots": len(rows), "scored": len(ok),
         "errors": [{"shot": r["shot"], "rid": r["rid"], "error": r.get("error")}
                    for r in rows if not r.get("evidence")],
         "probe": str(PROBE), "frame": IDX[REP], "frames_sampled": list(IDX),
         "source_white_nits": SOURCE_WHITE, "visible_peak_threshold": VISIBLE_PEAK,
         "global": region_stats(regions(ok, "global")), "skin": region_stats(regions(ok, "skin")),
         "skin_fraction": dist([r.get("skin_fraction") for r in ok]),
         "per_shot": [{"shot": r["shot"], "title": r["title"],
                       "global_peak": ((r["evidence"].get("global") or {}).get("visibility") or {}).get("peak"),
                       "skin_peak": (((r["evidence"].get("skin") or {}).get("visibility") or {}).get("peak")),
                       "skin_fraction": r.get("skin_fraction")} for r in ok]}
    (WORK / "analysis.json").write_text(json.dumps(LM.clean(a), indent=1))
    write_report(a)
    print(f"analyze: {a['scored']}/{a['shots']} scored, "
          f"visible global={a['global']['visible']} skin={a['skin']['visible']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("score", "analyze"))
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    p.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    LM.below_normal()
    if args.stage == "score":
        score(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
