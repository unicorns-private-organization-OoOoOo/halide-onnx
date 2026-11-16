"""Frozen halo/CAMBI diagnostic controls: docs/research/loupe-decoupling-protocol.md."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import loupe_damage as D
import loupe_lint as L
import loupe_meters as LM
import loupe_structure as S
import metrics as M

ROOT = Path(__file__).resolve().parents[2]
TOL = 0.001
GAINS = (0.5, 0.8, 1.2, 1.6)
SHADOWS = (0.8, 0.6, 0.4, 0.2)
STEPS = (4, 8, 16, 32)
FRAMES = 4


def luminance(q):
    return L.pq_dec(q / 1023.0)


def codes(y):
    return 1023.0 * L.pq_enc(y)


def halo_score(out, base, masks):
    score = M.halo(out, base, masks["halo_zone"], masks["ring"])
    if not all(np.isfinite(v) for v in score.values()):
        raise ValueError("halo measurement support unavailable")
    return score


def halo_controls():
    base = np.broadcast_to(np.where(np.arange(512) < 256, 250.0, 550.0), (128, 512)).copy()
    ybase = luminance(base)
    source = np.repeat((ybase / 203.0)[..., None], 3, axis=2)
    masks = M.halo_masks(source, 1 / 255)
    support = ~masks["halo_zone"] & (ybase > 0)
    if not support.any():
        raise ValueError("exposure gain fitting support unavailable")
    panels = [("identity", "identity", 1.0, base)]
    panels += [(f"exposure_{g}", "exposure", g, codes(ybase * g)) for g in GAINS]
    for amplitude in (2, 4, 8, 16):
        out = base.copy()
        out[:, 250:254] -= amplitude
        out[:, 258:262] += amplitude
        panels.append((f"bipolar_{amplitude}", "target", amplitude, out))
    for sign, span in ((1, slice(258, 262)), (-1, slice(250, 254))):
        out = base.copy()
        out[:, span] += sign * 16
        panels.append((f"one_sided_{sign:+d}", "target", sign * 16, out))
    for gain in SHADOWS:
        out = ybase.copy()
        out[:, :256] *= gain
        panels.append((f"shadow_{gain}", "shadow", gain, codes(out)))
    panels += [(f"posterize_{s}", "posterize", s, np.round(base / s) * s) for s in STEPS]
    rows = []
    for name, kind, level, out in panels:
        gain = float(np.median(luminance(out)[support] / ybase[support]))
        adjusted = codes(gain * ybase)
        rows.append({"case": name, "kind": kind, "level": level, "gain": gain,
                     "fit_pixels": int(support.sum()), "zone_pixels": int(masks["halo_zone"].sum()),
                     "original": halo_score(out, base, masks),
                     "candidate": halo_score(out, adjusted, masks)})
    score = lambda r: r["candidate"]["halo_overshoot_p99"]
    failures = []
    for r in rows:
        if r["kind"] in ("identity", "exposure", "shadow") and abs(score(r)) > TOL:
            failures.append(f"{r['case']}: nuisance response exceeds {TOL} PQ codes")
        if r["kind"] == "target" and (score(r) <= TOL or
                abs(score(r) - r["original"]["halo_overshoot_p99"]) > TOL):
            failures.append(f"{r['case']}: target response not preserved")
    return {"candidate": "scalar exposure reference envelope", "tolerance_pq_codes": TOL,
            "cases": rows, "failures": failures, "survives_controls": not failures}


def run(command, cwd=None):
    p = subprocess.run(command, cwd=cwd, capture_output=True, timeout=300)
    if p.returncode:
        raise RuntimeError(f"command failed ({p.returncode}): {command}\n{p.stderr.decode(errors='replace')}")
    return p.stdout


def encode_panel(ffmpeg, q, path):
    rgb = np.repeat((q / 1023.0)[..., None], 3, axis=2)
    raw = D.codes_to_raw(rgb)
    S.encode(ffmpeg, raw * FRAMES, q.shape[0], path)


def encoded_steps(ffmpeg, path, height, width):
    raw = run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path),
               "-map", "0:v:0", "-frames:v", "1", "-an", "-sn", "-pix_fmt", "yuv444p10le",
               "-f", "rawvideo", "pipe:1"])
    expected = 3 * height * width * 2
    if len(raw) != expected:
        raise RuntimeError(f"decoded {len(raw)} bytes, expected {expected} for yuv444p10le")
    y = np.frombuffer(raw, dtype="<u2", count=height * width).reshape(height, width).astype(np.int32)
    if y.min() < 0 or y.max() > 1023:
        raise RuntimeError("decoded Y values outside 10-bit code range")
    delta = np.abs(np.diff(y, axis=1))
    nonzero = delta[delta > 0]
    values, counts = np.unique(nonzero, return_counts=True)
    return {"format": "yuv444p10le", "width": width, "height": height,
            "y_min": int(y.min()), "y_max": int(y.max()), "nonzero_edges": int(nonzero.size),
            "minimum": int(nonzero.min()) if nonzero.size else 0,
            "median": float(np.median(nonzero)) if nonzero.size else 0.0,
            "maximum": int(nonzero.max()) if nonzero.size else 0,
            "histogram": {str(v): int(n) for v, n in zip(values, counts)}}


def cambi(ffmpeg, dist, ref, contrast, log):
    feature = f"name=cambi\\:full_ref=true\\:eotf=pq\\:enc_bitdepth=10\\:max_log_contrast={contrast}"
    vf = ("[0:v]format=yuv420p10le[d];[1:v]format=yuv420p10le[r];"
          f"[d][r]libvmaf=feature='{feature}':n_threads=2:log_fmt=json:log_path={log.name}")
    run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(dist), "-i", str(ref),
         "-lavfi", vf, "-f", "null", "-"], cwd=log.parent)
    frames = json.loads(log.read_text())["frames"]
    if len(frames) != FRAMES:
        raise RuntimeError(f"CAMBI returned {len(frames)} frames, expected {FRAMES}")
    fields = ("cambi", "cambi_full_reference")
    if any(not all(k in f["metrics"] for k in fields) for f in frames):
        raise RuntimeError("installed CAMBI lacks required no-reference/full-reference fields")
    values = [{k: float(f["metrics"][k]) for k in fields} for f in frames]
    if any(not np.isfinite(v) for f in values for v in f.values()):
        raise RuntimeError("nonfinite CAMBI metric")
    return {"max_log_contrast": contrast, "frames": values,
            "output_nr": float(np.mean([f["cambi"] for f in values])),
            "full_ref": float(np.mean([f["cambi_full_reference"] for f in values]))}


def banding_controls(ffmpeg, work):
    base = np.broadcast_to(np.linspace(150.0, 650.0, 1920), (256, 1920)).copy()
    ybase = luminance(base)
    source = np.repeat((ybase / 203.0)[..., None], 3, axis=2)
    shadow = M.source_masks(source, 1 / 255)["shadow"]
    if not shadow.any():
        raise ValueError("banding shadow-control support unavailable")
    panels = [("identity", "identity", 1.0, base)]
    panels += [(f"exposure_{g}", "exposure", g, codes(ybase * g)) for g in GAINS]
    for gain in SHADOWS:
        out = ybase.copy()
        out[shadow] *= gain
        panels.append((f"shadow_{gain}", "shadow", gain, codes(out)))
    panels += [(f"posterize_{s}", "target", s, np.round(base / s) * s) for s in STEPS]
    rows, references = [], {}
    with tempfile.TemporaryDirectory(prefix="controls-", dir=work) as directory:
        directory = Path(directory)
        ref = directory / "reference.mp4"
        encode_panel(ffmpeg, base, ref)
        for i, (name, kind, level, out) in enumerate(panels):
            dist = ref if kind == "identity" else directory / f"{name}.mp4"
            if dist != ref:
                encode_panel(ffmpeg, out, dist)
            row = {"case": name, "kind": kind, "level": level,
                   "encoded_y_steps": encoded_steps(ffmpeg, dist, *base.shape)}
            for contrast in (2, 5):
                result = cambi(ffmpeg, dist, ref, contrast, directory / f"cambi-{contrast}.json")
                if kind == "identity":
                    references[contrast] = result["frames"]
                ref_values = [f["cambi"] for f in references[contrast]]
                result["reference_nr"] = float(np.mean(ref_values))
                result["reference_origin"] = "explicit reference-identity no-reference scores"
                for frame, ref_value in zip(result["frames"], ref_values):
                    frame["reference_nr"] = ref_value
                    expected = max(0.0, frame["cambi"] - ref_value)
                    if abs(expected - frame["cambi_full_reference"]) > 0.00001:
                        raise RuntimeError("installed CAMBI full-reference formula differs from declared control")
                row[f"range_{contrast}"] = result
            rows.append(row)
            if dist != ref:
                dist.unlink()
            print(f"CAMBI control {i + 1}/{len(panels)} complete", flush=True)
    failures = []
    for r in rows:
        candidate = r["range_5"]["full_ref"]
        if r["kind"] == "identity" and (candidate != 0 or r["range_2"]["full_ref"] != 0):
            failures.append("identity full-reference not zero")
        if r["kind"] in ("exposure", "shadow") and candidate > 0:
            failures.append(f"{r['case']}: positive nuisance response (exploratory convention)")
        if r["kind"] == "target" and candidate <= 0:
            failures.append(f"{r['case']}: no positive target response")
        if r["kind"] == "target" and r["level"] == 32 and candidate < r["range_2"]["full_ref"]:
            failures.append("posterize_32: strongest target response decreased")
    return {"candidate": "CAMBI fixed max_log_contrast=5", "cases": rows, "failures": failures,
            "survives_controls": not failures, "positivity_is_perceptual_threshold": False}


def report(result):
    halo, banding = result["halo"], result["banding"]
    lines = ["# Bounded halo/banding controls", "", f"ffmpeg: `{result['ffmpeg_version']}`", "",
             "Development controls only; no new film scores, human ratings, or gate promotion.", "",
             "## Halo", "", "| case | gain | original p99 | adjusted p99 | fit pixels |",
             "|---|---:|---:|---:|---:|"]
    for r in halo["cases"]:
        lines.append(f"| {r['case']} | {r['gain']:.6f} | {r['original']['halo_overshoot_p99']:.6f} | "
                     f"{r['candidate']['halo_overshoot_p99']:.6f} | {r['fit_pixels']} |")
    lines += ["", f"Survives controls: {halo['survives_controls']}."]
    lines += [f"- {reason}" for reason in halo["failures"]]
    lines += ["", "## CAMBI", "", "All scores are continuous diagnostics; positivity is not a calibrated flag.",
              "Reference NR scores are measured directly in the reference-identity run for each range.", "",
              "| case | FR range2 | FR range5 | NR out2 | NR ref2 | NR out5 | NR ref5 | Y-step max |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in banding["cases"]:
        a, b = r["range_2"], r["range_5"]
        lines.append(f"| {r['case']} | {a['full_ref']:.6f} | {b['full_ref']:.6f} | "
                     f"{a['output_nr']:.6f} | {a['reference_nr']:.6f} | {b['output_nr']:.6f} | "
                     f"{b['reference_nr']:.6f} | {r['encoded_y_steps']['maximum']} |")
    lines += ["", f"Survives controls: {banding['survives_controls']}."]
    lines += [f"- {reason}" for reason in banding["failures"]]
    lines += ["", "## Decision", "", result["decision"], "",
              "Candidate rejection is not proof that all decoupling is impossible. Secondary artifacts",
              "and the original zero-threshold convention limit family-exclusive interpretation."]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    p.add_argument("--work", type=Path, default=ROOT / "cmake-build-director/loupe-decoupling")
    args = p.parse_args()
    LM.below_normal()
    args.work.mkdir(parents=True, exist_ok=True)
    version = run([args.ffmpeg, "-version"]).decode(errors="replace").splitlines()[0]
    result = {"protocol": "docs/research/loupe-decoupling-protocol.md", "ffmpeg_version": version,
              "halo": halo_controls()}
    print("Halo controls complete", flush=True)
    result["banding"] = banding_controls(args.ffmpeg, args.work)
    survivors = [name for name in ("halo", "banding") if result[name]["survives_controls"]]
    result["survivors"] = survivors
    result["decision"] = ("Control survivors requiring the declared aggregate film comparison: " + ", ".join(survivors)
                          if survivors else "Both candidates rejected as decoupling fixes at the control stage. "
                          "Stop the bounded attempt; do not enter the film rerun. Existing meters remain reported-only.")
    temporary = args.work / "controls.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(args.work / "controls.json")
    (args.work / "report.md").write_text(report(result), encoding="utf-8")
    print(result["decision"], flush=True)


if __name__ == "__main__":
    main()
