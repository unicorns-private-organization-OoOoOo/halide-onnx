"""Loupe lint v1: source-relative defect rules for delivered HDR renders.

Each rule compares the render with the source mapped at 203-nit reference white, so a property
already present in the source never fires. Thresholds are provisional and listed in RULES.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

import metrics as M
from stages import WGT

W = 480
M709_TO_2020 = np.array([[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]])
LMS = np.array([[1688, 2146, 262], [683, 2951, 462], [99, 309, 3688]]) / 4096
ICT = np.array([[2048, 2048, 0], [6610, -13613, 7003], [17933, -17390, -543]]) / 4096
PQ = (0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875)
RULES = {
    "new_contour": "flat-region contour density >= 2x source and >= 0.5 per 1000 positions",
    "halo": "edge overshoot beyond source envelope p99 > 4 PQ codes",
    "new_clipping": "> 0.1% of pixels within 0.5% of peak where the source is not near white",
    "shadow_crush": "> 5% of visible source shadows rendered below half their reference level",
    "skin_hue_drift": "median skin hue shift vs source > 5 degrees (ICtCp)",
    "skin_chroma_excess": "median skin chroma gain vs source > 1.35 (LOOK intent is about 1.25)",
    "brightness_pumping": "render/source mean ratio changes > 10% between consecutive frames",
}


def pq_enc(nits):
    m1, m2, c1, c2, c3 = PQ
    y = np.clip(nits / 10000, 0, 1) ** m1
    return ((c1 + c2 * y) / (1 + c3 * y)) ** m2


def pq_dec(e):
    m1, m2, c1, c2, c3 = PQ
    p = np.clip(e, 0, 1) ** (1 / m2)
    return 10000 * (np.maximum(p - c1, 0) / (c2 - c3 * p)) ** (1 / m1)


def decode(ffmpeg, path, start, crop, matrix, height, frames=144):
    vf = (f"crop={crop[0]}:{crop[1]}:{crop[2]}:{crop[3]}," if crop else "") + \
         f"scale={W}:{height}:in_color_matrix={matrix}:in_range=tv:out_range=pc,format=gbrp16le"
    pre = ["-ss", f"{start:.3f}"] if start is not None else []
    raw = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", *pre, "-i", str(path), "-map", "0:v:0",
                          "-an", "-sn", "-frames:v", str(frames), "-vf", vf, "-f", "rawvideo", "pipe:1"],
                         capture_output=True, check=True, timeout=1800).stdout
    a = np.frombuffer(raw, "<u2").astype(np.float32) / 65535
    return a.reshape(-1, 3, height, W)[:, [2, 0, 1]].transpose(0, 2, 3, 1)


def ictcp(nits):
    return pq_enc(nits @ LMS.T) @ ICT.T


def lint(source_rgb, render_rgb, skin=None, peak=1000.0, code=1 / 255):
    n = min(len(source_rgb), len(render_rgb))
    src = (source_rgb[:n] ** 2.4) @ M709_TO_2020.T
    out = pq_dec(render_rgb[:n])
    base = 203.0 * src
    y_out, y_base = out @ WGT, base @ WGT
    ratio = np.log(np.maximum(y_out.mean(axis=(1, 2)), 1e-6) / np.maximum(y_base.mean(axis=(1, 2)), 1e-6))
    m = {"frames": n, "pumping_max": float(np.abs(np.diff(ratio)).max()) if n > 1 else 0.0}
    per = [M.frame_metrics(src[t], out[t], base[t], code, peak) for t in range(0, n, 6)]
    for key in ("contour_density", "contour_density_base", "halo_overshoot_p99", "near_peak_fraction"):
        m[key] = float(np.nanmax([p[key] for p in per]))
    v = np.maximum(src @ WGT, 0) ** (1 / 2.4)
    shadow = (v > 4 * code) & (v < 0.25)
    m["shadow_crush"] = float(((y_out < 0.5 * y_base) & shadow).sum() / max(shadow.sum(), 1))
    m["source_near_white"] = float((v > 0.98).mean())
    m["flicker_p95"] = M.temporal_flicker(list(src[:24]), list(out[:24]), list(base[:24]))["flicker_p95"]
    S, R = ictcp(base), ictcp(out)
    cs = np.hypot(S[..., 1], S[..., 2])
    skin = (np.zeros_like(cs, bool) if skin is None else skin[:n]) & (cs > 0.004) & (S[..., 0] > 0.05)
    if skin.sum() >= 200:
        d = np.degrees(np.angle(np.exp(1j * (np.arctan2(R[..., 2], R[..., 1]) - np.arctan2(S[..., 2], S[..., 1])))))
        m["skin_hue_shift"] = float(np.median(d[skin]))
        m["skin_chroma_gain"] = float(np.median((np.hypot(R[..., 1], R[..., 2]) / np.maximum(cs, 1e-6))[skin]))
        m["skin_fraction"] = float(skin.mean())
    fired = []
    if m["contour_density"] >= max(2 * m["contour_density_base"], 0.5):
        fired.append("new_contour")
    if m["halo_overshoot_p99"] > 4:
        fired.append("halo")
    if m["near_peak_fraction"] > 0.001 and m["source_near_white"] < m["near_peak_fraction"] / 2:
        fired.append("new_clipping")
    if m["shadow_crush"] > 0.05:
        fired.append("shadow_crush")
    if abs(m.get("skin_hue_shift", 0)) > 5:
        fired.append("skin_hue_drift")
    if m.get("skin_chroma_gain", 0) > 1.35:
        fired.append("skin_chroma_excess")
    if m["pumping_max"] > np.log(1.1):
        fired.append("brightness_pumping")
    return {"fired": fired, "measures": m}


def skin_mask(source_rgb):
    y = 16 + 219 * (0.2126 * source_rgb[..., 0] + 0.7152 * source_rgb[..., 1] + 0.0722 * source_rgb[..., 2])
    cb = 128 + 224 * (source_rgb[..., 2] - (y - 16) / 219) / 1.8556
    cr = 128 + 224 * (source_rgb[..., 0] - (y - 16) / 219) / 1.5748
    return (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173) & (y >= 40) & (y <= 230)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path, help="JSON list of {id, source, start, crop, render[, render_start]}")
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", required=True)
    args = parser.parse_args()
    results = json.loads(args.output.read_text()) if args.output.exists() else {}
    for job in json.loads(args.jobs.read_text()):
        if job["id"] in results:
            continue
        height = round(W * job["crop"][1] / job["crop"][0] / 2) * 2
        src = decode(args.ffmpeg, job["source"], job["start"], job["crop"], "bt709", height)
        out = decode(args.ffmpeg, job["render"], job.get("render_start"), None, "bt2020", height)
        results[job["id"]] = lint(src, out, skin_mask(src))
        print(job["id"], results[job["id"]]["fired"], flush=True)
        args.output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
