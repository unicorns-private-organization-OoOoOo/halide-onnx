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
    "new_clipping": "> 0.1% of pixels within 0.5% of peak where the source is not near white",
    "shadow_crush": "> 5% of visible source shadows rendered below half their reference level",
    "skin_hue_drift": "worst 16x16 skin block median hue shift vs source > 8 degrees, or whole-skin median > 5 (ICtCp)",
    "skin_chroma_excess": "worst 16x16 skin block median chroma gain vs source > 1.45",
    "brightness_pumping": "render/source mean ratio changes > 10% between consecutive frames inside one source shot",
}
BLOCK = 16


def pq_enc(nits):
    m1, m2, c1, c2, c3 = PQ
    y = np.clip(nits / 10000, 0, 1) ** m1
    return ((c1 + c2 * y) / (1 + c3 * y)) ** m2


def pq_dec(e):
    m1, m2, c1, c2, c3 = PQ
    p = np.clip(e, 0, 1) ** (1 / m2)
    return 10000 * (np.maximum(p - c1, 0) / (c2 - c3 * p)) ** (1 / m1)


def decode(ffmpeg, path, start, crop, matrix, height, frames=144, timeout=600):
    vf = (f"crop={crop[0]}:{crop[1]}:{crop[2]}:{crop[3]}," if crop else "") + \
         f"scale={W}:{height}:in_color_matrix={matrix}:in_range=tv:out_range=pc,format=gbrp16le"
    pre = ["-ss", f"{start:.3f}"] if start is not None else []
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", *pre, "-i", str(path), "-map", "0:v:0",
           "-an", "-sn", "-frames:v", str(frames), "-vf", vf, "-f", "rawvideo", "pipe:1"]
    while True:
        try:
            raw = subprocess.run(cmd, capture_output=True, check=True, timeout=timeout).stdout
            break
        except subprocess.TimeoutExpired:
            print(f"decode timeout after {timeout}s, retry: {path}", flush=True)
    a = np.frombuffer(raw, "<u2").astype(np.float32) / 65535
    return a.reshape(-1, 3, height, W)[:, [2, 0, 1]].transpose(0, 2, 3, 1)


def ictcp(nits):
    return pq_enc(nits @ LMS.T) @ ICT.T


def block_medians(values, mask, frames):
    h, w = mask.shape[1] // BLOCK * BLOCK, mask.shape[2] // BLOCK * BLOCK
    hb, wb = h // BLOCK, w // BLOCK
    mb = mask[:frames, :h, :w].reshape(frames, hb, BLOCK, wb, BLOCK)
    total = mb.sum(axis=(0, 2, 4))
    vb = values[:frames, :h, :w].reshape(frames, hb, BLOCK, wb, BLOCK)
    out = []
    for by, bx in zip(*np.nonzero(total >= 100)):
        sel = mb[:, by, :, bx, :]
        out.append((float(np.median(vb[:, by, :, bx, :][sel])), int(by) * BLOCK, int(bx) * BLOCK))
    return out


def lint(source_rgb, render_rgb, skin=None, peak=1000.0, code=1 / 255):
    n = min(len(source_rgb), len(render_rgb))
    src = (source_rgb[:n] ** 2.4) @ M709_TO_2020.T
    out = pq_dec(render_rgb[:n])
    base = 203.0 * src
    y_out, y_base = out @ WGT, base @ WGT
    ratio = np.log(np.maximum(y_out.mean(axis=(1, 2)), 1e-6) / np.maximum(y_base.mean(axis=(1, 2)), 1e-6))
    v = np.maximum(src @ WGT, 0) ** (1 / 2.4)
    cut = np.abs(np.diff(v, axis=0)).mean(axis=(1, 2)) > 0.08
    steps = np.abs(np.diff(ratio))[~cut]
    m = {"frames": n, "cuts": int(cut.sum()), "pumping_max": float(steps.max()) if steps.size else 0.0}
    m["near_peak_fraction"] = float(((y_out >= 0.995 * peak)).mean(axis=(1, 2)).max())
    shadow = (v > 4 * code) & (v < 0.25)
    m["shadow_crush"] = float(((y_out < 0.5 * y_base) & shadow).sum() / max(shadow.sum(), 1))
    m["source_near_white"] = float((v > 0.98).mean())
    S, R = ictcp(base), ictcp(out)
    cs = np.hypot(S[..., 1], S[..., 2])
    skin = (np.zeros_like(cs, bool) if skin is None else skin[:n]) & (cs > 0.004) & (S[..., 0] > 0.05)
    if skin.sum() >= 200:
        s1, s2 = S[..., 1][skin], S[..., 2][skin]
        r1, r2 = R[..., 1][skin], R[..., 2][skin]
        d = np.zeros_like(cs)
        d[skin] = np.degrees(np.angle(np.exp(1j * (np.arctan2(r2, r1) - np.arctan2(s2, s1)))))
        g = np.hypot(R[..., 1], R[..., 2]) / np.maximum(cs, 1e-6)
        m["skin_hue_shift"] = float(np.median(d[skin]))
        m["skin_hue_abs_p95"] = float(np.percentile(np.abs(d[skin]), 95))
        m["skin_chroma_gain"] = float(np.median(g[skin]))
        m["skin_fraction"] = float(skin.mean())
        hb, gb = block_medians(d, skin, n), block_medians(g, skin, n)
        if hb:
            worst = max(hb, key=lambda t: abs(t[0]))
            m["skin_hue_block_worst"], m["skin_hue_block_at"] = worst[0], [worst[1], worst[2]]
            m["skin_chroma_block_worst"], m["skin_chroma_block_at"] = max(gb)[0], [max(gb)[1], max(gb)[2]]
    fired = []
    if m["near_peak_fraction"] > 0.001 and m["source_near_white"] < m["near_peak_fraction"] / 2:
        fired.append("new_clipping")
    if m["shadow_crush"] > 0.05:
        fired.append("shadow_crush")
    if abs(m.get("skin_hue_block_worst", 0)) > 8 or abs(m.get("skin_hue_shift", 0)) > 5:
        fired.append("skin_hue_drift")
    if m.get("skin_chroma_block_worst", 0) > 1.45:
        fired.append("skin_chroma_excess")
    if m["pumping_max"] > np.log(1.1):
        fired.append("brightness_pumping")
    return {"fired": fired, "measures": m}


def align(src, out):
    ys, yr = src.mean(-1).reshape(len(src), -1), out.mean(-1).reshape(len(out), -1)
    n = len(src) - len(out)
    score = [np.mean([np.corrcoef(ys[k + t], yr[t])[0, 1] for t in range(0, len(out), 6)]) for k in range(n + 1)]
    return int(np.argmax(score)), float(max(score))


def face_boxes(source_rgb):
    import cv2
    cascades = [cv2.CascadeClassifier(cv2.data.haarcascades + n) for n in
                ("haarcascade_frontalface_alt2.xml", "haarcascade_profileface.xml")]
    h, w = source_rgb.shape[1:3]
    boxes = [[] for _ in range(len(source_rgb))]
    for t in range(0, len(source_rgb), 4):
        gray = cv2.cvtColor((source_rgb[t] * 255).clip(0, 255).astype("uint8"), cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        found = []
        for c in cascades:
            for (x, y, bw, bh) in c.detectMultiScale(gray, 1.1, 4, minSize=(max(16, w // 24), max(16, w // 24))):
                found.append((x, y, bw, bh))
        for k in range(t, min(t + 4, len(source_rgb))):
            boxes[k] = found
    return boxes


def skin_mask(source_rgb, min_area=150, require_face=True):
    from scipy import ndimage as nd
    y = 16 + 219 * (0.2126 * source_rgb[..., 0] + 0.7152 * source_rgb[..., 1] + 0.0722 * source_rgb[..., 2])
    cb = 128 + 224 * (source_rgb[..., 2] - (y - 16) / 219) / 1.8556
    cr = 128 + 224 * (source_rgb[..., 0] - (y - 16) / 219) / 1.5748
    rough = (cb >= 85) & (cb <= 125) & (cr >= 135) & (cr <= 170) & (y >= 60) & (y <= 220)
    boxes = face_boxes(source_rgb) if require_face else None
    keep = np.zeros_like(rough)
    for t in range(len(rough)):
        labels, n = nd.label(nd.binary_opening(rough[t], iterations=1))
        for i, sl in enumerate(nd.find_objects(labels), 1):
            if sl is None:
                continue
            comp = labels[sl] == i
            area = int(comp.sum())
            bh, bw = comp.shape
            if not (area >= min_area and area / (bh * bw) >= 0.35 and 0.3 <= bh / bw <= 3.0):
                continue
            if boxes is not None:
                cy, cx = (sl[0].start + sl[0].stop) / 2, (sl[1].start + sl[1].stop) / 2
                if not any(x - 0.3 * bw2 <= cx <= x + 1.3 * bw2 and y - 0.3 * bh2 <= cy <= y + 1.6 * bh2
                           for (x, y, bw2, bh2) in boxes[t]):
                    continue
            keep[t][sl] |= comp
    return keep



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
        out = decode(args.ffmpeg, job["render"], job.get("render_start"), None, "bt2020", height)
        if job.get("render_start") is None:
            src = decode(args.ffmpeg, job["source"], job["start"], job["crop"], "bt709", height)
        else:
            wide = decode(args.ffmpeg, job["source"], job["start"] - 2, job["crop"], "bt709", height, len(out) + 96)
            k, corr = align(wide, out)
            src = wide[k:k + len(out)]
        results[job["id"]] = lint(src, out, skin_mask(src))
        if job.get("render_start") is not None:
            results[job["id"]]["measures"].update(offset_frames=k - 48, alignment_corr=corr)
        print(job["id"], results[job["id"]]["fired"], flush=True)
        args.output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
