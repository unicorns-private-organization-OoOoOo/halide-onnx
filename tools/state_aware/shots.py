"""Shot cut detection on downscaled source luma: histogram + structure diff, fade/flash handling."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import render_ab as R

W, H = 480, 270


def luma_frames(source, seconds=None):
    crop_w, crop_h, crop_x, crop_y = source.get("crop", [source["width"], source["height"], 0, 0])
    vf = f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y},scale={W}:{H},format=gray"
    cmd = [R.FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", source["path"],
           "-map", "0:v:0", "-an", "-sn", "-vf", vf]
    cmd += ["-t", f"{seconds:.3f}"] if seconds else []
    cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout
    n = len(raw) // (W * H)
    return np.frombuffer(raw[:n * W * H], "u1").reshape(n, H, W).astype(np.float32)


def detect(source, seconds=None, thresh=0.45):
    fr = luma_frames(source, seconds)
    n = len(fr)
    hist = np.stack([np.bincount(f.astype(np.int32).ravel(), minlength=256) for f in fr]).astype(np.float32)
    hist /= hist.sum(1, keepdims=True)
    dhist = np.abs(np.diff(hist, axis=0)).sum(1) / 2.0
    small = fr[:, ::4, ::4]
    dstruct = np.abs(np.diff(small, axis=0)).mean((1, 2)) / 255.0
    score = np.maximum(dhist, dstruct * 3.0)
    fps = float(source.get("fps", 24000 / 1001))
    cuts, i = [], 1
    flash = dhist < 0.12
    while i < n:
        if score[i - 1] > thresh and not (flash[i - 1] and i < n - 1 and score[i] > thresh):
            cuts.append(i)
            i += 2
        else:
            i += 1
    out = [{"frame": int(c), "t": round(c / fps, 3)} for c in cuts]
    log = Path("G:/state-aware/director") / f"{source['title']}_shots.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    shots = [{"id": k, "start": (out[k - 1]["t"] if k else 0.0), "end": (c["t"] if k < len(out) else n / fps)}
             for k, c in enumerate(out + [{"t": round(n / fps, 3)}])]
    log.write_text(json.dumps({"cuts": out, "shots": shots}, indent=1))
    return out, shots


def thumbs(source, shots, picks, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for k in picks:
        t = shots[k]["start"] + 0.5
        p = outdir / f"shot{k}_{t:.1f}s.png"
        subprocess.run([R.FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-nostdin",
                        "-ss", f"{t:.3f}", "-i", source["path"], "-frames:v", "1", str(p)], check=True)


def main():
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    for title, part in json.loads(sys.argv[1]):
        source = next(s for s in inventory["sources"] if s["title"] == title and part in Path(s["path"]).name)
        cuts, shots = detect(source)
        print(title, part, json.dumps(cuts), flush=True)
        thumbs(source, shots, list(range(min(5, len(shots)))), Path("G:/state-aware/director/cuts") / f"{title}_{part}")


if __name__ == "__main__":
    main()
