"""R1: degradation dataset (degraded/clean 256x256 patch pairs) from train-split 4K 10-bit sources."""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

OUT = Path("G:/state-aware/restore")
FF = str(Path("C:/converter-project/halide-onnx-lib/cmake-build-release/_deps/ffmpegsdk-src/bin") / "ffmpeg.exe")
PATCH, PER_FRAME, FRAMES_PER_SRC = 256, 8, 12


def decode_full(source, t, nframes=4):
    crop = source.get("crop", [source["width"], source["height"], 0, 0])
    cw, ch, cx, cy = crop
    vf = (f"crop={cw}:{ch}:{cx}:{cy},scale=1920:{int(round(ch * 1920 / cw / 2)) * 2}"
          ":flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le")
    cmd = [FF, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{t:.2f}", "-i", source["path"],
           "-map", "0:v:0", "-frames:v", str(nframes), "-vf", vf, "-f", "rawvideo", "pipe:1"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout
    h = int(round(ch * 1920 / cw / 2)) * 2
    size = 1920 * h * 6
    n = len(raw) // size
    return [np.frombuffer(raw[i * size:(i + 1) * size], "<u2").reshape(3, h, 1920) for i in range(n)], h


def degradations(clean16, rng, h):
    c = clean16.astype(np.float32)
    ops = []
    kind = rng.choice(["quant8", "quant8d", "hevc", "blur", "downup", "grain", "combo"])
    ops.append(kind)
    if kind in ("quant8", "combo"):
        c = np.round(c / 256.0) * 256.0
    if kind in ("quant8d",):
        c = np.round((c + rng.integers(0, 256, c.shape).astype(np.float32)) / 256.0) * 256.0 - 128.0
    if kind in ("blur", "combo"):
        import scipy.ndimage as nd
        for ch in range(3):
            c[ch] = nd.gaussian_filter(c[ch], rng.uniform(0.5, 1.2))
    if kind in ("downup",):
        import cv2
        f = rng.choice([2, 4])
        ph, pw = c.shape[1], c.shape[2]
        small = np.stack([cv2.resize(c[ch], (pw // f, ph // f), interpolation=cv2.INTER_AREA) for ch in range(3)])
        c = np.stack([cv2.resize(small[ch], (pw, ph), interpolation=cv2.INTER_CUBIC) for ch in range(3)])
    if kind in ("hevc", "combo"):
        ph, pw = c.shape[1], c.shape[2]
        with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as t:
            t.write(c.astype("<u2").tobytes())
            inp = t.name
        qp = rng.choice([30, 34, 38])
        enc = [FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gbrp16le",
               "-s", f"{pw}x{ph}", "-i", inp, "-c:v", "hevc_nvenc", "-preset", "p1", "-rc", "constqp",
               "-qp", str(qp), "-f", "hevc", "-"]
        dec = subprocess.run(enc, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        Path(inp).unlink(missing_ok=True)
        if dec.returncode == 0 and len(dec.stdout) > 1000:
            back = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
                                   "-vf", "format=gbrp16le", "-f", "rawvideo", "pipe:1"],
                                  input=dec.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            if back.returncode == 0 and len(back.stdout) == c.size * 2:
                c = np.frombuffer(back.stdout, "<u2").reshape(3, ph, pw).astype(np.float32)
                ops.append(f"hevc{qp}")
    if kind in ("grain",):
        keep = rng.random() < 0.5
        if keep:
            c = np.clip(c + rng.normal(0, 0.0, c.shape), 0, 65535)
            ops.append("grain_keep")
        else:
            import scipy.ndimage as nd
            for ch in range(3):
                c[ch] = nd.uniform_filter(c[ch], 3)
            ops.append("grain_remove")
        c = np.clip(c + rng.normal(0, rng.uniform(100, 400), c.shape), 0, 65535)
        ops.append("grain_add")
    return np.clip(c, 0, 65535).astype("<u2"), "+".join(ops)


def main():
    n_pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    inv = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    split = json.loads(Path("C:/converter-project/halide-onnx-scene-director/tools/state_aware/split.json").read_text())
    cands = [s for s in inv["sources"] if s["title"] in split["train"] and s["pix_fmt"] == "yuv420p10le"
             and s["width"] == 3840]
    print(f"{len(cands)} 4K10 train sources", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "clean").mkdir(exist_ok=True)
    (OUT / "degraded").mkdir(exist_ok=True)
    manifest, made = [], 0
    per_src = max(1, n_pairs // len(cands))
    for s in cands:
        dur = s["duration"]
        for f in range(FRAMES_PER_SRC):
            if made >= n_pairs:
                break
            t = dur * (0.1 + 0.8 * rng.random())
            try:
                frames, h = decode_full(s, t)
            except subprocess.CalledProcessError:
                continue
            for fr in frames:
                for _ in range(PER_FRAME):
                    if made >= n_pairs:
                        break
                    x = rng.randrange(0, 1920 - PATCH)
                    y = rng.randrange(0, h - PATCH)
                    clean = fr[:, y:y + PATCH, x:x + PATCH]
                    deg, ops = degradations(clean, np_rng, h)
                    np.save(OUT / "clean" / f"{made:05d}.npy", clean)
                    np.save(OUT / "degraded" / f"{made:05d}.npy", deg)
                    manifest.append({"id": made, "title": s["title"], "t": round(t, 2), "x": x, "y": y, "ops": ops})
                    made += 1
        print(f"{s['title']}: {made} pairs", flush=True)
    (OUT / "manifest.json").write_text(json.dumps({"seed": seed, "pairs": manifest}, indent=0))
    print(f"done: {made} pairs", flush=True)


if __name__ == "__main__":
    main()
