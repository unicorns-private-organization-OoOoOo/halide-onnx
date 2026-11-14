"""Step 4: is the dark blockiness from NVENC (cq16), not the chain? Decoded mkv vs pre-encode stream output."""
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import scipy.ndimage as nd

import render_ab as R
import observe as O

FF = R.FFMPEG
AB = Path("G:/state-aware/ab")
KEY = json.loads((AB / "key.json").read_text())


def decode_mkv(path, height):
    cmd = [FF, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path),
           "-map", "0:v:0", "-vf", f"scale={R.WIDTH}:{height}:in_range=tv:out_range=pc:flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le",
           "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout


def stream_window(source, start, seconds, order, height):
    decode, _ = R.decode_command(source, start, seconds)
    size = R.WIDTH * height * 6
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        subprocess.run(decode, stdout=tmp, stderr=subprocess.DEVNULL, check=True)
        raw_path = tmp.name
    p = subprocess.Popen([R.STREAM, str(R.WIDTH), str(height), order, "1.6", "4", "1"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def feed():
        with open(raw_path, "rb") as f:
            while chunk := f.read(1 << 20):
                try:
                    p.stdin.write(chunk)
                except BrokenPipeError:
                    return
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    outs = []
    with open(raw_path, "rb") as f:
        while True:
            raw = f.read(size)
            if len(raw) != size:
                break
            out = p.stdout.read(size)
            if len(out) != size:
                break
            outs.append(out)
    t.join()
    p.wait()
    Path(raw_path).unlink(missing_ok=True)
    return outs


def dark_psnr(a, b, dark):
    d = dark & (a > 0)
    if d.sum() < 500:
        return float("nan")
    mse = float(np.mean((a.astype(np.float64)[d] - b.astype(np.float64)[d]) ** 2))
    return 10 * np.log10(1023.0 ** 2 / mse) if mse > 0 else float("inf")


def compare(clip, source, start, seconds=10.0):
    assignment = KEY[clip]
    files = {v: AB / f"{clip}_{k}.mkv" for v, k in (("base", assignment["base"]), ("jd4", assignment["jd4"]))}
    _, height = R.decode_command(source, start, seconds)
    size = R.WIDTH * height * 6
    out = {}
    for variant, path in files.items():
        order = "F" if variant == "base" else "D>J>F"
        raw_dec = decode_mkv(path, height)
        pre = stream_window(source, start, seconds, order, height)
        n = min(len(raw_dec) // size, len(pre))
        br, psnrs, bpre, bdec, hpre, hdec = [], 0.0, [], [], [], []
        for i in range(n):
            dec = np.frombuffer(raw_dec[i * size:(i + 1) * size], "<u2").reshape(3, height, R.WIDTH) >> 6
            pr = np.frombuffer(pre[i], "<u2").reshape(3, height, R.WIDTH) >> 6
            dc = np.stack([R.PQ_NITS[dec[2]], R.PQ_NITS[dec[0]], R.PQ_NITS[dec[1]]], -1).astype(np.float32)
            pc = np.stack([R.PQ_NITS[pr[2]], R.PQ_NITS[pr[0]], R.PQ_NITS[pr[1]]], -1).astype(np.float32)
            dy = (dc @ O.Y2020).astype(np.float32)
            py = (pc @ O.Y2020).astype(np.float32)
            dark = nd.uniform_filter(py[::2, ::2], 5) < 5.0
            psnrs += dark_psnr(dec[0].astype(np.float32), pr[0].astype(np.float32), np.repeat(np.repeat(dark, 2, 0), 2, 1)[:height, :R.WIDTH])
            bpre.append(O.blockiness(O.pq_encode(py[::2, ::2]), dark))
            bdec.append(O.blockiness(O.pq_encode(dy[::2, ::2]), dark))
            hp = lambda c, m: float(np.sqrt(np.mean((c - nd.gaussian_filter(c, 0.5))[m] ** 2)))
            hpre.append(hp(O.pq_encode(py[::2, ::2]), dark))
            hdec.append(hp(O.pq_encode(dy[::2, ::2]), dark))
        probe = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path),
                                "-map", "0:v:0", "-f", "null", "-"], capture_output=True, text=True)
        fprobe = subprocess.run(["ffprobe", "-hide_banner", "-loglevel", "error", "-select_streams", "v:0",
                                 "-show_entries", "format=bit_rate,size,duration", "-of", "json", str(path)],
                                capture_output=True, text=True)
        fmt = json.loads(fprobe.stdout).get("format", {})
        out[variant] = {"frames": n, "bit_rate": fmt.get("bit_rate"), "size": fmt.get("size"),
                        "dark_psnr_db": round(psnrs / n, 2),
                        "block_pre": round(float(np.nanmedian(bpre)), 4),
                        "block_dec": round(float(np.nanmedian(bdec)), 4),
                        "block_amp_enc": round(float(np.nanmedian(bdec)) / float(np.nanmedian(bpre)), 4),
                        "hp_pre": round(float(np.nanmedian(hpre)), 4),
                        "hp_dec": round(float(np.nanmedian(hdec)), 4)}
    print(clip, json.dumps(out, indent=1), flush=True)
    return out


def main():
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    clips = json.loads(sys.argv[1])
    for title, clipkey, start in clips:
        source = next(s for s in inventory["sources"] if clipkey in Path(s["path"]).name)
        clip = next(k for k in KEY if k.startswith(title) and str(start) + "s" in k)
        compare(clip, source, start)


if __name__ == "__main__":
    main()
