"""Re-encode JD4 72s window at cq12 + AQ tunings, compare dark blocking vs cq16 delivery."""
import json
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import scipy.ndimage as nd

import render_ab as R
import observe as O

STREAM = "C:/converter-project/halide-onnx-scene-director/cmake-build-director/bin/Release/state_aware_stream.exe"


def encode_variant(height, fps, path, extra):
    base = R.encode_command(height, fps, path)
    i = base.index("-cq") + 2
    return base[:i] + extra + base[i:]


def run_case(source, start, seconds, height, extra, tag):
    decode, _ = R.decode_command(source, start, seconds)
    size = R.WIDTH * height * 6
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        subprocess.run(decode, stdout=tmp, stderr=subprocess.DEVNULL, check=True)
        raw_path = tmp.name
    out_hevc = Path(tempfile.gettempdir()) / f"jd4_72_{tag}.hevc"
    p = subprocess.Popen([STREAM, str(R.WIDTH), str(height), "D>J>F", "1.6", "4", "1"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    fps = f"{source.get('fps', 24000 / 1001):.6f}"
    p3 = subprocess.Popen(encode_variant(height, fps, out_hevc, extra), stdin=subprocess.PIPE,
                          stderr=subprocess.DEVNULL)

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
    pres, n = [], 0
    with open(raw_path, "rb") as f:
        while True:
            raw = f.read(size)
            if len(raw) != size:
                break
            frame = p.stdout.read(size)
            if len(frame) != size:
                break
            pres.append(frame)
            p3.stdin.write(frame)
            n += 1
    t.join()
    p.wait()
    p3.stdin.close()
    p3.wait()
    dec_raw = subprocess.run([R.FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(out_hevc),
                              "-map", "0:v:0", "-vf", f"scale={R.WIDTH}:{height}:in_range=tv:out_range=pc,format=gbrp16le",
                              "-f", "rawvideo", "pipe:1"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout
    bpre, bdec, ps = [], [], 0.0
    for i in range(n):
        pr = np.frombuffer(pres[i], "<u2").reshape(3, height, R.WIDTH) >> 6
        dc = np.frombuffer(dec_raw[i * size:(i + 1) * size], "<u2").reshape(3, height, R.WIDTH) >> 6
        pc = np.stack([R.PQ_NITS[pr[2]], R.PQ_NITS[pr[0]], R.PQ_NITS[pr[1]]], -1).astype(np.float32)
        dcc = np.stack([R.PQ_NITS[dc[2]], R.PQ_NITS[dc[0]], R.PQ_NITS[dc[1]]], -1).astype(np.float32)
        py = (pc @ O.Y2020).astype(np.float32)
        dy = (dcc @ O.Y2020).astype(np.float32)
        dark = nd.uniform_filter(py[::2, ::2], 5) < 5.0
        bpre.append(O.blockiness(O.pq_encode(py[::2, ::2]), dark))
        bdec.append(O.blockiness(O.pq_encode(dy[::2, ::2]), dark))
        d = np.repeat(np.repeat(dark, 2, 0), 2, 1)[:height, :R.WIDTH]
        m = d & (pr[0] > 0)
        mse = float(np.mean((dc[0].astype(np.float64)[m] - pr[0].astype(np.float64)[m]) ** 2)) if m.sum() > 500 else np.nan
        ps += 10 * np.log10(1023.0 ** 2 / mse) if mse and mse > 0 else 0.0
    mb = out_hevc.stat().st_size / 1e6
    print(tag, json.dumps({"frames": n, "MB": round(mb, 2), "mbit_s": round(mb * 8 / seconds, 2),
                           "dark_psnr_db": round(ps / n, 2),
                           "block_pre": round(float(np.nanmedian(bpre)), 4),
                           "block_dec": round(float(np.nanmedian(bdec)), 4),
                           "block_amp_enc": round(float(np.nanmedian(bdec)) / float(np.nanmedian(bpre)), 4)}), flush=True)
    out_hevc.unlink(missing_ok=True)


inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
src = next(s for s in inventory["sources"] if "ROMULUS" in Path(s["path"]).name)
_, h = R.decode_command(src, 72, 10.0)
run_case(src, 72, 10.0, h, ["-cq", "12"], "cq12")
