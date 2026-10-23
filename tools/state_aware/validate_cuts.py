"""Cut detector validation: native sa_cutdetect vs shots.py on 2 trailers."""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import render_ab as R

CUT = "C:/converter-project/halide-onnx-scene-director/cmake-build-director/bin/Release/cut_probe.exe"
FF = R.FFMPEG

def run_trailer(source, seconds=60.0):
    w, h = 480, 270
    vf = f"scale={w}:{h}:flags=bitexact,format=gbrpf32le"
    cmd = [FF, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", source["path"],
           "-map", "0:v:0", "-t", f"{seconds:.1f}", "-vf", vf, "-f", "rawvideo", "pipe:1"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout
    n = len(raw) // (w * h * 12)
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as t:
        t.write(raw[:n * w * h * 12])
        inp = t.name
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as t:
        outp = t.name
    pr = subprocess.run([CUT, str(w), str(h), inp, outp, "1"], capture_output=True, text=True)
    Path(inp).unlink(missing_ok=True)
    rows = [l.split() for l in open(outp).read().splitlines()]
    Path(outp).unlink(missing_ok=True)
    print("native:", pr.stdout.strip(), pr.stderr.strip()[-200:] if pr.returncode else "", flush=True)
    return [(int(r[0]), float(r[1]), float(r[2])) for r in rows], h


def main():
    import shots as S
    inv = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    for title, part in [["alien_romulus", "ROMULUS"], ["barbie", "Full Trailer"]]:
        source = next(s for s in inv["sources"] if s["title"] == title and part in Path(s["path"]).name)
        rows, h = run_trailer(source)
        ref = json.loads(Path(f"G:/state-aware/director/{title}_shots.json").read_text())["cuts"]
        ref_frames = sorted(c["frame"] for c in ref if c["t"] < 60)
        got_all = [(f, max(dh, ds)) for _, (f, dh, ds) in enumerate(rows)]
        print(title, "ref<60s:", ref_frames, flush=True)
        tol = 3
        for thresh in (0.2, 0.3, 0.45, 0.6, 0.9):
            got = [f for f, s in got_all if s > thresh]
            match = sum(1 for r in ref_frames if any(abs(r - g) <= tol for g in got))
            fp = sum(1 for g in got if not any(abs(r - g) <= tol for r in ref_frames))
            f1 = 2 * match / max(len(ref_frames) + len(got), 1)
            print(title, f"t={thresh} match {match}/{len(ref_frames)} false {fp} f1={f1:.2f} got={got}", flush=True)


if __name__ == "__main__":
    main()
