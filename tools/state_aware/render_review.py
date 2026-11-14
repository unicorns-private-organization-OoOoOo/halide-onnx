"""Render the director (SD) review file from the director's decision trace (rule1 json).

Usage: python -B render_review.py <trace.json> <clip> <start> <seconds> <jd4_mkv>
Reads chosen emult from the trace, renders D>J>F at that emult, SEI/mux with the
JD4 file's measured (MaxCLL, MaxFALL) so both files carry identical metadata.
"""
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
import json

import numpy as np

import render_ab as R

trace_path, clip, clip_key, start_s, sec_s, jd4_path = sys.argv[1:7]
START, SECONDS = float(start_s), float(sec_s)
trace = json.loads(Path(trace_path).read_text())
EMULT = round(trace["best"][0], 4) if "rule1" in Path(trace_path).name else 1.0
LOOK = round(trace["best"][0], 4) if "rule2" in Path(trace_path).name else 1.25
raw_bs = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", jd4_path,
                         "-map", "0:v:0", "-c", "copy", "-f", "hevc", "pipe:1"],
                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout
m = re.search(rb"\x00\x00\x00\x01\x4e\x01\x90\x04(.{4})", raw_bs)
LIGHT = (int.from_bytes(m.group(1)[:2], "big"), int.from_bytes(m.group(1)[2:], "big"))
inv = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
def clip_source(key):
    for s in inv["sources"]:
        stem = Path(s["path"]).stem[:24].replace(" ", "_")
        for frac in (0.3, 0.45, 0.65):
            if key == f"{s['title']}_{stem}_{int(max(0.0, s['duration'] * frac - SECONDS / 2))}s":
                return s
    raise SystemExit(f"no source for {key}")
src = clip_source(clip_key)

decode, height = R.decode_command(src, START, SECONDS)
size = R.WIDTH * height * 6
with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
    subprocess.run(decode, stdout=tmp, stderr=subprocess.DEVNULL, check=True)
    raw_path = tmp.name

out = Path("G:/state-aware/director/review") / f"{clip}_SD.mkv"
raw_hevc = out.with_suffix(".hevc")
fps = f"{src.get('fps', 24000 / 1001):.6f}"
p = subprocess.Popen([R.STREAM, str(R.WIDTH), str(height), "D>J>F", "1.6", "4", str(EMULT), str(LOOK)],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
p3 = subprocess.Popen(R.encode_command(height, fps, raw_hevc), stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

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
with open(raw_path, "rb") as f:
    while True:
        raw = f.read(size)
        if len(raw) != size:
            break
        frame = p.stdout.read(size)
        if len(frame) != size:
            break
        p3.stdin.write(frame)
t.join()
p.wait()
p3.stdin.close()
p3.wait()
Path(raw_path).unlink(missing_ok=True)
raw_hevc.write_bytes(R.insert_sei(raw_hevc.read_bytes(), R.hdr10_sei(*LIGHT)))
subprocess.run([R.FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-r", ("24000/1001" if abs(float(fps) - 24000 / 1001) < 1e-3 else f"{round(float(fps))}/1"), "-i", str(raw_hevc),
                "-c", "copy", "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
                "-color_range", "tv", str(out)], check=True)
raw_hevc.unlink(missing_ok=True)
readme = out.parent / "README.txt"
readme.write_text(f"clip {clip} start {START} len {SECONDS}\nJD4: {jd4_path} (emult 1.0)\n"
                  f"SD: D>J>F emult {EMULT} look {LOOK} (director decision trace {trace_path}):\n{json.dumps(trace)}\n"
                  f"both files MaxCLL {LIGHT[0]} MaxFALL {LIGHT[1]}\n")
print("wrote", out, "emult", EMULT, "look", LOOK, LIGHT, flush=True)
