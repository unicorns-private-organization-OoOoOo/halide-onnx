"""Blinded A/B HDR10 review clips from the locked test titles.

For each clip, the same SDR segment is converted two ways through the native chain (state_aware_stream):
  base = F            (v3 formation + common budget)
  jd4  = D>J>F        (D@4 deband + joint detail rule + v3 formation + common budget)
Each pair is written as <clip>_A.mkv / <clip>_B.mkv with a random A/B assignment. The key goes to key.json,
which the reviewer should not open until scoring is done. Encoding: HEVC Main10 (hevc_nvenc), PQ / BT.2020,
limited range, 1920 wide. Run: python render_ab.py [--check]"""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

import joint_sweep as JS
import stages as S

BIN = Path("C:/converter-project/halide-onnx-lib/cmake-build-release/_deps/ffmpegsdk-src/bin")
FFMPEG = str(BIN / "ffmpeg.exe")
STREAM = "C:/converter-project/halide-onnx-lib/cmake-build-release/bin/state_aware_stream.exe"
OUT = Path("G:/state-aware/ab")
SECONDS = 10.0
WIDTH = 1920
VARIANTS = {"base": "F", "jd4": "D>J>F"}


def geometry(source):
    crop_w, crop_h, crop_x, crop_y = source.get("crop", [source["width"], source["height"], 0, 0])
    return crop_w, crop_h, crop_x, crop_y, int(round(crop_h * WIDTH / crop_w / 2)) * 2


def decode_command(source, start, seconds, frames=None):
    crop_w, crop_h, crop_x, crop_y, height = geometry(source)
    vf = (f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y},scale={WIDTH}:{height}:flags=lanczos+accurate_rnd+full_chroma_int+bitexact"
          f":in_color_matrix=bt709:in_range=tv:out_range=pc,format=gbrp16le")
    command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", source["path"],
               "-map", "0:v:0", "-an", "-sn", "-vf", vf]
    command += ["-frames:v", str(frames)] if frames else ["-t", f"{seconds:.3f}"]
    return command + ["-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"], height


def encode_command(height, fps, path):
    return [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gbrp16le",
            "-s", f"{WIDTH}x{height}", "-r", fps, "-color_range", "pc", "-i", "pipe:0",
            "-vf", "scale=out_color_matrix=bt2020nc:in_range=pc:out_range=tv,format=p010le",
            "-c:v", "hevc_nvenc", "-profile:v", "main10", "-preset", "p7", "-rc", "vbr", "-cq", "16", "-b:v", "0",
            "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc", "-color_range", "tv",
            str(path)]


def render(source, start, order, path):
    decode, height = decode_command(source, start, SECONDS)
    fps = str(source.get("r_frame_rate") or source.get("fps") or "24000/1001")
    p1 = subprocess.Popen(decode, stdout=subprocess.PIPE)
    p2 = subprocess.Popen([STREAM, str(WIDTH), str(height), order, "1.6", "4"], stdin=p1.stdout, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE)
    p1.stdout.close()
    p3 = subprocess.Popen(encode_command(height, fps, path), stdin=p2.stdout)
    p2.stdout.close()
    p3.wait()
    err = p2.stderr.read().decode(errors="replace").strip().splitlines()
    p2.wait()
    p1.wait()
    if p1.returncode or p2.returncode or p3.returncode:
        raise RuntimeError(f"{path}: decode {p1.returncode} stream {p2.returncode} encode {p3.returncode}: {err[-3:]}")
    return err[-1] if err else ""


def check(source, start):
    """One frame through the streaming path vs the PNG-path reference (stages linearisation + native chain)."""
    decode, height = decode_command(source, start, SECONDS, frames=1)
    raw = subprocess.run(decode, capture_output=True, check=True).stdout
    planes = np.frombuffer(raw, "<u2").reshape(3, height, WIDTH)
    streamed = subprocess.run([STREAM, str(WIDTH), str(height), "D>J>F", "1.6", "4"], input=raw, capture_output=True, check=True).stdout
    native_codes = np.frombuffer(streamed, "<u2").reshape(3, height, WIDTH).astype(np.float64) / 64.0
    rgb = np.stack([planes[2], planes[0], planes[1]], -1).astype(np.float64) / S.SWSCALE_FULL_SCALE
    x0 = np.clip((np.clip(rgb, 0, 1) ** S.GAMMA) @ S.M709_TO_2020.T, 0, 1)
    JS.WORK.mkdir(parents=True, exist_ok=True)
    JS.write(x0, JS.WORK / "c.x0")
    nits = JS.native(JS.WORK / "c.x0", height, WIDTH, "D>J>F@4", 1.6, JS.WORK / "c.out")
    reference = np.round(1023.0 * S.pq_encode(nits))
    gbr = np.stack([native_codes[2], native_codes[0], native_codes[1]], -1)
    d = np.abs(gbr - reference)
    print(f"stream vs chain: mean {d.mean():.4f} code, p99 {np.percentile(d, 99):.1f}, max {d.max():.0f}, "
          f"frac != {(d > 0).mean():.2e}")


def main():
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    split = json.loads(Path(__file__).with_name("split.json").read_text())
    sources = [s for s in inventory["sources"] if s["role"] == "sdr" and s["title"] in split["test"]]
    if "--check" in sys.argv:
        check(sources[0], sources[0]["duration"] * 0.4)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    key_path = OUT / "key.json"
    key = json.loads(key_path.read_text()) if key_path.exists() else {}
    rng = random.Random(2026)
    for source in sources:
        picks = (0.3, 0.65) if source["title"] == "barbie" else (0.45,)
        for fraction in picks:
            start = max(0.0, source["duration"] * fraction - SECONDS / 2)
            clip = f"{source['title']}_{Path(source['path']).stem[:24].replace(' ', '_')}_{int(start)}s"
            if clip in key and all((OUT / f"{clip}_{l}.mkv").exists() for l in "AB"):
                continue
            labels = ["A", "B"]
            rng.shuffle(labels)
            assignment = dict(zip(VARIANTS, labels))
            for variant, order in VARIANTS.items():
                print(clip, variant, render(source, start, order, OUT / f"{clip}_{assignment[variant]}.mkv"), flush=True)
            key[clip] = assignment
            key_path.write_text(json.dumps(key, indent=1))
    (OUT / "README.txt").write_text(
        "Blinded A/B HDR10 clips (HEVC Main10, PQ, BT.2020). For each clip, compare _A and _B on an HDR display and note\n"
        "your pick (A, B or same) per clip. key.json holds the answers: open it only after scoring.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
