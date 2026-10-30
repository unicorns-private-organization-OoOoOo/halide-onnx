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

import os
BIN = Path("C:/converter-project/halide-onnx-lib/cmake-build-release/_deps/ffmpegsdk-src/bin")
FFMPEG = str(BIN / "ffmpeg.exe")
STREAM = os.environ.get("SA_STREAM", "C:/converter-project/halide-onnx-lib/cmake-build-release/bin/state_aware_stream.exe")
OUT = Path("G:/state-aware/ab")
SECONDS = 10.0
WIDTH = 1920
VARIANTS = {"base": "F", "jd4": "D>J>F"}


def geometry(source):
    crop_w, crop_h, crop_x, crop_y = source.get("crop", [source["width"], source["height"], 0, 0])
    return crop_w, crop_h, crop_x, crop_y, int(round(crop_h * WIDTH / crop_w / 2)) * 2


def decode_command(source, start, seconds, frames=None, hwaccel=False):
    crop_w, crop_h, crop_x, crop_y, height = geometry(source)
    vf = (f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y},scale={WIDTH}:{height}:flags=lanczos+accurate_rnd+full_chroma_int+bitexact"
          f":in_color_matrix=bt709:in_range=tv:out_range=pc,format=gbrp16le")
    command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{start:.3f}"]
    if hwaccel:
        formats = {"yuv420p": "nv12", "yuv420p10le": "p010le", "yuv420p12le": "p016le",
                   "yuv444p": "yuv444p", "yuv444p10le": "yuv444p16le", "yuv444p12le": "yuv444p16le"}
        pixel_format = source.get("pix_fmt")
        if pixel_format not in formats:
            raise ValueError(f"No CUDA download format for {pixel_format}")
        command += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        vf = f"hwdownload,format={formats[pixel_format]}," + vf
    command += ["-i", source["path"], "-map", "0:v:0", "-an", "-sn", "-vf", vf]
    command += ["-frames:v", str(frames)] if frames else ["-t", f"{seconds:.3f}"]
    return command + ["-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"], height


PQ_NITS = S.pq_decode(np.arange(1024) / 1023.0)
MASTERING = {"primaries": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)), "white": (0.3127, 0.3290),
             "max_nits": 1000.0, "min_nits": 0.0001}


def encode_command(height, fps, path):
    """Raw Annex-B HEVC. The VUI is rewritten by hevc_metadata (primaries 9, transfer 16, matrix 9, limited range):
    NVENC on its own wrote transfer 1 (BT.709) into the bitstream, so players treated the stream as SDR."""
    return [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gbrp16le",
            "-s", f"{WIDTH}x{height}", "-r", fps, "-color_range", "pc", "-i", "pipe:0",
            "-vf", "scale=out_color_matrix=bt2020:in_range=pc:out_range=tv,format=p010le",
            "-c:v", "hevc_nvenc", "-profile:v", "main10", "-preset", "p7", "-bf", "0", "-rc", "vbr", "-cq", "16", "-b:v", "0",
            "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc", "-color_range", "tv",
            "-bsf:v", "hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0",
            "-f", "hevc", str(path)]


def sei_nal(payload_type, payload):
    body = bytearray()
    for value in (payload_type, len(payload)):
        while value >= 255:
            body.append(0xFF)
            value -= 255
        body.append(value)
    body += payload + b"\x80"
    escaped, zeros = bytearray(), 0
    for byte in body:
        if zeros >= 2 and byte <= 3:
            escaped.append(3)
            zeros = 0
        escaped.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return b"\x00\x00\x00\x01\x4e\x01" + bytes(escaped)


def hdr10_sei(max_cll, max_fall):
    """Mastering display colour volume (SEI 137, G/B/R then white, 0.00002 units; luminance in 0.0001 nit) and
    content light level (SEI 144), as in fpl::internal::video::build_hdr10_sei_nal_units."""
    (rx, ry), (gx, gy), (bx, by) = MASTERING["primaries"]
    wx, wy = MASTERING["white"]
    q = lambda v: int(round(v * 50000))
    mastering = b"".join(q(v).to_bytes(2, "big") for v in (gx, gy, bx, by, rx, ry, wx, wy))
    mastering += int(round(MASTERING["max_nits"] * 10000)).to_bytes(4, "big")
    mastering += int(round(MASTERING["min_nits"] * 10000)).to_bytes(4, "big")
    light = int(max_cll).to_bytes(2, "big") + int(max_fall).to_bytes(2, "big")
    return sei_nal(137, mastering) + sei_nal(144, light)


def insert_sei(stream, sei):
    """Insert the SEI NALs before the first slice of every IRAP access unit (NAL types 16-21)."""
    starts = [i for i in range(len(stream) - 3) if stream[i:i + 3] == b"\x00\x00\x01"]
    out, previous = bytearray(), 0
    for i in starts:
        header = i + 3
        nal_type = (stream[header] >> 1) & 0x3F
        first_slice = header + 2 < len(stream) and stream[header + 2] & 0x80
        if 16 <= nal_type <= 21 and first_slice:
            begin = i - 1 if i > 0 and stream[i - 1] == 0 else i
            out += stream[previous:begin] + sei
            previous = begin
    out += stream[previous:]
    return bytes(out)


def render(source, start, order, path, light=None):
    decode, height = decode_command(source, start, SECONDS)
    fps = f"{source.get('fps', 24000 / 1001):.6f}"
    raw_hevc = path.with_suffix(".hevc")
    p1 = subprocess.Popen(decode, stdout=subprocess.PIPE)
    p2 = subprocess.Popen([STREAM, str(WIDTH), str(height), order, "1.6", "4"], stdin=p1.stdout, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE)
    p1.stdout.close()
    p3 = subprocess.Popen(encode_command(height, fps, raw_hevc), stdin=subprocess.PIPE)
    frame_bytes = WIDTH * height * 3 * 2
    max_cll, max_fall = 0.0, 0.0
    while True:
        frame = p2.stdout.read(frame_bytes)
        if len(frame) != frame_bytes:
            break
        codes = np.frombuffer(frame, "<u2").reshape(3, height, WIDTH) >> 6
        brightest = PQ_NITS[codes.max(axis=0)]
        max_cll = max(max_cll, float(brightest.max()))
        max_fall = max(max_fall, float(brightest.mean()))
        p3.stdin.write(frame)
    p3.stdin.close()
    p3.wait()
    err = p2.stderr.read().decode(errors="replace").strip().splitlines()
    p2.wait()
    p1.wait()
    if p1.returncode or p2.returncode or p3.returncode:
        raise RuntimeError(f"{path}: decode {p1.returncode} stream {p2.returncode} encode {p3.returncode}: {err[-3:]}")
    cll, fall = light or (int(np.ceil(max_cll)), int(np.ceil(max_fall)))
    raw_hevc.write_bytes(insert_sei(raw_hevc.read_bytes(), hdr10_sei(cll, fall)))
    rate = "24000/1001" if abs(float(fps) - 24000 / 1001) < 1e-3 else f"{round(float(fps))}/1"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-r", rate, "-i", str(raw_hevc), "-c", "copy",
                    "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
                    "-color_range", "tv", str(path)], check=True)
    raw_hevc.unlink(missing_ok=True)
    return f"{err[-1] if err else ''}; MaxCLL {cll} MaxFALL {fall}"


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
            measured = {}
            for variant, order in VARIANTS.items():
                result = render(source, start, order, OUT / f"{clip}_{assignment[variant]}.mkv")
                measured[variant] = tuple(int(v) for v in result.split("MaxCLL ")[1].split(" MaxFALL "))
                print(clip, variant, result, flush=True)
            pair = (max(m[0] for m in measured.values()), max(m[1] for m in measured.values()))
            for variant, order in VARIANTS.items():
                if measured[variant] != pair:
                    print(clip, variant, "re-tagged:", render(source, start, order, OUT / f"{clip}_{assignment[variant]}.mkv", pair), flush=True)
            key[clip] = assignment
            key_path.write_text(json.dumps(key, indent=1))
    (OUT / "README.txt").write_text(
        "Blinded A/B HDR10 clips (HEVC Main10, PQ, BT.2020). For each clip, compare _A and _B on an HDR display and note\n"
        "your pick (A, B or same) per clip. key.json holds the answers: open it only after scoring.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
