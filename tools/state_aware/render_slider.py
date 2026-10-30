"""Per-shot 7-level HDR10 slider renders, look 1.0..1.6 step 0.1, order D>J>V, 6 s.
Identical geometry/timing per shot; MaxCLL/MaxFALL computed as max over the 7
levels, written identically into all 7 files (SEI + VUI via hevc_metadata).
Serial: one GPU decode at a time. Run: python render_slider.py [--check] [--preflight]"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stages as S

import numpy as np

BIN = None
FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
STREAM = "C:/converter-project/halide-onnx-scene-director/cmake-build-director/bin/Release/state_aware_stream.exe"
SHOTS = Path("G:/state-aware/slider1/shots.json")
OUT = Path("G:/state-aware/slider1")
SECONDS = 6.0
WIDTH = 1920
ORDER = "D>J>F"
LOOKS = [round(1.0 + 0.1 * i, 1) for i in range(7)]
SAFE_CAP = 1.6

PQ_NITS = S.pq_decode(np.arange(1024) / 1023.0)
MASTERING = {"primaries": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)), "white": (0.3127, 0.3290),
             "max_nits": 1000.0, "min_nits": 0.0001}


def geometry(shot):
    crop_w, crop_h, crop_x, crop_y = shot["crop"]
    return crop_w, crop_h, crop_x, crop_y, int(round(crop_h * WIDTH / crop_w / 2)) * 2


def decode_command(shot, frames=None):
    crop_w, crop_h, crop_x, crop_y, height = geometry(shot)
    vf = (f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y},scale={WIDTH}:{height}:flags=lanczos+accurate_rnd+full_chroma_int+bitexact"
          f":in_color_matrix=bt709:in_range=tv:out_range=pc,format=gbrp16le")
    command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{shot['start']:.3f}", "-i",
               shot["path"], "-map", "0:v:0", "-an", "-sn", "-vf", vf]
    inv = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    fps = next((s.get("fps", 24000 / 1001) for s in inv["sources"] if s["path"] == shot["path"]), 24000 / 1001)
    command += ["-frames:v", str(frames)] if frames else ["-t", f"{SECONDS:.3f}"]
    return command + ["-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"], height, fps


def encode_command(height, fps, path, cll, fall):
    return [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gbrp16le",
            "-s", f"{WIDTH}x{height}", "-r", f"{fps:.6f}", "-color_range", "pc", "-i", "pipe:0",
            "-vf", "scale=out_color_matrix=bt2020:in_range=pc:out_range=tv,format=p010le",
            "-c:v", "libx265", "-preset", "medium", "-crf", "16",
            "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
            "-color_range", "tv", "-x265-params",
            f"colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,1):max-cll={cll},{fall}",
            "-f", "hevc", str(path)]


def _unused_encode_command(height, fps, path, cll, fall):
    return [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gbrp16le",
            "-s", f"{WIDTH}x{height}", "-r", f"{fps:.6f}", "-color_range", "pc", "-i", "pipe:0",
            "-vf", "scale=out_color_matrix=bt2020:in_range=pc:out_range=tv,format=p010le",
            "-c:v", "hevc_nvenc", "-profile:v", "main10", "-preset", "p7", "-bf", "0", "-rc", "vbr", "-cq", "16",
            "-b:v", "0", "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
            "-color_range", "tv",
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
    (rx, ry), (gx, gy), (bx, by) = MASTERING["primaries"]
    wx, wy = MASTERING["white"]
    q = lambda v: int(round(v * 50000))
    mastering = b"".join(q(v).to_bytes(2, "big") for v in (gx, gy, bx, by, rx, ry, wx, wy))
    mastering += int(round(MASTERING["max_nits"] * 10000)).to_bytes(4, "big")
    mastering += int(round(MASTERING["min_nits"] * 10000)).to_bytes(4, "big")
    light = int(max_cll).to_bytes(2, "big") + int(max_fall).to_bytes(2, "big")
    return sei_nal(137, mastering) + sei_nal(144, light)


def insert_sei(stream, sei):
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


def render_level(shot, look, raw_hevc):
    decode, height, fps = decode_command(shot)
    p1 = subprocess.Popen(decode, stdout=subprocess.PIPE)
    p2 = subprocess.Popen([STREAM, str(WIDTH), str(height), ORDER, "1.6", "4", str(look)],
                          stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p1.stdout.close()
    p3 = subprocess.Popen(encode_command(height, fps, raw_hevc, 0, 0), stdin=subprocess.PIPE)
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
        raise RuntimeError(f"{raw_hevc}: decode {p1.returncode} stream {p2.returncode} encode {p3.returncode}: {err[-3:]}")
    return int(np.ceil(max_cll)), int(np.ceil(max_fall)), height, fps, (err[-1] if err else "")


def render_shot(shot, looks=LOOKS):
    d = OUT / shot["shot_id"]
    d.mkdir(parents=True, exist_ok=True)
    raws = {}
    measured = {}
    for look in looks:
        tag = f"{look:.1f}".replace(".", "p")
        raw = d / f"look_{look:.1f}.hevc"
        cll, fall, height, fps, err = render_level(shot, look, raw)
        measured[look] = (cll, fall)
        raws[look] = (raw, height, fps)
        print(shot["shot_id"], look, err, f"MaxCLL {cll} MaxFALL {fall}", flush=True)
    pair = (max(m[0] for m in measured.values()), max(m[1] for m in measured.values()))
    for look in looks:
        raw, height, fps = raws[look]
        raw.write_bytes(insert_sei(raw.read_bytes(), hdr10_sei(*pair)))
        mp4 = d / f"look_{look:.1f}.mp4"
        rate = "24000/1001" if abs(fps - 24000 / 1001) < 1e-3 else f"{fps:.6f}"
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-r", rate,
                        "-fflags", "+genpts", "-i", str(raw),
                        "-c", "copy", "-color_primaries", "bt2020", "-color_trc", "smpte2084",
                        "-colorspace", "bt2020nc", "-color_range", "tv", str(mp4)], check=True)
        raw.unlink(missing_ok=True)
    return pair


def probe(path):
    r = subprocess.run([FFPROBE, "-hide_banner", "-loglevel", "error", "-show_streams", "-show_entries",
                        "stream=duration,avg_frame_rate,width,height,color_primaries,color_transfer,colorspace",
                        "-show_entries", "stream_side_data_list", "-of", "json", str(path)],
                       capture_output=True, check=True, text=True)
    return json.loads(r.stdout)["streams"][0]


def verify():
    shots = json.loads(SHOTS.read_text())
    ok = True
    for shot in shots:
        d = OUT / shot["shot_id"]
        infos = []
        for look in LOOKS:
            p = d / f"look_{look:.1f}.mp4"
            assert p.exists(), f"missing {p}"
            infos.append(probe(p))
        import re as _re, subprocess as _sp
        pat = _re.compile(br'\x4e\x01\x90\x04(.{4})', _re.DOTALL)
        clls = []
        for look in LOOKS:
            raw = _sp.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-i', str(d / f'look_{look:.1f}.mp4'),
                           '-c', 'copy', '-f', 'hevc', 'pipe:1'], capture_output=True).stdout
            m = pat.search(raw)
            assert m, f"{shot['shot_id']} {look}: no CLL SEI in bitstream"
            clls.append((int.from_bytes(m.group(1)[0:2], 'big'), int.from_bytes(m.group(1)[2:4], 'big')))
        assert len(set(clls)) == 1, f"{shot['shot_id']} CLL differs per level: {clls}"
        nfr = []
        for look in LOOKS:
            r = _sp.run([FFPROBE, '-v', 'quiet', '-count_frames', '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', str(d / f'look_{look:.1f}.mp4')], capture_output=True, text=True)
            nfr.append(r.stdout.strip())
        assert len(set(nfr)) == 1, f"{shot['shot_id']} frame counts {nfr}"
        print(shot["shot_id"], "ok", f"frames={nfr[0].strip()}", f"MaxCLL/MaxFALL={clls[0]}")
    return ok


def preflight():
    shots = json.loads(SHOTS.read_text())
    shot = shots[0]
    decode, height, fps = decode_command(shot, frames=3)
    raw = subprocess.run(decode, capture_output=True, check=True).stdout
    planes = np.frombuffer(raw[:WIDTH * height * 3 * 2], "<u2").reshape(3, height, WIDTH)
    for look in (1.25, 1.6):
        p = subprocess.run([STREAM, str(WIDTH), str(height), ORDER, "1.6", "4", str(look)],
                           input=raw[:WIDTH * height * 3 * 2 * 3], capture_output=True)
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-500:]
    print("preflight stream ok at 1.25 and 1.6")

def main():
    if "--preflight" in sys.argv:
        preflight()
        return
    shots = json.loads(SHOTS.read_text())
    assert len(shots) == 20, len(shots)
    for shot in shots:
        d = OUT / shot["shot_id"]
        if all((d / f"look_{look:.1f}.mp4").exists() for look in LOOKS):
            continue
        pair = render_shot(shot)
        print(shot["shot_id"], "pair", pair, flush=True)
    verify()


if __name__ == "__main__":
    main()
