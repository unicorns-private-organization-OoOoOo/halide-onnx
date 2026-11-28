"""Encode SDR BT.709 videos to HDR10 through RC-v1, writing <name>_HDR.mkv beside each source.

RC-v1 is the native RC analysis, the analytic amplitude plan and the native guard-rule controller
(--rc-guard-control 0.5). Its lossless left-sited PQ frames stream into an NVENC HEVC Main10 encode, muxed with the
source's audio, subtitles, attachments and chapters and tagged with the delivery's HDR10 light levels. The lossless
reference and the feature grids are never stored. Rerun the same command to resume; finished files are skipped."""
import _winapi
import argparse
import contextlib
import ctypes
import hashlib
import json
import mmap
import msvcrt
import os
import shutil
import subprocess
import threading
import time
import uuid
from fractions import Fraction
from pathlib import Path

import numpy as np

import rc_calibrate as C
import render_ab

SDK = C.ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin"
FFMPEG, FFPROBE, GPU = SDK / "ffmpeg.exe", SDK / "ffprobe.exe", C.BIN / "state_aware_gpu.exe"
QUIET = ["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
PQ = ["-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc", "-color_range", "tv"]
VUI = ("hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0"
       ":chroma_sample_loc_type=0")
TAGS = {"codec_name": "hevc", "profile": "Main 10", "pix_fmt": "yuv420p10le", "color_range": "tv",
        "color_space": "bt2020nc", "color_transfer": "smpte2084", "color_primaries": "bt2020", "chroma_location": "left"}
SPOOL_BYTES_PER_PIXEL = 0.45
INTERLEAVE_SECONDS = 10


def say(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def probe(path, *entries):
    command = [FFPROBE, "-v", "error", *entries, "-of", "json", path]
    return json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)


def pipe_name(tag):
    return rf"\\.\pipe\rc-encode-{os.getpid()}-{uuid.uuid4().hex[:12]}-{tag}"


class Pipe:
    def __init__(self, path, sink=None):
        self.path, self.sink, self.bytes, self.error, self.hash = path, sink, 0, None, hashlib.sha256()
        self.handle = _winapi.CreateNamedPipe(path, _winapi.PIPE_ACCESS_INBOUND, 8, 1, 0, 1 << 20, 0, _winapi.NULL)
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self):
        try:
            try:
                _winapi.ConnectNamedPipe(self.handle, False)
            except OSError as error:
                if error.winerror != 535:
                    raise
            handle, self.handle = self.handle, None
            with open(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb", buffering=0) as stream:
                buffer = memoryview(bytearray(1 << 20))
                while count := stream.readinto(buffer):
                    self.hash.update(buffer[:count])
                    self.bytes += count
                    if self.sink:
                        self.sink(buffer[:count])
        except BaseException as error:
            self.error = error

    def close(self):
        if self.thread.is_alive():
            with contextlib.suppress(OSError):
                open(self.path, "wb").close()
            self.thread.join(30)
        if self.thread.is_alive():
            raise RuntimeError(f"pipe did not close: {self.path}")
        if self.handle is not None:
            _winapi.CloseHandle(self.handle)


class Rows:
    def __init__(self, path):
        self.file, self.count = path.open("wb"), 0

    def __call__(self, chunk):
        self.file.write(chunk)
        self.count += chunk.tobytes().count(b"\n")


def native(command, work, name, pipes, rows, total):
    spool = work / "spool"
    shutil.rmtree(spool, ignore_errors=True)
    spool.mkdir()
    log = work / f"{name}.log"
    started = reported = time.monotonic()
    with log.open("w") as out:
        process = subprocess.Popen(list(map(str, command)), stdout=out, stderr=subprocess.STDOUT,
                                   env={**os.environ, "TMP": str(spool), "TEMP": str(spool)})
        try:
            while process.poll() is None:
                time.sleep(2)
                if any(p.error for p in pipes):
                    process.kill()
                elif time.monotonic() - reported >= 600:
                    reported = time.monotonic()
                    rate = rows.count / (reported - started)
                    left = (total - rows.count) / rate / 60 if rate else float("nan")
                    say(f"{work.name} {name}: {rows.count}/{total} frames, {rate:.2f} fps, about {left:.0f} min left")
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            shutil.rmtree(spool, ignore_errors=True)
            for p in pipes:
                p.close()
            rows.file.close()
    errors = [repr(p.error) for p in pipes if p.error]
    if process.returncode or errors:
        tail = log.read_text(errors="replace").strip().splitlines()[-3:]
        raise RuntimeError(f"{name} failed with exit {process.returncode}: {errors or tail}")
    return json.loads(next(line for line in reversed(log.read_text().splitlines()) if line.startswith("{")))


def analyze(source, work, w, h, total):
    if not (work / "analysis.jsonl").exists():
        say(f"{work.name}: RC analysis")
        prefix, rows = pipe_name("analysis"), Rows(work / "analysis.part")
        pipes = [Pipe(prefix + ".features"), Pipe(prefix + ".jsonl", rows), Pipe(pipe_name("analysis-mkv"))]
        native([GPU, "--input", source, "--output", pipes[2].path, "--width", w, "--crop", f"{w}:{h}:0:0",
                "--rc-observe", prefix], work, "analysis", pipes, rows, total)
        (work / "analysis.part").replace(work / "analysis.jsonl")
    rows = C.rows(work / "analysis")
    if not (work / "flags.txt").exists():
        np.array([r["histogram"] for r in rows], np.float32).tofile(work / "histograms.f32")
        C.run([C.BIN / "rc_timeline.exe", work / "histograms.f32", work / "flags.part"], work / "timeline.log", 900)
        (work / "flags.part").replace(work / "flags.txt")
    return rows, np.loadtxt(work / "flags.txt", dtype=int, ndmin=2)


def deliver(source, work, rows, flags, w, h, rate, a):
    receipt = work / "delivery.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    step, base = 1 / Fraction(rate), rows[0]["pts"] * Fraction(*rows[0]["time_base"])
    if any(abs(r["pts"] * Fraction(*r["time_base"]) - base - k * step) > step / 2 for k, r in enumerate(rows)):
        raise ValueError("variable frame rate sources are unsupported")
    need = len(rows) * w * h * SPOOL_BYTES_PER_PIXEL + 10e9
    if shutil.disk_usage(work).free < need:
        raise OSError(f"delivery needs about {need / 1e9:.0f} GB free on {work.anchor}")
    m1, m5 = np.array([[r["source_mean"], r["source_m5"]] for r in rows], float).T
    values = a.amount * np.divide(.6 * 203 * m1, 1297 * m5, out=np.zeros_like(m1), where=m5 > 0).clip(0, 1)
    plan = work / "delivery.plan"
    C.plan(plan, {"source_sha256": C.sha(source), "crop": [w, h, 0, 0], "width": w}, rows, flags,
           [[float(v), 1] for v in values], amount=a.amount, chroma=a.chroma, ptw=True, strength=a.ptw, ceiling=a.ceiling)
    say(f"{work.name}: RC-v1 delivery of {len(rows)} frames into NVENC CQ{a.cq}")
    part = work / "video.hevc.part"
    with (work / "encode.log").open("w") as log:
        encoder = subprocess.Popen([FFMPEG, *QUIET, "-f", "rawvideo", "-pix_fmt", "p010le", "-s", f"{w}x{h}",
                                    "-framerate", rate, "-i", "-", "-c:v", "hevc_nvenc", "-preset", "p7",
                                    "-profile:v", "main10", "-rc", "vbr", "-cq", str(a.cq), "-b:v", "0", "-bf", "0",
                                    "-pix_fmt", "p010le", *PQ, "-bsf:v", VUI, "-f", "hevc", part],
                                   stdin=subprocess.PIPE, stderr=log)
        prefix, delivered = pipe_name("delivery"), Rows(work / "delivery.jsonl")
        frames, lossless = Pipe(pipe_name("p010"), encoder.stdin.write), Pipe(pipe_name("lossless-mkv"))
        try:
            summary = native([GPU, "--input", source, "--output", lossless.path, "--width", w, "--crop", f"{w}:{h}:0:0",
                              "--rc-plan", plan, "--rc-observe", prefix, "--rc-reference-delivery",
                              "--dump-p010", frames.path, "--rc-guard-control", .5], work, "delivery",
                             [Pipe(prefix + ".features"), Pipe(prefix + ".jsonl", delivered), lossless, frames],
                             delivered, len(rows))
        finally:
            with contextlib.suppress(OSError):
                encoder.stdin.close()
            encoder.wait()
    if encoder.returncode:
        raise RuntimeError(f"NVENC encode failed: {work / 'encode.log'}")
    if frames.bytes != len(rows) * w * h * 3 or summary["frames"] != len(rows):
        raise ValueError("delivered frame count does not match the plan")
    pts, limited = [], 0
    with (work / "delivery.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if not row["delivery_emitted"] or row["delivery_profile"] != "rc-lossless-left/1":
                raise ValueError("a frame left the RC reference delivery")
            pts.append(row["pts"])
            limited += bool(row["control_limited"])
    if pts != [r["pts"] for r in rows]:
        raise ValueError("delivered timeline does not match the plan")
    part.replace(work / "video.hevc")
    record = {"frames": len(rows), "max_cll": summary["max_cll"], "max_fall": summary["max_fall"],
              "guard_limited_frames": limited, "delivery_seconds": summary["total_seconds"],
              "p010_sha256": frames.hash.hexdigest(), "lossless_mkv_sha256": lossless.hash.hexdigest(),
              "plan_sha256": C.sha(plan), "renderer_sha256": C.sha(GPU)}
    receipt.write_text(json.dumps(record, indent=2))
    return record


def tag(hevc, sei, write):
    with hevc.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as m:
        done, i = 0, m.find(b"\0\0\1")
        while i >= 0:
            header = i + 3
            if header + 2 < len(m) and 16 <= m[header] >> 1 & 63 <= 21 and m[header + 2] & 0x80:
                begin = i - 1 if i and m[i - 1] == 0 else i
                write(m[done:begin])
                write(sei)
                done = begin
            i = m.find(b"\0\0\1", header)
        write(m[done:])


def packets(path):
    lines = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "packet=stream_index,dts_time", "-of", "csv=p=0",
                            path], capture_output=True, text=True, check=True).stdout.split()
    return [(int(i), None if t == "N/A" else float(t)) for i, t in (line.split(",") for line in lines)]


def verify(path, source, record):
    streams = probe(path, "-show_streams")["streams"]
    video = [s for s in streams if s["codec_type"] == "video"]
    if len(video) != 1 or any(video[0].get(k) != v for k, v in TAGS.items()):
        raise ValueError(f"output video stream is not HEVC Main10 PQ BT.2020 left-sited: {video}")
    counts, top, lag = {}, 0.0, 0.0
    for index, dts in packets(path):
        counts[index] = counts.get(index, 0) + 1
        if dts is not None:
            top = max(top, dts)
            lag = max(lag, top - dts)
    if counts.get(video[0]["index"]) != record["frames"]:
        raise ValueError(f"output holds {counts.get(video[0]['index'])} of {record['frames']} frames")
    copied = ("audio", "subtitle", "attachment")
    ours = [(s["codec_type"], counts.get(s["index"], 0)) for s in streams if s["codec_type"] in copied]
    theirs = [(s["codec_type"], int(s.get("nb_read_packets", 0)))
              for s in probe(source, "-count_packets", "-show_streams")["streams"] if s["codec_type"] in copied]
    if sorted(ours) != sorted(theirs):
        raise ValueError(f"audio, subtitle or attachment packets differ from the source: {ours} against {theirs}")
    if lag > INTERLEAVE_SECONDS:
        raise ValueError(f"streams are not interleaved: a packet is stored {lag:.0f} s after later ones")
    first = probe(path, "-select_streams", "v:0", "-read_intervals", "%+#1", "-show_frames",
                  "-show_entries", "frame=side_data_list")["frames"][0].get("side_data_list", [])
    kinds = {s.get("side_data_type"): s for s in first}
    if "Mastering display metadata" not in kinds or kinds.get("Content light level metadata", {}).get("max_content") != record["max_cll"]:
        raise ValueError("HDR10 metadata is missing from the first frame")


def mux(video, source, part, offset, title, log):
    command = [FFMPEG, *QUIET, "-itsoffset", f"{float(offset):.6f}", "-i", video, "-i", source, "-map", "0:v",
               "-map", "1:a?", "-map", "1:s?", "-map", "1:t?", "-map_metadata", "1", "-map_chapters", "1", "-c", "copy",
               "-max_interleave_delta", "0", "-disposition:v:0", "default", "-metadata:s:v:0", f"title={title}", part]
    if subprocess.run(command, stderr=log).returncode:
        raise RuntimeError(f"mux failed: {log.name}")


def finish(source, out, work, record, offset, rate, a):
    say(f"{work.name}: HDR10 tagging and mux")
    part, video = out.with_name(out.stem + ".part.mkv"), work / "video.mkv"
    with (work / "mux.log").open("w") as log:
        wrap = subprocess.Popen([FFMPEG, *QUIET, "-f", "hevc", "-framerate", rate, "-i", "-", "-c", "copy", video],
                                stdin=subprocess.PIPE, stderr=log)
        try:
            tag(work / "video.hevc", render_ab.hdr10_sei(record["max_cll"], record["max_fall"]), wrap.stdin.write)
        finally:
            with contextlib.suppress(OSError):
                wrap.stdin.close()
            wrap.wait()
        if wrap.returncode:
            raise RuntimeError(f"mux failed: {log.name}")
        mux(video, source, part, offset, f"RC-v1 HDR10, chroma {a.chroma:g}, PTW {a.ptw:g}, ceiling {a.ceiling:g}", log)
    verify(part, source, record)
    part.replace(out)


def encode(source, out, a):
    work = source.parent / ".rc-v1" / source.stem
    work.mkdir(parents=True, exist_ok=True)
    settings = {"source_bytes": source.stat().st_size, "amount": a.amount, "chroma": a.chroma, "ptw": a.ptw,
                "ceiling": a.ceiling, "cq": a.cq, "guard_control": .5}
    marker = work / "settings.json"
    if marker.exists() and json.loads(marker.read_text()) != settings:
        raise ValueError(f"{work} holds a run with other settings; delete it to start over")
    marker.write_text(json.dumps(settings))
    info = probe(source, "-select_streams", "v:0", "-show_streams", "-show_format")
    video = info["streams"][0]
    if any(video.get(k) != "bt709" for k in ("color_primaries", "color_transfer", "color_space")) or video.get("color_range") != "tv":
        raise ValueError("the source must declare SDR BT.709 limited range")
    w, h, rate = video["width"], video["height"], video["r_frame_rate"]
    rows, flags = analyze(source, work, w, h, round(float(info["format"]["duration"]) * Fraction(rate)))
    record = deliver(source, work, rows, flags, w, h, rate, a)
    offset = rows[0]["pts"] * Fraction(*rows[0]["time_base"]) - Fraction(info["format"].get("start_time", "0"))
    finish(source, out, work, record, offset, rate, a)
    (work.parent / f"{source.stem}.json").write_text(json.dumps({**settings, **record, "output": str(out)}, indent=2))
    shutil.rmtree(work)
    return record


def single_instance():
    lock = open(Path(os.environ["LOCALAPPDATA"]) / "rc_encode.lock", "a+b")
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        raise SystemExit("another rc_encode run is active on this machine; wait for it or stop it first")
    return lock


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path, help="video files, or folders whose .mkv/.mp4 files are encoded")
    ap.add_argument("--amount", type=float, default=1.0, help="Highlight Expansion 0..1 (default 1)")
    ap.add_argument("--chroma", type=float, default=1.25, help="Chroma Expansion 1..1.5 (default 1.25)")
    ap.add_argument("--ptw", type=float, default=.25, help="Path to White strength 0..1 (default 0.25)")
    ap.add_argument("--ceiling", type=float, default=1000, help="Highlight Ceiling in nits, 750..2000 (default 1000)")
    ap.add_argument("--cq", type=int, default=16, help="NVENC constant quality, lower is better (default 16)")
    a = ap.parse_args()
    if not (0 <= a.amount <= 1 and 1 <= a.chroma <= 1.5 and 0 <= a.ptw <= 1 and 750 <= a.ceiling <= 2000 and 1 <= a.cq <= 51):
        ap.error("a control is out of range")
    files = sorted(f for p in a.inputs for f in ([p] if p.is_file() else p.iterdir())
                   if f.is_file() and f.suffix.lower() in (".mkv", ".mp4") and "_HDR" not in f.stem)
    lock = single_instance()
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    failed = []
    for source in files:
        out = source.with_name(f"{source.stem}_HDR.mkv")
        if out.exists():
            say(f"{out.name}: already encoded")
            continue
        started = time.monotonic()
        try:
            record = encode(source, out, a)
            say(f"{out.name}: encoded in {(time.monotonic() - started) / 3600:.2f} h, MaxCLL {record['max_cll']}, "
                f"MaxFALL {record['max_fall']}, guard lowered {record['guard_limited_frames']} of {record['frames']} frames")
        except Exception as error:
            failed.append(source.name)
            say(f"{source.name}: FAILED: {error}")
    raise SystemExit(f"failed: {', '.join(failed)}" if failed else 0)


if __name__ == "__main__":
    main()
