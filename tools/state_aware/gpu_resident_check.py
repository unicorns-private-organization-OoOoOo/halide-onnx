import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

import render_ab as R

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD = ROOT / "cmake-build-director"
CASES = (
    ("barbie10", "barbie", "Full Trailer", 44.5552, None),
    ("nocturne8", "nocturne", "NOCTURNE", 9.05, None),
    ("barbie10crop", "barbie", "Full Trailer", 46.5552, [3840, 1602, 0, 100]),
)


def run(command, **kwargs):
    started = time.perf_counter()
    result = subprocess.run([str(x) for x in command], check=True, **kwargs)
    return result, time.perf_counter() - started


def read_metrics(text):
    for line in reversed(text.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"GPU executable returned no JSON metrics: {text[-2000:]}")


def sources(inventory, names):
    result = []
    for name, title, part, start, crop in CASES:
        if names and name not in names:
            continue
        matched = [s for s in inventory["sources"] if s["role"] == "sdr" and s["title"] == title
                   and part in Path(s["path"]).name]
        if len(matched) != 1:
            raise ValueError(f"Expected one source for {name}, found {len(matched)}")
        source = dict(matched[0])
        if crop is not None:
            source["crop"] = crop
        result.append((name, source, start))
    return result


def legacy(source, start, seconds, order, directory, stream, frames=None):
    decode, height = R.decode_command(source, start, seconds, frames=frames)
    input_path = directory / "input.gbr16"
    output_path = directory / "legacy.pq16"
    with input_path.open("wb") as output:
        _, decode_seconds = run(decode, stdout=output, stderr=subprocess.PIPE)
    frame_bytes = R.WIDTH * height * 6
    if input_path.stat().st_size % frame_bytes:
        raise RuntimeError("Software decode ended with a partial frame")
    command = [stream, R.WIDTH, height, order, "1.6", "4", "1", "1.25", "700"]
    with input_path.open("rb") as input_file, output_path.open("wb") as output_file:
        completed, stream_seconds = run(command, stdin=input_file, stdout=output_file, stderr=subprocess.PIPE)
    frames = input_path.stat().st_size // frame_bytes
    if output_path.stat().st_size != frames * frame_bytes:
        raise RuntimeError(f"Legacy pipeline lost frames: {completed.stderr.decode(errors='replace')}")
    return output_path, {
        "frames": frames, "width": R.WIDTH, "height": height,
        "decode_seconds": decode_seconds, "stream_seconds": stream_seconds,
        "decode_command": [str(x) for x in decode], "stream_command": [str(x) for x in command],
    }


def resident(args, source, start, seconds, order, output_path, dump_path=None, p010_path=None):
    cw, ch, cx, cy, height = R.geometry(source)
    command = [args.gpu, "--input", source["path"], "--output", output_path,
               "--order", order, "--start", f"{start:.8f}", "--seconds", f"{seconds:.8f}",
               "--width", R.WIDTH, "--crop", f"{cw}:{ch}:{cx}:{cy}", "--skin-look", "0"]
    if dump_path is not None:
        command += ["--dump-pq", dump_path]
    if p010_path is not None:
        command += ["--dump-p010", p010_path]
    result, elapsed = run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    metrics = read_metrics(result.stdout)
    metrics["process_seconds"] = elapsed
    metrics["command"] = [str(x) for x in command]
    metrics["stderr"] = result.stderr
    if metrics["width"] != R.WIDTH or metrics["height"] != height:
        raise RuntimeError(f"Resident output geometry does not match reference: {metrics}")
    if dump_path is None and p010_path is None and metrics["frame_host_transfers"] != 0:
        raise RuntimeError("Production render performed a frame host transfer")
    return metrics


def pq_difference(left, right, width, height, shifted=True, p010=False):
    frame_bytes = width * height * (3 if p010 else 6)
    n_left, tail_left = divmod(left.stat().st_size, frame_bytes)
    n_right, tail_right = divmod(right.stat().st_size, frame_bytes)
    if tail_left or tail_right or n_left != n_right or not n_left:
        raise RuntimeError(f"Parity requires complete, identical frame counts: {n_left}+{tail_left}, {n_right}+{tail_right}")
    bins = 1024 if shifted else 65536
    scale = 1.0 if shifted else 1023.0 / 65535.0
    histogram = np.zeros(bins, np.int64)
    frame_errors = []
    with left.open("rb") as a, right.open("rb") as b:
        for index in range(n_left):
            x = np.frombuffer(a.read(frame_bytes), "<u2")
            y = np.frombuffer(b.read(frame_bytes), "<u2")
            if shifted:
                if np.any(x & 63) or np.any(y & 63):
                    raise RuntimeError("PQ diagnostic dump is not 10-bit codes shifted by six")
                x, y = x >> 6, y >> 6
            error = np.abs(x.astype(np.int32) - y.astype(np.int32))
            histogram += np.bincount(error.ravel(), minlength=bins)
            frame_errors.append({"frame": index, "mae": float(error.mean()) * scale,
                                 "max": float(error.max()) * scale})
    count = int(histogram.sum())
    values = np.arange(bins, dtype=np.float64) * scale
    cumulative = np.cumsum(histogram)
    quantile = lambda q: float(values[np.searchsorted(cumulative, math.ceil(q * count))])
    return {
        "frames": n_left, "channels": "P010 Y/UV" if p010 else "GBR",
        "unit": "10-bit limited P010 sample" if p010 else "10-bit ST2084 code",
        "mae": float(histogram @ values / count),
        "rmse": float(np.sqrt(histogram @ (values * values) / count)),
        "p50": quantile(0.5), "p95": quantile(0.95), "p99": quantile(0.99),
        "p999": quantile(0.999), "max": float(values[np.flatnonzero(histogram)[-1]]),
        "fraction_gt_1": float(histogram[values > 1].sum() / count),
        "fraction_gt_4": float(histogram[values > 4].sum() / count),
        "fraction_gt_16": float(histogram[values > 16].sum() / count),
        "per_frame": frame_errors,
    }


def encoded_difference(source, reference, resident_path, directory, width, height):
    hevc = directory / "legacy.hevc"
    with reference.open("rb") as input_file:
        run(R.encode_command(height, f"{source['fps']:.8f}", hevc), stdin=input_file,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    decoded = []
    for name, path in (("legacy", hevc), ("resident", resident_path)):
        raw = directory / f"{name}.decoded.gbr16"
        command = [R.FFMPEG, "-v", "error", "-nostdin", "-y", "-i", str(path), "-map", "0:v:0",
                   "-vf", "scale=in_color_matrix=bt2020nc:in_range=tv:out_range=pc:flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le",
                   "-fps_mode", "passthrough", "-f", "rawvideo", str(raw)]
        run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        decoded.append(raw)
    return pq_difference(*decoded, width, height, shifted=False)


def p010_difference(source, pq, resident_p010, directory, width, height):
    reference = directory / "swscale.p010"
    encode = R.encode_command(height, f"{source['fps']:.8f}", directory / "unused.hevc")
    filter_text = encode[encode.index("-vf") + 1]
    command = [R.FFMPEG, "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "gbrp16le",
               "-s", f"{width}x{height}", "-r", f"{source['fps']:.8f}", "-color_range", "pc", "-i", str(pq),
               "-vf", filter_text, "-fps_mode", "passthrough", "-f", "rawvideo", str(reference)]
    run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return pq_difference(reference, resident_p010, width, height, p010=True)


def inspect_output(args, path, metrics):
    result, _ = run([args.ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets",
                     "-show_streams", "-show_format", "-of", "json", path],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    expected = {"codec_name": "hevc", "profile": "Main 10", "pix_fmt": "yuv420p10le", "color_range": "tv",
                "color_space": "bt2020nc", "color_transfer": "smpte2084", "color_primaries": "bt2020",
                "width": metrics["width"], "height": metrics["height"]}
    for key, value in expected.items():
        if stream.get(key) != value:
            raise RuntimeError(f"{path}: expected {key}={value}, got {stream.get(key)}")
    if int(stream["nb_read_packets"]) != metrics["frames"]:
        raise RuntimeError(f"{path}: packet count disagrees with encoded frame count")
    rate = Fraction(metrics["fps_num"], metrics["fps_den"])
    if Fraction(stream["avg_frame_rate"]) != rate or Fraction(stream["r_frame_rate"]) != rate:
        raise RuntimeError(f"{path}: encoded frame rate differs from source")
    if abs(float(data["format"]["duration"]) - metrics["frames"] / float(rate)) > 1.0 / float(rate):
        raise RuntimeError(f"{path}: output duration disagrees with frame count and frame rate")
    result, _ = run([args.ffprobe, "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
                     "-show_frames", "-of", "json", path],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    key_frames = json.loads(result.stdout)["frames"]
    first = key_frames[0]
    if first.get("pts") != 0:
        raise RuntimeError(f"{path}: output first PTS is not zero")
    for frame in key_frames:
        side = frame.get("side_data_list", [])
        mastering = [x for x in side if x.get("side_data_type") == "Mastering display metadata"]
        light = [x for x in side if x.get("side_data_type") == "Content light level metadata"]
        if not mastering or not light:
            raise RuntimeError(f"{path}: mastering display or content-light key-frame SEI absent: {side}")
        if light[0].get("max_content") != metrics["max_cll"] or light[0].get("max_average") != metrics["max_fall"]:
            raise RuntimeError(f"{path}: content-light SEI disagrees with GPU measurement: {light}")
    return {"stream": stream, "format": data["format"], "first_frame": first, "key_frames_checked": len(key_frames)}


def parity(args, cases):
    records = []
    for name, source, start in cases:
        for order in ("F", "D>J>F"):
            tag = f"{name}_{order.replace('>', '-')}_parity"
            output_path = args.output / f"{tag}.mkv"
            with tempfile.TemporaryDirectory(prefix="gpu-parity-") as temporary:
                directory = Path(temporary)
                dump = directory / "resident.pq16"
                p010_dump = directory / "resident.p010"
                native = resident(args, source, start, args.parity_seconds, order, output_path, dump, p010_dump)
                reference, old = legacy(source, start, args.parity_seconds, order, directory, args.stream,
                                        frames=native["frames"])
                diff = pq_difference(reference, dump, old["width"], old["height"])
                encoded = encoded_difference(source, reference, output_path, directory, old["width"], old["height"])
                p010 = p010_difference(source, dump, p010_dump, directory, old["width"], old["height"])
                record = {"case": name, "source": source, "start": start, "order": order,
                          "legacy": old, "gpu": native, "pq_difference": diff, "encoded_difference": encoded,
                          "p010_difference": p010,
                          "metadata": inspect_output(args, output_path, native)}
                records.append(record)
                print(json.dumps({"case": name, "order": order, "pq_difference": diff}), flush=True)
                (args.output / "parity.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def benchmark(args, cases):
    records = []
    for name, source, start in cases:
        for repeat in range(args.repeats):
            samples = []
            for seconds in (args.short_seconds, args.long_seconds):
                output_path = args.output / f"{name}_{seconds:g}s_r{repeat}.mkv"
                native = resident(args, source, start, seconds, "D>J>V", output_path)
                metadata = inspect_output(args, output_path, native)
                with tempfile.TemporaryDirectory(prefix="gpu-benchmark-") as temporary:
                    _, old = legacy(source, start, seconds, "D>J>V", Path(temporary), args.stream,
                                    frames=native["frames"])
                if native["frames"] != old["frames"]:
                    raise RuntimeError(f"{name}: benchmark frame counts differ: GPU {native['frames']} vs stream {old['frames']}")
                samples.append({"seconds": seconds, "gpu": native, "legacy": old, "metadata": metadata})
            short, long = samples
            n = long["gpu"]["frames"] - short["gpu"]["frames"]
            if n <= 0:
                raise RuntimeError("Long benchmark did not contain additional frames")
            steady = {
                "gpu_pipeline_ms": 1000 * (long["gpu"]["pipeline_seconds"] - short["gpu"]["pipeline_seconds"]) / n,
                "gpu_process_ms": 1000 * (long["gpu"]["process_seconds"] - short["gpu"]["process_seconds"]) / n,
                "stream_ms": 1000 * (long["legacy"]["stream_seconds"] - short["legacy"]["stream_seconds"]) / n,
            }
            steady["gpu_fps"] = 1000 / steady["gpu_pipeline_ms"] if steady["gpu_pipeline_ms"] > 0 else None
            records.append({"case": name, "repeat": repeat, "samples": samples, "steady": steady})
            print(json.dumps({"case": name, "repeat": repeat, "steady": steady}), flush=True)
            (args.output / "benchmark.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("parity", "benchmark", "all"))
    parser.add_argument("--build", type=Path, default=DEFAULT_BUILD)
    parser.add_argument("--gpu", type=Path)
    parser.add_argument("--stream", type=Path)
    parser.add_argument("--output", type=Path, default=Path("G:/state-aware/director/gpu-resident"))
    parser.add_argument("--case", action="append", choices=[x[0] for x in CASES])
    parser.add_argument("--parity-seconds", type=float, default=0.5)
    parser.add_argument("--short-seconds", type=float, default=4.0)
    parser.add_argument("--long-seconds", type=float, default=8.0)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    args.gpu = args.gpu or args.build / "bin/Release/state_aware_gpu.exe"
    args.stream = args.stream or args.build / "bin/Release/state_aware_stream.exe"
    R.FFMPEG = str(args.build / "_deps/ffmpegsdk-src/bin/ffmpeg.exe")
    args.ffprobe = args.build / "_deps/ffmpegsdk-src/bin/ffprobe.exe"
    for executable in (args.gpu, args.stream, Path(R.FFMPEG), args.ffprobe):
        if not executable.is_file():
            raise FileNotFoundError(executable)
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    cases = sources(inventory, args.case)
    provenance = {"gpu_exe": str(args.gpu), "stream_exe": str(args.stream),
                  "gpu_sha256": hashlib.sha256(args.gpu.read_bytes()).hexdigest(),
                  "stream_sha256": hashlib.sha256(args.stream.read_bytes()).hexdigest()}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    if args.mode in ("parity", "all"):
        parity(args, cases)
    if args.mode in ("benchmark", "all"):
        benchmark(args, cases)


if __name__ == "__main__":
    main()
