import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import stages as S

LEVELS = ("1.0", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6")
FIELDS = ("output_chroma_mean", "outside_709", "edge_gain", "output_chroma_rms", "apl_ratio")
CHROMA_RELATIVE_TOLERANCE = 1e-4
EDGE_FLAT_CRITERION = 0.01


class ProofError(RuntimeError):
    pass


def run(command, **kwargs):
    result = subprocess.run(command, capture_output=True, **kwargs)
    if result.returncode != 0:
        raise ProofError(f"command failed ({result.returncode}): {command}\n{result.stderr.decode(errors='replace')}")
    return result


def ffprobe_path(ffmpeg):
    path = Path(ffmpeg)
    name = "ffprobe" + path.suffix
    return str(path.with_name(name)) if path.parent != Path(".") else name


def probe(ffprobe, video):
    command = [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
               "stream=width,height,nb_read_packets,r_frame_rate", "-of", "json", str(video)]
    stream = json.loads(run(command).stdout)["streams"][0]
    return command, {"width": int(stream["width"]), "height": int(stream["height"]),
                     "frames": int(stream["nb_read_packets"]), "fps": stream["r_frame_rate"]}


def sample_source(source_raw, path, width, height, frames, sample_every):
    frame_bytes = width * height * 3 * 2
    size = Path(source_raw).stat().st_size
    if size != frame_bytes * frames:
        raise ProofError(f"source size {size} != {frames} frames of {frame_bytes} bytes")
    indices = list(range(0, frames, sample_every))
    with open(source_raw, "rb") as src, open(path, "wb") as dst:
        for index in indices:
            src.seek(index * frame_bytes)
            data = src.read(frame_bytes)
            if len(data) != frame_bytes:
                raise ProofError(f"short source read at frame {index}")
            dst.write(data)
    return indices


def decode_command(ffmpeg, video, sample_every):
    chain = (f"hwdownload,format=p010le,select='not(mod(n\\,{sample_every}))',"
             "scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int+bitexact,"
             "format=gbrpf32le")
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
            "-i", str(video), "-vf", chain, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-"]


def decode_hdr(ffmpeg, video, path, width, height, expected, sample_every):
    command = decode_command(ffmpeg, video, sample_every)
    plane = width * height
    frame_bytes = plane * 3 * 4
    decoded = 0
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with open(path, "wb") as dst:
        while True:
            data = process.stdout.read(frame_bytes)
            if not data:
                break
            if len(data) != frame_bytes:
                process.kill()
                raise ProofError(f"{video}: partial decoded frame ({len(data)} of {frame_bytes} bytes)")
            g, b, r = np.frombuffer(data, dtype="<f4").reshape(3, height, width)
            pq = np.stack((r, g, b)).astype(np.float64)
            dst.write(S.pq_decode(pq).astype("<f4").tobytes())
            decoded += 1
    stderr = process.stderr.read().decode(errors="replace")
    if process.wait() != 0:
        raise ProofError(f"decode failed for {video}: {stderr}")
    if decoded != expected:
        raise ProofError(f"{video}: decoded {decoded} sampled frames, expected {expected}")
    return command, decoded


def read_jsonl(path, indices):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len(rows) != len(indices):
        raise ProofError(f"{path}: {len(rows)} native rows, expected {len(indices)}")
    for position, row in enumerate(rows):
        missing = [field for field in FIELDS if field not in row]
        if missing:
            raise ProofError(f"{path}: row {position} missing {missing}")
        row["source_frame"] = indices[position]
    return rows


def increasing(values, tolerance):
    steps = [b - a for a, b in zip(values, values[1:])]
    return {"steps": steps, "tolerance": tolerance,
            "nondecreasing_within_tolerance": all(step >= -tolerance for step in steps),
            "strictly_increasing_beyond_tolerance": all(step > tolerance for step in steps)}


def measure(directory: Path, source_raw: Path, width: int, height: int, frames: int, fps: str, ffmpeg: str,
            native: str, sample_every: int = 12) -> dict:
    directory = Path(directory)
    videos = [directory / f"look_{level}.mp4" for level in LEVELS]
    missing = [str(video) for video in videos if not video.is_file()]
    if missing:
        raise ProofError(f"missing videos: {missing}")
    work = directory / "_slider_proof_tmp"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    sdr = work / "sampled.gbr16"
    indices = sample_source(source_raw, sdr, width, height, frames, sample_every)
    ffprobe = ffprobe_path(ffmpeg)
    commands = {"probe": {}, "decode": {}, "native": {}}
    counts = {"source_frames": frames, "sampled_frames": len(indices), "levels": {}}
    readings = {}
    for level, video in zip(LEVELS, videos):
        probe_command, info = probe(ffprobe, video)
        commands["probe"][level] = probe_command
        if info["frames"] != frames or info["width"] != width or info["height"] != height:
            raise ProofError(f"{video}: {info} does not match {width}x{height} x {frames}")
        hdr = work / f"look_{level}.f32"
        decode, decoded = decode_hdr(ffmpeg, video, hdr, width, height, len(indices), sample_every)
        commands["decode"][level] = decode
        output = work / f"look_{level}.jsonl"
        native_command = [native, "--sequence", str(width), str(height), str(hdr), str(sdr), str(output)]
        run(native_command)
        commands["native"][level] = native_command
        readings[level] = read_jsonl(output, indices)
        counts["levels"][level] = {**info, "fps_requested": fps, "strict_same_frames": info["frames"] == frames,
                                   "geometry_same": True, "decoded_sampled": decoded,
                                   "native_rows": len(readings[level])}
        hdr.unlink()
    means = {field: [float(np.mean([row[field] for row in readings[level]])) for level in LEVELS] for field in FIELDS}
    chroma = means["output_chroma_mean"]
    outside = means["outside_709"]
    edge = np.array(means["edge_gain"])
    edge_drift = float((edge.max() - edge.min()) / abs(edge.mean())) if edge.mean() else float("inf")
    trends = {
        "output_chroma_mean": increasing(chroma, CHROMA_RELATIVE_TOLERANCE * max(abs(v) for v in chroma)),
        "outside_709": increasing(outside, 1.0 / (width * height)),
        "edge_gain": {"relative_peak_to_peak": edge_drift, "flat_criterion": EDGE_FLAT_CRITERION,
                      "flat": edge_drift <= EDGE_FLAT_CRITERION},
    }
    proof = {
        "levels": list(LEVELS), "width": width, "height": height, "fps": fps, "sample_every": sample_every,
        "source_raw": str(source_raw), "sampled_source_frames": indices,
        "decode_conversion": "cuda hwdownload p010le -> scale bt2020nc tv->pc gbrpf32le -> planar RGB PQ -> stages.pq_decode BT.2020 nits",
        "tolerances": {"chroma_relative": CHROMA_RELATIVE_TOLERANCE, "outside_709_absolute": "one pixel = 1/(W*H)",
                       "edge_gain_flat_relative_peak_to_peak": EDGE_FLAT_CRITERION},
        "means": means, "trends": trends, "counts": counts, "commands": commands, "per_frame": readings,
    }
    (directory / "proof.json").write_text(json.dumps(proof, indent=2))
    shutil.rmtree(work)
    return proof
