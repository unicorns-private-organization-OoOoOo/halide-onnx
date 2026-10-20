import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

VIDEO_SUFFIXES = {".mkv", ".mp4", ".mov"}


def probe(ffprobe, path):
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,pix_fmt,width,height,r_frame_rate,color_transfer,color_primaries:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    data = json.loads(out.stdout)
    stream = data["streams"][0]
    num, den = (int(v) for v in stream["r_frame_rate"].split("/"))
    return {
        "codec": stream["codec_name"],
        "pix_fmt": stream["pix_fmt"],
        "width": stream["width"],
        "height": stream["height"],
        "fps": num / den,
        "transfer": stream.get("color_transfer", "unknown"),
        "primaries": stream.get("color_primaries", "unknown"),
        "duration": float(data["format"]["duration"]),
    }


def detect_cuts(ffmpeg, path, threshold):
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-threads", "0", "-i", str(path), "-an", "-sn",
         "-vf", f"scale=480:-2,scdet=threshold={threshold}", "-f", "null", "-"],
        capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"cut detection failed for {path}: {result.stderr[-2000:]}")
    return [float(t) for t in re.findall(r"lavfi\.scd\.time:\s*([0-9.]+)", result.stderr)]


def scenes_from_cuts(cuts, duration, fps, minimum_seconds):
    bounds = [0.0] + sorted(cuts) + [duration]
    scenes = []
    for start, end in zip(bounds, bounds[1:]):
        if end - start < minimum_seconds:
            continue
        scenes.append({"start": round(start, 4), "end": round(end, 4),
                       "first_frame": int(round(start * fps)), "last_frame": int(round(end * fps)) - 1})
    return scenes


def title_of(folder):
    title = re.sub(r"\s*-\s*trailer.*$|[-_]4k.*$|\s*\(\d{4}\).*$", "", folder, flags=re.IGNORECASE).strip().lower()
    return re.sub(r"\s+", "_", title)


def detect_crop(ffmpeg, path, width, height, threshold=28.0 / 255.0):
    """Largest active picture over the whole video: a row or column is active when any keyframe
    has a luma code above the threshold there, so dark scenes and fades cannot shrink it.
    Only keyframes are decoded (-skip_frame nokey). cropdetect is a GPL filter and is absent from
    the pinned LGPL FFmpeg build. Returns [w, h, x, y]."""
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "0", "-skip_frame", "nokey",
               "-i", str(path), "-an", "-sn", "-map", "0:v:0", "-vf", "format=gray16le",
               "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    rows, columns = np.zeros(height, bool), np.zeros(width, bool)
    level = threshold * 65535.0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        while True:
            raw = process.stdout.read(width * height * 2)
            if len(raw) != width * height * 2:
                break
            luma = np.frombuffer(raw, "<u2").reshape(height, width) > level
            rows |= luma.any(axis=1)
            columns |= luma.any(axis=0)
    if not rows.any():
        raise RuntimeError(f"{path}: no active picture found")
    top, bottom = int(np.argmax(rows)), height - int(np.argmax(rows[::-1]))
    left, right = int(np.argmax(columns)), width - int(np.argmax(columns[::-1]))
    top, left = top + top % 2, left + left % 2
    bottom, right = bottom - (bottom - top) % 2, right - (right - left) % 2
    return [right - left, bottom - top, left, top]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trailers", required=True)
    parser.add_argument("--ffmpeg-bin", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument("--min-scene-seconds", type=float, default=1.0)
    args = parser.parse_args()
    ffmpeg = str(Path(args.ffmpeg_bin) / "ffmpeg.exe")
    ffprobe = str(Path(args.ffmpeg_bin) / "ffprobe.exe")
    sources = []
    for folder in sorted(Path(args.trailers).iterdir()):
        if not folder.is_dir():
            continue
        for video in sorted(folder.iterdir()):
            if video.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            info = probe(ffprobe, video)
            entry = {"title": title_of(folder.name), "folder": folder.name, "path": str(video), **info,
                     "role": "converter_hdr" if info["transfer"] == "smpte2084" else "sdr"}
            if entry["role"] == "sdr":
                cuts = detect_cuts(ffmpeg, video, args.threshold)
                entry["cuts"] = cuts
                entry["scenes"] = scenes_from_cuts(cuts, info["duration"], info["fps"], args.min_scene_seconds)
                entry["crop"] = detect_crop(ffmpeg, video, info["width"], info["height"])
            sources.append(entry)
            print(f"{entry['title']:40} {entry['role']:13} {len(entry.get('scenes', [])):4} scenes", flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"threshold": args.threshold,
                                             "min_scene_seconds": args.min_scene_seconds,
                                             "sources": sources}, indent=1))


if __name__ == "__main__":
    main()
