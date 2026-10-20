import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

STILL_FRACTIONS = (0.15, 0.5, 0.85)


def scene_frames(scene, window):
    first, last = scene["first_frame"], scene["last_frame"]
    span = last - first
    picks = {first + int(round(span * f)): "still" for f in STILL_FRACTIONS}
    start = first + span // 2
    for offset in range(window):
        frame = start + offset
        if frame <= last:
            picks.setdefault(frame, "window")
    return picks


def extract_source(ffmpeg, source, picks, width, destination_for):
    crop_w, crop_h, crop_x, crop_y = source.get("crop", [source["width"], source["height"], 0, 0])
    height = int(round(crop_h * width / crop_w / 2)) * 2
    scale = (f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y},"
             f"scale={width}:{height}:flags=lanczos+accurate_rnd+full_chroma_int+bitexact"
             f":in_color_matrix=bt709:in_range=tv:out_range=pc")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "0",
               "-i", source["path"], "-an", "-sn", "-map", "0:v:0",
               "-vf", f"{scale},format=rgb48le", "-fps_mode", "passthrough",
               "-f", "rawvideo", "pipe:1"]
    frame_bytes = width * height * 6
    last = max(picks)
    written = {}
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        for index in range(last + 1):
            raw = process.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                break
            if index in picks:
                rgb = np.frombuffer(raw, dtype="<u2").reshape(height, width, 3)
                path = destination_for(index)
                path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(path), rgb[:, :, ::-1]):
                    raise RuntimeError(f"cannot write {path}")
                written[index] = path
        process.kill()
    if len(written) != len(picks):
        raise RuntimeError(f"{source['path']}: expected {len(picks)} frames, decoded {len(written)}")
    return written, height

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--ffmpeg-bin", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--window", type=int, default=3)
    args = parser.parse_args()
    inventory = json.loads(Path(args.inventory).read_text())
    split = json.loads(Path(args.split).read_text())
    assignment = {title: name for name in ("train", "validation", "test") for title in split[name]}
    ffmpeg = str(Path(args.ffmpeg_bin) / "ffmpeg.exe")
    output = Path(args.output)
    manifest = []
    for source in inventory["sources"]:
        if source["role"] != "sdr" or source["title"] in split.get("exclude", {}):
            continue
        group = assignment.get(source["title"])
        if group is None:
            raise RuntimeError(f"title {source['title']} has no split assignment")
        stem = Path(source["path"]).stem.replace(" ", "_")
        picks, owner = {}, {}
        for index, scene in enumerate(source["scenes"]):
            for frame, kind in scene_frames(scene, args.window).items():
                picks[frame] = kind
                owner[frame] = index
        target = output / group / source["title"] / stem
        files, height = extract_source(
            ffmpeg, source, picks, args.width,
            lambda frame: target / f"scene_{owner[frame]:03d}" / f"frame_{frame:06d}.png")
        for frame, path in sorted(files.items()):
            manifest.append({"split": group, "title": source["title"], "source": source["path"],
                             "scene": owner[frame], "frame": frame, "kind": picks[frame],
                             "bit_depth": 10 if "10" in source["pix_fmt"] else 8,
                             "width": args.width, "height": height, "path": str(path)})
        print(f"{group:10} {source['title']:40} {len(files):5} frames", flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
