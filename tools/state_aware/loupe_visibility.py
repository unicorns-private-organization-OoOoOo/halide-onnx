"""Render full D>J>V and V-only versions of selected shots as lossless PQ HEVC, plus skin-block crops."""
import argparse
import json
import subprocess
from pathlib import Path

import render_ab as R
import loupe_structure as S


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shots", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--stream", required=True)
    parser.add_argument("--crops", type=Path, help="JSON {shot_id: [[y, x], ...]} at 480-wide lint resolution")
    args = parser.parse_args()
    R.FFMPEG = args.ffmpeg
    crops = json.loads(args.crops.read_text()) if args.crops else {}
    for shot in json.loads(args.shots.read_text()):
        sid = shot["id"]
        if (args.work / f"{sid}.out.mp4").exists():
            continue
        command, height = R.decode_command(shot["source"], shot["source"]["start"], 6, frames=S.FRAMES)
        raw = subprocess.run(command, capture_output=True, check=True).stdout
        full = S.run_stream(args.stream, raw, height, "D>J>V", shot["budget"], shot["amp"], args.work / "w1.log")
        base = S.run_stream(args.stream, raw, height, "V", shot["budget"], shot["amp"], args.work / "w2.log")
        S.encode(args.ffmpeg, full, height, args.work / f"{sid}.out.mp4")
        S.encode(args.ffmpeg, base, height, args.work / f"{sid}.base.mp4")
        scale = 1920 / 480
        for i, (y, x) in enumerate(crops.get(sid, [])):
            box = f"{int(64 * scale)}:{int(64 * scale)}:{int(x * scale)}:{int(y * scale)}"
            for name in ("out", "base"):
                subprocess.run([args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(args.work / f"{sid}.{name}.mp4"),
                                "-vf", f"crop={box},scale=512:-1:flags=neighbor", "-frames:v", "1", str(args.work / f"{sid}.crop{i}.{name}.png")], check=True)
        print(sid, "encoded", flush=True)


if __name__ == "__main__":
    main()
