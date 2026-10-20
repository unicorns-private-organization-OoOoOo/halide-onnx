"""Recompute the letterbox crop of every SDR source in an inventory file, in place.

Serial on purpose: parallel full-resolution decodes from the USB drive (G:) caused a device
dropout on 2026-10-21."""
import json
import sys
from pathlib import Path

from inventory import detect_crop

inventory_path, split_path, ffmpeg_bin = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
inventory = json.loads(inventory_path.read_text())
excluded = json.loads(split_path.read_text()).get("exclude", {})
ffmpeg = str(ffmpeg_bin / "ffmpeg.exe")
for source in inventory["sources"]:
    if source["role"] != "sdr" or source["title"] in excluded:
        continue
    source["crop"] = detect_crop(ffmpeg, source["path"], source["width"], source["height"])
    if source["crop"] != [source["width"], source["height"], 0, 0]:
        print(f"{source['title']:36} {source['width']}x{source['height']} -> {source['crop']}", flush=True)
inventory_path.write_text(json.dumps(inventory, indent=1))
