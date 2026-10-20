"""Recompute the letterbox crop of every SDR source in an inventory file, in place."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inventory import detect_crop

inventory_path, ffmpeg_bin = Path(sys.argv[1]), Path(sys.argv[2])
inventory = json.loads(inventory_path.read_text())
ffmpeg = str(ffmpeg_bin / "ffmpeg.exe")
sources = [s for s in inventory["sources"] if s["role"] == "sdr"]
with ThreadPoolExecutor(4) as pool:
    crops = list(pool.map(lambda s: detect_crop(ffmpeg, s["path"], s["width"], s["height"]), sources))
for source, crop in zip(sources, crops):
    source["crop"] = crop
    if crop != [source["width"], source["height"], 0, 0]:
        print(f"{source['title']:36} {source['width']}x{source['height']} -> {crop}", flush=True)
inventory_path.write_text(json.dumps(inventory, indent=1))
