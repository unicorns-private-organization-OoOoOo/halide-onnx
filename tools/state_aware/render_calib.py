"""Threshold-calibration blind A/B set: 8 pairs, 6 s, HDR10 via render_ab path."""
import json
import os
from pathlib import Path
os.environ["SA_STREAM"] = str(Path(__file__).resolve().parents[2] / "cmake-build-director/bin/Release/state_aware_stream.exe")
import random
import re
import subprocess
import tempfile
import threading

import numpy as np

import render_ab as R

OUT = Path("G:/state-aware/calib")
SECONDS = 6.0

PAIRS = [
    ("sv_look", "spider-man_across_the_spider-verse", "Spiderverse", 12.88, (1.0, 1.0), (1.0, 1.25)),
    ("noc_look", "nocturne", "Trailer", 9.05, (1.0, 1.0), (1.0, 1.25)),
    ("cat_look", "the_cat_in_the_hat", "CATastrophe", 0.5, (1.0, 1.0), (1.0, 1.25)),
    ("hg_look", "the_hunger_games_sunrise_on_the_reaping", "Trailer", 0.5, (1.0, 1.0), (1.0, 1.25)),
    ("dune_det", "dune_part_two", "Trailer", 83.33, (0.41, 1.25), (1.0, 1.25)),
    ("qp_det", "a_quiet_place_-_day_one", "Trailer", 41.08, (0.512, 1.25), (1.0, 1.25)),
    ("sv_det", "spider-man_across_the_spider-verse", "Spiderverse", 77.75, (0.41, 1.25), (1.0, 1.25)),
    ("qp_ctl", "a_quiet_place_-_day_one", "Trailer", 19.64, (1.0, 1.25), (1.0, 1.25)),
]

def render_variant(source, start, height, fps, emult, look, path):
    decode, _ = R.decode_command(source, start, SECONDS)
    size = R.WIDTH * height * 6
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        subprocess.run(decode, stdout=tmp, stderr=subprocess.DEVNULL, check=True)
        raw_path = tmp.name
    raw_hevc = path.with_suffix(".hevc")
    p = subprocess.Popen([R.STREAM, str(R.WIDTH), str(height), "D>J>F", "1.6", "4",
                          str(emult), str(look)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    p3 = subprocess.Popen(R.encode_command(height, fps, raw_hevc), stdin=subprocess.PIPE,
                          stderr=subprocess.DEVNULL)

    def feed():
        with open(raw_path, "rb") as f:
            while chunk := f.read(1 << 20):
                try:
                    p.stdin.write(chunk)
                except BrokenPipeError:
                    return
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    max_cll, max_fall = 0.0, 0.0
    with open(raw_path, "rb") as f:
        while True:
            raw = f.read(size)
            if len(raw) != size:
                break
            frame = p.stdout.read(size)
            if len(frame) != size:
                break
            codes = np.frombuffer(frame, "<u2").reshape(3, height, R.WIDTH) >> 6
            brightest = R.PQ_NITS[codes.max(axis=0)]
            max_cll = max(max_cll, float(brightest.max()))
            max_fall = max(max_fall, float(brightest.mean()))
            p3.stdin.write(frame)
    t.join()
    p.wait()
    p3.stdin.close()
    p3.wait()
    Path(raw_path).unlink(missing_ok=True)
    return int(np.ceil(max_cll)), int(np.ceil(max_fall))


def main():
    inv = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261023)
    key = {}
    for clip, title, part, start, v0, v1 in PAIRS:
        source = next(s for s in inv["sources"] if s["title"] == title and part in Path(s["path"]).name)
        _, height = R.decode_command(source, start, SECONDS)
        fps = f"{source.get('fps', 24000 / 1001):.6f}"
        labels = ["A", "B"]
        rng.shuffle(labels)
        light = {}
        for variant, lab in zip((v0, v1), labels):
            light[lab] = render_variant(source, start, height, fps, *variant, OUT / f"{clip}_{lab}.hevc")
        pair = (max(v[0] for v in light.values()), max(v[1] for v in light.values()))
        for lab in labels:
            hevc = OUT / f"{clip}_{lab}.hevc"
            if tuple(light[lab]) != pair:
                hevc.write_bytes(R.insert_sei(hevc.read_bytes(), R.hdr10_sei(*pair)))
            else:
                hevc.write_bytes(R.insert_sei(hevc.read_bytes(), R.hdr10_sei(*light[lab])))
            rate = "24000/1001" if abs(float(fps) - 24000 / 1001) < 1e-3 else f"{round(float(fps))}/1"
            subprocess.run([R.FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-r", rate, "-i", str(hevc),
                            "-c", "copy", "-color_primaries", "bt2020", "-color_trc", "smpte2084",
                            "-colorspace", "bt2020nc", "-color_range", "tv", str(OUT / f"{clip}_{lab}.mkv")],
                           check=True)
            hevc.unlink(missing_ok=True)
        key[clip] = {lab: {"emult": v[0], "look": v[1]} for lab, v in zip(labels, (v0, v1))}
        key[clip]["light"] = pair
        key[clip]["source"] = {"title": title, "part": part, "start": start}
        print(clip, pair, flush=True)
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    (OUT / "README.txt").write_text(
        "Threshold-calibration blind pairs (HEVC Main10, PQ, BT.2020, 6 s).\n"
        "Per pair, write one line: <clip> A / B / same plus optional reason\n"
        "(detail, colour, skin, whites, blacks, brightness, artefacts).\n"
        "key.json holds the answers: open it only after scoring.\n")


if __name__ == "__main__":
    main()
