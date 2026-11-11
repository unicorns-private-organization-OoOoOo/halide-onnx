"""Loupe lint structure rules: halo and contour of D>J>V output against a V-only formation baseline.

Both runs use the same source decode and identical LOOK/AMP_MAX/budget/white/peak, so any
difference comes from the detail stages D and J. Each shot's output and baseline are also written
as lossless PQ HEVC for a visibility check.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

import metrics as M
import render_ab as R
from loupe_lint import M709_TO_2020, pq_dec

FRAMES, EVERY = 144, 24


def run_stream(stream, raw, height, order, budget, amp, log):
    args = [stream, "1920", str(height), order, "1.6", "4", "1.0", "1.25", str(amp), "ptw,taper,sky", "shot", str(log),
            "--budget-factor", str(budget)]
    return subprocess.run(args, input=raw, capture_output=True, check=True).stdout


def to_frames(data, height, pq, idx):
    a = np.frombuffer(data, "<u2").reshape(-1, 3, height, 1920)[idx][:, [2, 0, 1]].astype(np.float32) / 65535
    a = a.transpose(0, 2, 3, 1)
    return pq_dec(a) if pq else (a ** 2.4) @ M709_TO_2020.T


def encode(ffmpeg, data, height, path):
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gbrp16le",
                    "-s", f"1920x{height}", "-r", "24000/1001", "-color_range", "pc", "-i", "pipe:0",
                    "-vf", "scale=out_color_matrix=bt2020:out_range=tv,format=yuv444p10le",
                    "-c:v", "libx265", "-x265-params", "lossless=1:log-level=error", "-color_primaries", "bt2020",
                    "-color_trc", "smpte2084", "-colorspace", "bt2020nc", "-color_range", "tv", str(path)],
                   input=data, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shots", type=Path, help="JSON list of {id, source{path,start,crop,...}, budget, amp}")
    parser.add_argument("work", type=Path)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--stream", required=True)
    args = parser.parse_args()
    R.FFMPEG = args.ffmpeg
    out_path = args.work / "structure.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for shot in json.loads(args.shots.read_text()):
        if shot["id"] in results:
            continue
        command, height = R.decode_command(shot["source"], shot["source"]["start"], 6, frames=FRAMES)
        expected = FRAMES * 1920 * height * 6
        for attempt in range(3):
            raw = subprocess.run(command, capture_output=True, check=True).stdout
            if len(raw) == expected:
                break
            print(shot["id"], "decode returned", len(raw), "of", expected, "bytes; retrying", flush=True)
        else:
            raise RuntimeError(f"{shot['id']}: source decode returned no usable frames")
        full = run_stream(args.stream, raw, height, "D>J>V", shot["budget"], shot["amp"], args.work / "w1.log")
        base = run_stream(args.stream, raw, height, "V", shot["budget"], shot["amp"], args.work / "w2.log")
        idx = sorted(set(range(0, FRAMES, EVERY)) | set(range(24)) | set(range(96, 120)))
        src, o, b = (dict(zip(idx, to_frames(d, height, pq, idx))) for d, pq in ((raw, False), (full, True), (base, True)))
        per = [M.frame_metrics(src[t], o[t], b[t], 1 / 255, 1000.0) for t in range(0, FRAMES, EVERY)]
        keep = ("contour_density", "contour_density_base", "contour_ref_density", "contour_ref_s1", "contour_ref_jump", "halo_overshoot_p99",
                "halo_overshoot_max", "flat_step_p99", "flat_step_p99_base", "flat_noise", "flat_noise_base")
        m = {k: float(np.nanmax([p[k] for p in per])) for k in keep}
        spans = [M.temporal_flicker(*([d[t] for t in span] for d in (src, o, b))) for span in (range(24), range(96, 120))]
        m.update({k: max(s[k] for s in spans) for k in spans[0]})
        results[shot["id"]] = m
        out_path.write_text(json.dumps(results, indent=1))
        print(shot["id"], {k: round(v, 2) for k, v in m.items()}, flush=True)


if __name__ == "__main__":
    main()
