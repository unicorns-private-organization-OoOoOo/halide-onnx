"""Per-region ColorVideoVDP visibility for one shot, and brightness-pumping frame strips.

Runs in the cvvdp venv. Region map: max-over-frames supra-threshold heatmap saved as PNG plus a
per-region JOD grid. Pumping strips: source/render frame pairs around the largest in-shot ratio jump.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import pycvvdp


def region_map(ffmpeg, work, sid, display, config):
    m = pycvvdp.cvvdp(display_name=display, config_paths=[str(config)], heatmap="supra-threshold",
                      device=torch.device("cuda"), quiet=True)
    vs = pycvvdp.video_source_file(str(work / f"{sid}.out.mp4"), str(work / f"{sid}.base.mp4"),
                                   display_photometry=m.display_photometry, full_screen_resize=None)
    q, stats = m.predict_video_source(vs)
    hm = stats["heatmap"][0].float().numpy()  # [3, F, H, W] sRGB overlay
    peak = hm.max(axis=1).transpose(1, 2, 0)  # [H, W, 3] max over frames
    from PIL import Image
    Image.fromarray((peak * 255).clip(0, 255).astype("uint8")).save(work / f"{sid}.regionmap.png")
    raw = pycvvdp.cvvdp(display_name=display, config_paths=[str(config)], heatmap="raw",
                        device=torch.device("cuda"), quiet=True)
    _, rs = raw.predict_video_source(pycvvdp.video_source_file(str(work / f"{sid}.out.mp4"), str(work / f"{sid}.base.mp4"),
                                     display_photometry=raw.display_photometry, full_screen_resize=None))
    diff = rs["heatmap"][0, 0].float().numpy().max(axis=0)  # [H, W] raw max difference over frames
    h, w = diff.shape
    grid = [[float(diff[y:y + h // 6, x:x + w // 8].max()) for x in range(0, w, w // 8)] for y in range(0, h, h // 6)]
    result = {"shot": sid, "jod": float(q), "region_max_grid": grid,
              "region_p99": float(np.percentile(diff, 99)), "region_max": float(diff.max())}
    (work / f"{sid}.regionmap.json").write_text(json.dumps(result, indent=1))
    print(sid, "JOD", round(float(q), 3), "region_max", round(float(diff.max()), 3), flush=True)


def pumping_strip(ffmpeg, render, source, start, crop, sid, work, offset):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import loupe_lint as L
    from stages import WGT
    height = round(L.W * crop[1] / crop[0] / 2) * 2
    out = L.decode(ffmpeg, render, None, None, "bt2020", height)
    wide = L.decode(ffmpeg, source, start - 2, crop, "bt709", height, len(out) + 96)
    k, _ = L.align(wide, out)
    src = wide[k:k + len(out)]
    o = L.pq_dec(out) @ WGT
    b = 203.0 * ((src ** 2.4) @ L.M709_TO_2020.T @ WGT)
    ratio = np.log(np.maximum(o.mean(axis=(1, 2)), 1e-6) / np.maximum(b.mean(axis=(1, 2)), 1e-6))
    v = np.maximum((src ** 2.4) @ L.M709_TO_2020.T @ WGT, 0) ** (1 / 2.4)
    cut = np.abs(np.diff(v, axis=0)).mean(axis=(1, 2)) > 0.08
    steps = np.abs(np.diff(ratio)); steps[cut] = 0
    t = int(np.argmax(steps))
    from PIL import Image
    rows = []
    for f in (max(0, t - 1), t, t + 1, min(len(out) - 1, t + 2)):
        s = (src[f] * 255).clip(0, 255).astype("uint8")
        r = (L.pq_dec(out[f:f + 1])[0] / 1000.0)
        r = (np.clip(r, 0, 1) ** (1 / 2.4) * 255).clip(0, 255).astype("uint8")
        pair = np.concatenate([s, np.full((height, 8, 3), 255, "uint8"), r], axis=1)
        rows.append(pair); rows.append(np.full((6, pair.shape[1], 3), 128, "uint8"))
    Image.fromarray(np.concatenate(rows[:-1])).save(work / f"{sid}.pumping.png")
    print(sid, "jump frame", t, "ratio delta", round(float(steps[t]), 3), "cuts", int(cut.sum()), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ffmpeg", required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--display", default="user_hdr_1000")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--region", nargs="*", default=[])
    p.add_argument("--pumping", type=Path, help="JSON list of {id, source, start, crop, render}")
    a = p.parse_args()
    for sid in a.region:
        region_map(a.ffmpeg, a.work, sid, a.display, a.config)
    if a.pumping:
        for j in json.loads(a.pumping.read_text()):
            pumping_strip(a.ffmpeg, j["render"], j["source"], j["start"], j["crop"], j["id"], a.work, 0)


if __name__ == "__main__":
    main()
