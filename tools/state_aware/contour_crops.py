"""Re-score real frames where D raised the self-normalised contour count the most, with the
fixed-reference contour metric (spread taken from the F baseline)."""
import json
import sys
from collections import defaultdict

import numpy as np

import metrics as M
import stages as S

run = sys.argv[1]
count = int(sys.argv[2]) if len(sys.argv) > 2 else 6
records = defaultdict(dict)
for line in open(f"{run}/records.jsonl"):
    r = json.loads(line)
    records[(r["source"], r["scene"], r["frame"])][r["order"].split("|")[0]] = r
paths = {(e["source"], e["scene"], e["frame"]): e["path"] for e in json.load(open("G:/state-aware/frames/manifest.json"))}
ranked = sorted((v["D>F"]["contour_density"] - v["F"]["contour_density"], k) for k, v in records.items() if "D>F" in v and "F" in v)
print(f"{'frame':52s} {'self F':>8s} {'self D>F':>9s} {'ref D>F':>8s} {'S1 F':>7s} {'S1 D>F':>7s} {'S2 F':>7s} {'S2 D>F':>7s}")
for _, key in ranked[-count:]:
    x0 = S.load_frame(paths[key])
    code = S.code_step(8)
    masks = M.source_masks(x0, code)
    ys, xs = np.nonzero(masks["flat"])
    cy, cx = int(np.clip(np.median(ys), 128, x0.shape[0] - 128)), int(np.clip(np.median(xs), 128, x0.shape[1] - 128))
    window = (slice(cy - 128, cy + 128), slice(cx - 128, cx + 128))
    crop = x0[window].copy()
    A0 = S.formation_amplitude(x0)
    base = M.pq_codes(S.formation(crop, A=A0)[0])
    out = M.pq_codes(S.formation(S.deband(crop, code)[0], A=A0)[0])
    flat = masks["flat"][window]
    self_base, self_out = M.coherent_steps(base, flat)[0], M.coherent_steps(out, flat)[0]
    ref_base = M.coherent_steps(base, flat, reference=base)
    ref_out = M.coherent_steps(out, flat, reference=base)
    name = f"{key[0].split(chr(92))[-1][:30]} s{key[1]} f{key[2]}"
    print(f"{name:52s} {self_base:8.2f} {self_out:9.2f} {ref_out[0]:8.2f} {ref_base[1]:7.2f} {ref_out[1]:7.2f} {ref_base[2]:7.2f} {ref_out[2]:7.2f}")
