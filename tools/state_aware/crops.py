"""Side-by-side crops (F | E>F | D@4>E>F | JD4) for visual review, PQ-encoded to 8-bit for viewing.
Crops are centred on the source's flat region with the largest D@4 contour reduction."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import joint_rule as J
import joint_sweep as JS
import metrics as M
import stages as S

out_dir = Path("G:/state-aware/checks/m4-crops")
out_dir.mkdir(parents=True, exist_ok=True)
records = [json.loads(line) for line in open(sys.argv[1])]
gain = {}
manifest = {(e["title"], e["scene"], e["frame"]): e for e in json.loads(Path("G:/state-aware/frames-v2/manifest.json").read_text())}
for r in records:
    if r["family"] in ("E>F", "D>E>F@4") and r["value"] == 1.6 and np.isfinite(r["contour_ref_s1"]):
        gain.setdefault((r["title"], r["scene"], r["frame"]), {})[r["family"]] = r["contour_ref_s1"]
count = int(sys.argv[2]) if len(sys.argv) > 2 else 6
ranked = sorted(((v["E>F"] - v["D>E>F@4"], k) for k, v in gain.items() if len(v) == 2), reverse=True)
picked, titles = [], set()
for _, key in ranked:
    if key[0] not in titles and len(picked) < count:
        picked.append(key)
        titles.add(key[0])
JS.WORK.mkdir(parents=True, exist_ok=True)
for key in picked:
    entry = manifest[key]
    x0 = S.load_frame(entry["path"])
    h, w = x0.shape[:2]
    code = S.code_step(entry["bit_depth"])
    source = JS.WORK / "crop.x0"
    scratch = JS.WORK / "crop.xe"
    out = JS.WORK / "crop.out"
    JS.write(x0, source)
    panels = {"F": JS.native(source, h, w, "F", 1.0, out),
              "E>F": JS.native(source, h, w, "E>F", 1.6, out),
              "D@4>E>F": JS.native(source, h, w, "D>E>F@4", 1.6, out)}
    xe, _ = J.Joint(x0, code, "floor4").run(1.6, g_max=3.5)
    JS.write(xe, scratch)
    panels["JD4"] = JS.native(scratch, h, w, "F", 1.0, out, budget_from=source)
    flat = M.source_masks(x0, code)["flat"].astype(float)
    density = cv2.boxFilter(flat, -1, (256, 256))
    cy, cx = np.unravel_index(np.argmax(density[128:h - 128, 192:w - 192]), (h - 256, w - 384))
    cy, cx = cy + 128, cx + 192
    tiles = []
    for name, image in panels.items():
        q = S.pq_encode(image)[cy - 128:cy + 128, cx - 192:cx + 192]
        tile = np.clip(q * 255.0 + 0.5, 0, 255).astype(np.uint8)[:, :, ::-1]
        tile = cv2.resize(np.ascontiguousarray(tile), (768, 512), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles.append(tile)
    sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    path = out_dir / f"{key[0]}_s{key[1]}_f{key[2]}.png"
    cv2.imwrite(str(path), sheet)
    print(path, flush=True)
