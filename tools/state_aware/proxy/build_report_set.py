"""Fresh report set: N validation stills per title, excluding every frame already used for monitoring
(index_validation.json). Writes index_validation_report.json. Resumable."""
import json
import sys

import numpy as np

import stages as S
from proxy.cache import CACHE_DIR, build_cache

per_title = int(sys.argv[1]) if len(sys.argv) > 1 else 12
used = {(i["title"], i["scene"], i["frame"]) for i in json.loads((CACHE_DIR / "index_validation.json").read_text())}
entries = [e for e in json.load(open("G:/state-aware/frames-v2/manifest.json"))
           if e["split"] == "validation" and e["kind"] == "still" and (e["title"], e["scene"], e["frame"]) not in used]
index = []
for title in sorted({e["title"] for e in entries}):
    own = [e for e in entries if e["title"] == title]
    for e in [own[i] for i in np.linspace(0, len(own) - 1, min(per_title, len(own))).astype(int)]:
        name = f"report_{e['title']}_{e['scene']}_{e['frame']}"
        if not (CACHE_DIR / f"{name}.pt").exists():
            build_cache(S.load_frame(e["path"]), S.code_step(e["bit_depth"]), name)
        index.append({"name": name, "title": e["title"], "scene": e["scene"], "frame": e["frame"]})
        print(len(index), name, flush=True)
(CACHE_DIR / "index_validation_report.json").write_text(json.dumps(index, indent=1))
