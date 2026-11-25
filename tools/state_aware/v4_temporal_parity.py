import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ext/maths/experiments/v3_reference"))
import path_to_white as ptw

probe = Path(sys.argv[1])
rows = [json.loads(line) for line in subprocess.run([str(probe)], check=True, capture_output=True, text=True).stdout.splitlines()]
state = ptw.ShotWhite()
maximum = 0.0
for row in rows:
    if row["test"] != "white":
        continue
    raw = np.asarray(row["raw"])
    expected = np.r_[state.update((raw[:3], raw[3], raw[4]), cut=row["cut"], flash=row["flash"])]
    for backend in ("device", "cpu"):
        actual = np.asarray(row[backend])
        if not np.isfinite(actual).all():
            raise SystemExit(f"non-finite {backend} white at frame {row['index']}")
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
if maximum > 1e-5:
    raise SystemExit(f"device ShotWhite differs from reference by {maximum:.9g}")
print(f"device ShotWhite max absolute difference {maximum:.9g}")
