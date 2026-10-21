"""JD4 parity on the budget-active branch (k_hat < 1). The budget source is the frame scaled by s < 1, so
B = 1.1 * 203 * mean(s * y0) is lower than what E's output needs, which forces k_hat < 1 in both
implementations. Native: D>J>F with --budget-from the scaled frame. Python: Joint with B and A0 taken from the
scaled frame. Run: python jd4_parity_budget.py [scale] [frames]"""
import json
import sys

import numpy as np

import joint_rule as J
import joint_sweep as JS
import metrics as M
import stages as S

scale = float(sys.argv[1]) if len(sys.argv) > 1 else 0.85
frames = int(sys.argv[2]) if len(sys.argv) > 2 else 4
entries = [e for e in json.load(open("G:/state-aware/frames-v2/manifest.json")) if e["split"] == "train" and e["kind"] == "still"]
picked = [entries[i] for i in np.linspace(0, len(entries) - 1, frames * 7).astype(int)]
JS.WORK.mkdir(parents=True, exist_ok=True)
source, budget, out = JS.WORK / "b.x0", JS.WORK / "b.xs", JS.WORK / "b.out"
done = 0
for e in picked:
    x0 = S.load_frame(e["path"])
    if (x0 @ S.WGT).mean() < 0.05:
        continue
    h, w = x0.shape[:2]
    xs = x0 * scale
    rule = J.Joint(x0, S.code_step(e["bit_depth"]), "floor4")
    rule.B = S.budget_limit(xs)
    rule.A0 = J.amplitude(*J.moments(xs), rule.B)
    xe, info = rule.run(1.6, g_max=3.5)
    reference = S.budget_project(S.formation(xe, A=S.budget_amplitude(xe, rule.B))[0], rule.B)[0]
    JS.write(x0, source)
    JS.write(xs, budget)
    native = JS.native(source, h, w, "D>J>F@4", 1.6, out, budget_from=budget)
    d = np.abs(M.pq_codes(native) - M.pq_codes(reference))
    print(f"{e['title'][:26]:26s} A0 {rule.A0:.2f} A_hat {info['A_hat']:.3f} k_hat {info['k_hat']:.4f} | "
          f"PQ mean {d.mean():.4f} p99 {np.percentile(d, 99):.4f} p99.9 {np.percentile(d, 99.9):.4f} max {d.max():.3f} "
          f"frac>0.25 {(d > 0.25).mean():.2e}", flush=True)
    done += 1
    if done == frames:
        break
