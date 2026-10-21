"""Native D@4>J>F (sa_detail_jd4) vs Python JD4 (joint_rule floor4, g_max 3.5 -> stages F -> projection).
Two checks per frame: the J stage alone on an identical deband output, and the full chain. Final PQ codes are
compared with one float64 encoder. Run: python jd4_parity.py [frames] [g_star]"""
import json
import subprocess
import sys

import numpy as np

import joint_rule as J
import joint_sweep as JS
import metrics as M
import stages as S

frames = int(sys.argv[1]) if len(sys.argv) > 1 else 6
g_star = float(sys.argv[2]) if len(sys.argv) > 2 else 1.6
entries = [e for e in json.load(open("G:/state-aware/frames-v2/manifest.json")) if e["split"] in ("train", "validation") and e["kind"] == "still"]
titles = sorted({e["title"] for e in entries})
picked = [next(e for e in entries if e["title"] == t) for t in titles[::max(1, len(titles) // frames)]][:frames]
JS.WORK.mkdir(parents=True, exist_ok=True)
source, debanded, out = JS.WORK / "p.x0", JS.WORK / "p.xd", JS.WORK / "p.out"
worst = []
for e in picked:
    x0 = S.load_frame(e["path"])
    h, w = x0.shape[:2]
    code = S.code_step(e["bit_depth"])
    B = S.budget_limit(x0)
    JS.write(x0, source)
    rule = J.Joint(x0, code, "floor4")
    xe, info = rule.run(g_star, g_max=3.5)
    reference = S.budget_project(S.formation(xe, A=S.budget_amplitude(xe, B))[0], B)[0]
    JS.write(rule.xd, debanded)
    stage = JS.native(debanded, h, w, "J>F", g_star, out, budget_from=source)
    stage_ref = S.budget_project(S.formation(xe, A=S.budget_amplitude(xe, B))[0], B)[0]
    chain = JS.native(source, h, w, "D>J>F@4", g_star, out)
    rows = {}
    for label, native, ref in (("J stage", stage, stage_ref), ("full chain", chain, reference)):
        d = np.abs(M.pq_codes(native) - M.pq_codes(ref))
        rows[label] = (d.mean(), np.percentile(d, 99), np.percentile(d, 99.9), d.max(), (d > 0.25).mean())
        worst.append(d.max())
    print(f"{e['title'][:28]:28s} A_hat {info['A_hat']:.3f} k_hat {info['k_hat']:.4f}")
    for label, (mean, p99, p999, mx, frac) in rows.items():
        print(f"  {label:10s} PQ mean {mean:.4f} p99 {p99:.4f} p99.9 {p999:.4f} max {mx:.3f} frac>0.25 {frac:.2e}")
timing = subprocess.run([JS.EXE, "--input", str(source), "--width", str(w), "--height", str(h), "--order", "D>J>F",
                         "--deband-floor", "4", "--gain", str(g_star), "--iterations", "20"],
                        capture_output=True, text=True).stdout.strip()
print("timing (last frame):", timing)
