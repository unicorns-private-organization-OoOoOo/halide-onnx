"""Proxy JD4 render and surrogates vs the numpy reference (joint_rule + stages + metrics) on train frames.
Run from tools/state_aware with PYTHONPATH=. : python -m proxy.check_losses [frames]"""
import json
import sys

import numpy as np
import torch

import joint_rule as J
import metrics as M
import stages as S
from proxy.cache import build_cache
from proxy.losses import contour_s1_smooth, detail_do, drift, halo_cvar
from proxy.render import luminance, render, to_device

count = int(sys.argv[1]) if len(sys.argv) > 1 else 2
entries = [e for e in json.load(open("G:/state-aware/frames-v2/manifest.json")) if e["split"] == "train" and e["kind"] == "still"]
for e in [entries[i] for i in np.linspace(0, len(entries) - 1, count).astype(int)]:
    x0 = S.load_frame(e["path"])
    code = S.code_step(e["bit_depth"])
    cache = to_device(build_cache(x0, code, f"{e['title']}_{e['scene']}_{e['frame']}"))
    xe, _ = J.Joint(x0, code, "floor4").run(1.6, g_max=3.5)
    B = S.budget_limit(x0)
    reference = S.budget_project(S.formation(xe, A=S.budget_amplitude(xe, B))[0], B)[0]
    base = cache["F_nits"].double().cpu().numpy()
    ref = M.frame_metrics(x0, reference, base, code)
    with torch.no_grad():
        out = render(cache, 1.6)
        q_f = cache["q_f"]
        d, o = detail_do(out["q"], q_f, cache["texture"])
        proxy = {"detail_gain_s2": float(d), "detail_orthogonal_s2": float(o),
                 "drift_lowpass_mad_nits": float(drift(out["y"], luminance(cache["F_nits"]))),
                 "halo_cvar": float(halo_cvar(out["q"], cache["env_max"], cache["env_min"], cache["halo_zone"])),
                 "contour_s1_smooth": float(contour_s1_smooth(out["q"], cache["ref_spread_h"], cache["ref_spread_w"], cache["flat"]))}
    diff = np.abs(M.pq_codes(out["nits"].double().cpu().numpy()) - M.pq_codes(reference))
    print(e["title"], e["frame"])
    print("  render PQ diff mean %.4f p99 %.4f max %.3f" % (diff.mean(), np.percentile(diff, 99), diff.max()))
    for k in ("detail_gain_s2", "detail_orthogonal_s2", "drift_lowpass_mad_nits"):
        print(f"  {k:24s} ref {ref[k]:.5f} proxy {proxy[k]:.5f}")
    print(f"  halo p99 ref {ref['halo_overshoot_p99']:.3f} / cvar proxy {proxy['halo_cvar']:.3f}; contour S1 hard {ref['contour_ref_s1']:.3f} / smooth {proxy['contour_s1_smooth']:.3f}")
