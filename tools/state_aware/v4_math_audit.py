import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/state_aware"))
import loupe_lint as L
import loupe_meters as LM


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def delta(a, b):
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).ravel()
    return {"max": float(d.max()), "p99": float(np.quantile(d, .99)), "mean": float(d.mean())}


def read_image(path, h, w, c):
    return np.moveaxis(np.fromfile(path, dtype=np.float32).reshape(c, h, w), 0, -1).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=Path, default=ROOT / "cmake-build-director/bin/Release/v4_probe.exe")
    ap.add_argument("--temporal-probe", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--maths", type=Path, default=ROOT / "ext/maths")
    args = ap.parse_args()
    LM.below_normal()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.maths / "experiments/v4_formation"))
    import gated
    import near_white_options as nwo
    import shadow_lift
    import sky_pastel_protect as spp
    v3 = gated.v3ref
    ptw = v3._load_path_to_white()
    fixtures = {"shadow": shadow_lift.grid(), "sky_pastel": spp.grid()[0],
                "near_white": nwo.scene()[0].reshape(64, 64, 3)}
    fixtures["shadow_bright"] = np.clip(fixtures["shadow"] * 20, 0, 1)
    fixtures = {k: x.astype(np.float32).astype(np.float64) for k, x in fixtures.items()}
    settings = (("historical", 1.1, 700., 1000.), ("current", 1.6, 1500., 1000.),
                ("ceiling_500", 1.6, 1500., 500.), ("ceiling_2000", 1.6, 1500., 2000.))
    flags = ("none", "ptw", "taper", "sky", "ptw,taper,sky")
    rows = []
    for setting, budget_factor, amp, peak in settings:
        for name, x in fixtures.items():
            h, w = x.shape[:2]
            for look in (1.25, 1.5):
                for fixes in flags:
                    folder = work / setting / name / f"{look}-{fixes.replace(',', '_')}"
                    folder.mkdir(parents=True, exist_ok=True)
                    np.ascontiguousarray(np.moveaxis(x.astype(np.float32), -1, 0)).tofile(folder / "input.f32")
                    command = [str(args.probe), str(w), str(h), str(folder / "input.f32"), str(folder),
                               str(look), fixes, "1", "--budget-factor", str(budget_factor),
                               "--amp-max", str(amp), "--display-peak", str(peak)]
                    subprocess.run(command, capture_output=True, text=True, check=True, timeout=120,
                                   creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0)
                    got = read_image(folder / "v4.f32", h, w, 3)
                    got_v3 = read_image(folder / "v3.f32", h, w, 3)
                    white = np.fromfile(folder / "white.f32", np.float32).astype(np.float64)
                    budget = float(np.fromfile(folder / "budget.f32", np.float32)[0])
                    y = x @ v3.weights()
                    a = min(amp-203., max(0., (budget-203.*y.mean()) / np.mean(y**5))) if np.mean(y**5)>0 else amp-203.
                    options = {"A":a,"W":203.,"N":amp,"P":peak}
                    base_v3 = v3.render(x,look=look,**options)
                    target = np.minimum(peak,y*(203.+a*y**4))
                    expected_white = ptw.scene_white(x)
                    native_white = (white[:3].copy(),float(white[3]),float(white[4]))
                    def reference(white_tuple):
                        xp, hh = x, np.ones_like(y)
                        if "ptw" in fixes:
                            xp, hh, _ = ptw.premap(x,target,white_tuple,nwo.ptw_k_for_look(look),v3.weights())
                        base = v3.render(xp,look=look,**options)
                        r = 1+(base["r_px"]-1)*hh
                        if "taper" in fixes and look>1.25:
                            rr = np.minimum(1+(v3.render(xp,look=1.25,**options)["r_px"]-1)*hh,r)
                            r = rr+(r-rr)*gated.smoothstep(2.,20.,base["T"])
                        if "sky" in fixes:
                            r = 1+(r-1)*(1-.6*v3.sky_pastel_weight(x))
                        hold = v3.hold(xp,r,base["skin_gate"],np.float64,1.2,True)
                        _, out = v3._allocate(base["T"],hold["z_held"],np.broadcast_to(r,base["y"].shape),peak,np.float64)
                        return np.where((base["y"]>0)[...,None],out,0), xp, hh
                    ref, xp, hh = reference(native_white)
                    ref_python, _, _ = reference(expected_white)
                    row = {"setting":setting,"fixture":name,"look":look,"fixes":fixes,"budget_factor":budget_factor,
                           "amp_max":amp,"peak":peak,"input_sha256":sha(folder/"input.f32"),"command":command,
                           "expected_budget":budget_factor*203.*float(y.mean()),"native_budget":budget,
                           "v3_abs_nits":delta(got_v3,base_v3["out_nits"]),"v4_abs_nits_native_white":delta(got,ref),
                           "v4_abs_nits_python_white":delta(got,ref_python),
                           "v4_pq_codes":delta(1023*L.pq_enc(got),1023*L.pq_enc(ref)),
                           "white_abs":delta(white[:5],np.r_[expected_white[0],expected_white[1:]]),
                           "white_candidates":float(white[5]),"white_native":white[:5].tolist(),
                           "finite":bool(np.isfinite(got).all()),"min_channel":float(got.min()),"max_channel":float(got.max())}
                    if fixes=="none": row["v4_none_equals_native_v3"] = bool(np.array_equal(got,got_v3))
                    if "ptw" in fixes:
                        pre = read_image(folder / "premap.f32",h,w,5)
                        row.update(premap_rgb_abs=delta(pre[...,:3],xp),handoff_abs=delta(pre[...,3],hh),
                                   sky_membership_abs=delta(pre[...,4],v3.sky_pastel_weight(x)))
                    rows.append(row)
            print(f"Measured {setting}/{name}",flush=True)
    temporal = subprocess.run([str(args.temporal_probe)],capture_output=True,text=True,check=True,timeout=120,
                              creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
    temporal_rows = [json.loads(l) for l in temporal.stdout.splitlines()]
    state = ptw.ShotWhite()
    for row in temporal_rows:
        if row["test"] == "white":
            raw = np.array(row["raw"])
            expected = state.update((raw[:3],raw[3],raw[4]),cut=row["cut"],flash=row["flash"])
            expected = np.r_[expected[0],expected[1:]]
            row.update(python_held=expected.tolist(),cpu_vs_python=delta(row["cpu"],expected),
                       device_vs_python=delta(row["device"],expected))
        elif row["test"] == "cut":
            row["expected_hist_bin_for_gray_times_64"] = min(63,int(row["gray"]*64))
            row["observed_hist_bins"]=[i for i,x in enumerate(row["diagnostic"][2:]) if x>0]
    hashes={}
    for tree in ("experiments/v4_formation", "experiments/v3_reference"):
        for p in (args.maths/tree).glob("*.py"):
            pinned=ROOT/"ext/maths"/tree/p.name
            hashes[str(p.relative_to(args.maths))]={"source_sha256":sha(p),"pinned_sha256":sha(pinned) if pinned.exists() else None}
    aggregates=[]
    for setting,*_ in settings:
        rs=[r for r in rows if r["setting"]==setting]
        aggregates.append({"setting":setting,"cases":len(rs),
            "v3_max_abs_nits":max(r["v3_abs_nits"]["max"] for r in rs),
            "v4_max_abs_nits_native_white":max(r["v4_abs_nits_native_white"]["max"] for r in rs),
            "v4_max_abs_nits_python_white":max(r["v4_abs_nits_python_white"]["max"] for r in rs),
            "v4_max_pq_codes":max(r["v4_pq_codes"]["max"] for r in rs),
            "none_equals_v3":all(r.get("v4_none_equals_native_v3",True) for r in rs),
            "finite_nonnegative_capped":all(r["finite"] and r["min_channel"]>=-1e-4 and r["max_channel"]<=r["peak"]+1e-3 for r in rs)})
    result={"scope":"non-skin current-source comparison; static fixtures and synthetic temporal/cut/projection probes; not video/encoded parity or performance",
            "native_revision":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "maths_revision":subprocess.check_output(["git","-C",str(args.maths),"rev-parse","HEAD"],text=True).strip(),
            "probe_sha256":sha(args.probe),"temporal_probe_sha256":sha(args.temporal_probe),"reference_files":hashes,
            "aggregate":aggregates,"static":rows,"temporal":temporal_rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"aggregate":aggregates,"temporal":temporal_rows},indent=2))


if __name__ == "__main__":
    main()
