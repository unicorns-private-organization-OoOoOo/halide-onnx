"""Native v4 formation parity (#24 shadow taper, #25 ptw_look, #28 sky/pastel) against the pinned ext/maths references.

python -B v4_parity.py --probe v4_probe.exe --work DIR [--frames f1.f32:W:H ...] [--output parity.json]"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "ext/maths/experiments/v4_formation"
sys.path.insert(0, str(V4))
import gated  # noqa: E402
import near_white_options as nwo  # noqa: E402
import shadow_lift  # noqa: E402
import shadow_taper  # noqa: E402
import sky_pastel_protect as spp  # noqa: E402

v3ref = gated.v3ref
ptw = v3ref._load_path_to_white()
W, P, AMP_MAX = 203.0, 1000.0, 700.0
LOOKS = (1.25, 1.5)
CONFIGS = ("none", "ptw", "taper", "sky", "ptw,taper,sky")


def fixtures():
    shadow = shadow_lift.grid()
    sky, _ = spp.grid()
    nw, _ = nwo.scene()
    return {"shadow": shadow, "shadow_bright": np.clip(shadow * 20.0, 0, 1), "sky_pastel": sky,
            "near_white": nw.reshape(64, 64, 3)}


def write_planar(path, x):
    np.ascontiguousarray(np.moveaxis(x.astype(np.float32), -1, 0)).tofile(path)


def read_planar(path, h, w, c):
    return np.moveaxis(np.fromfile(path, np.float32).reshape(c, h, w), 0, -1).astype(np.float64)


def probe(exe, x, work, look, config, iterations=1):
    work.mkdir(parents=True, exist_ok=True)
    h, w = x.shape[:2]
    write_planar(work / "input.f32", x)
    out = subprocess.run([str(exe), str(w), str(h), str(work / "input.f32"), str(work), str(look), config,
                          str(iterations)], capture_output=True, text=True, check=True).stdout
    ms = dict(kv.split("=") for kv in out.split())
    res = {"v3": read_planar(work / "v3.f32", h, w, 3), "v4": read_planar(work / "v4.f32", h, w, 3),
           "white": np.fromfile(work / "white.f32", np.float32).astype(np.float64),
           "budget": float(np.fromfile(work / "budget.f32", np.float32)[0]), "ms": {k: float(v) for k, v in ms.items()}}
    if "ptw" in config:
        res["premap"] = read_planar(work / "premap.f32", h, w, 5)
    return res


def amplitude(x, limit):
    y = x @ v3ref.weights()
    m1, m5 = y.mean(), (y ** 5).mean()
    return min(AMP_MAX - W, max(0.0, (limit - W * m1) / m5)) if m5 > 0 else AMP_MAX - W


def target(x, A):
    y = x @ v3ref.weights()
    return np.minimum(P, y * (W + A * y ** 4))


def ref_taper(x, look, A):
    if look <= shadow_taper.LOOK_REF:
        return v3ref.render(x, look=look, A=A)
    return gated.render_with_request(x, look, shadow_taper.taper_fn(), A=A)


def ref_sky(x, look, A):
    return gated.render_with_request(
        x, look, lambda b, xx: 1.0 + (b["r_px"] - 1.0) * (1.0 - spp.ALPHA * spp.protect_weight(b, xx)), A=A)


def ref_ptw(x, look, A, white):
    return v3ref.render(x, look=look, A=A, path_to_white=True, ptw_white=white, ptw_k=nwo.ptw_k_for_look(look))


def ref_combined(x, look, A, white):
    k = nwo.ptw_k_for_look(look)
    xp, hh, _ = ptw.premap(x, target(x, A), white, k, v3ref.weights())
    base = v3ref.render(xp, look=look, A=A)
    r1 = 1.0 + (base["r_px"] - 1.0) * hh
    r = r1
    if look > shadow_taper.LOOK_REF:
        rr = np.minimum(1.0 + (v3ref.render(xp, look=shadow_taper.LOOK_REF, A=A)["r_px"] - 1.0) * hh, r1)
        r = rr + (r1 - rr) * gated.smoothstep(shadow_taper.T_LO, shadow_taper.T_HI, base["T"])
    r = 1.0 + (r - 1.0) * (1.0 - spp.ALPHA * v3ref.sky_pastel_weight(x))
    hd = v3ref.hold(xp, r, base["skin_gate"], np.float64, 1.2, True)
    _, out = v3ref._allocate(base["T"], hd["z_held"], np.broadcast_to(r, np.shape(base["y"])), P, np.float64)
    return {"out_nits": np.where((base["y"] > 0)[..., None], out, 0.0), "xp": xp, "hh": hh}


def diff(a, b):
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).ravel()
    return {"max": float(d.max()), "p99": float(np.quantile(d, 0.99)), "mean": float(d.mean())}


def white_tuple(v):
    return (v[:3].copy(), float(v[3]), float(v[4]))


def uv_of_lms(lms):
    return ptw.uv(ptw.M16i @ lms)


def white_parity(x, native):
    lms, c, yw = ptw.scene_white(x)
    XYZ, Y, C = ptw.white_luma(x)
    thr = ptw.white_threshold(Y)
    m = ptw.white_candidates(Y, C, thr)
    m_native_thr = ptw.white_candidates(Y, C, float(native[7]))
    kept = int(ptw.white_trim(XYZ[m], Y[m], C[m])[2].sum()) if m.sum() >= 50 else 0
    return {"uv_delta": float(np.linalg.norm(uv_of_lms(native[:3]) - uv_of_lms(lms))),
            "c_ref": c, "c_native": float(native[3]), "c_delta": float(abs(native[3] - c)),
            "D_delta": float(ptw.D_MAX * abs(native[3] - c)), "Ywhite_ref": yw, "Ywhite_native": float(native[4]),
            "stepA_p95_ref": thr, "stepA_p95_native": float(native[7]),
            "stepA_hist_ref": ptw.white_threshold_hist(Y), "stepA_hist_native": float(native[13]),
            "stepB_candidates_ref": int(m.sum()), "stepB_candidates_native": int(native[5]),
            "stepB_mask_mismatch_from_threshold": int((m != m_native_thr).sum()),
            "stepC_kept_ref": kept, "stepC_kept_native": int(native[6]),
            "threshold_bin_pixels": int(native[12])}


def run_fixture(exe, name, x, work):
    rows = []
    for look in LOOKS:
        for config in CONFIGS:
            res = probe(exe, x, work / name / f"{look}_{config.replace(',', '+')}", look, config)
            A = amplitude(x, res["budget"])
            row = {"fixture": name, "look": look, "config": config, "A": A}
            row["v3_native_vs_ref"] = diff(res["v3"], v3ref.render(x, look=look, A=A)["out_nits"])
            nw = white_tuple(res["white"])
            if config == "none":
                row["v4_none_equals_v3_bits"] = bool(np.array_equal(res["v4"], res["v3"]))
            elif config == "taper":
                row["v4_vs_ref"] = diff(res["v4"], ref_taper(x, look, A)["out_nits"])
                row["changed_vs_v3_native"] = float(np.mean(np.any(res["v4"] != res["v3"], -1)))
            elif config == "sky":
                row["v4_vs_ref"] = diff(res["v4"], ref_sky(x, look, A)["out_nits"])
                row["changed_vs_v3_native"] = float(np.mean(np.any(res["v4"] != res["v3"], -1)))
            elif config == "ptw":
                xp, hh, diag = ptw.premap(x, target(x, A), nw, nwo.ptw_k_for_look(look), v3ref.weights())
                row["premap_x_vs_ref"] = diff(res["premap"][..., :3], xp)
                row["hh_vs_ref"] = diff(res["premap"][..., 3], hh)
                row["v4_vs_ref_native_white"] = diff(res["v4"], ref_ptw(x, look, A, nw)["out_nits"])
                row["v4_vs_ref_python_white"] = diff(res["v4"], ref_ptw(x, look, A, None)["out_nits"])
                row["scene_white"] = white_parity(x, res["white"])
            else:
                ref = ref_combined(x, look, A, nw)
                row["v4_vs_ref_native_white"] = diff(res["v4"], ref["out_nits"])
                row["hh_vs_ref"] = diff(res["premap"][..., 3], ref["hh"])
                row["sky_p_vs_ref"] = diff(res["premap"][..., 4], v3ref.sky_pastel_weight(x))
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--frames", nargs="*", default=[])
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    work = Path(args.work)
    rev = subprocess.run(["git", "-C", str(ROOT / "ext/maths"), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    rows = [{"maths_rev": rev}]
    print(json.dumps(rows[0]), flush=True)
    for name, x in fixtures().items():
        rows += run_fixture(args.probe, name, x, work)
    for spec in args.frames:
        path, w, h = spec.rsplit(":", 2)
        x = read_planar(path, int(h), int(w), 3)
        res = probe(args.probe, x, work / Path(path).stem, 1.5, "ptw,taper,sky", 30)
        row = {"frame": path, "scene_white": white_parity(x, res["white"]), "ms": res["ms"]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.output:
        Path(args.output).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
