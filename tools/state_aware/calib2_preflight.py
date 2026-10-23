import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import metrics as M
import observe as O
import render_ab as R
import stages as S

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "cmake-build-director/bin/Release"
M709 = np.array([[0.6274038959346990, 0.3292830383778837, 0.0433130656874172],
                [0.0690972893582321, 0.9195403950754588, 0.0113623155663091],
                [0.0163914388751503, 0.0880133078772258, 0.8955952532476239]])
WGT = np.array([0.2627002120112671, 0.6779980715188708, 0.0593017164698620])
DIRECTION = np.array([[WGT[0] * 1.6563756669430039, WGT[1] * -0.6417868385693778, 0],
                      [WGT[0] * 0.2510778818824844, WGT[1] * 0.2510778818824844,
                       WGT[2] * -3.982827927742535]])
CASES = [
    ("sv14", "spider-man_across_the_spider-verse", "Spiderverse", 12.88),
    ("hg14", "the_hunger_games_sunrise_on_the_reaping", "Trailer", 17.27),
    ("sv155", "spider-man_across_the_spider-verse", "Spiderverse", 77.75),
    ("noc155", "nocturne", "NOCTURNE", 9.05),
    ("skin14", "civil_war", "TLR-1", 12.8),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def choose(inventory, title, part):
    matched = [s for s in inventory["sources"] if s["title"] == title and s["role"] == "sdr"
               and part in Path(s["path"]).name]
    if len(matched) != 1:
        raise ValueError(f"Ambiguous source {title}/{part}: {len(matched)}")
    return matched[0]


def angles(a, b):
    return np.degrees(np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
                                (a * b).sum(-1)))


def chromatic_vector(nits):
    y = nits @ WGT
    z = nits / np.maximum(y[..., None], 1e-20) - 1
    return z @ DIRECTION.T, y


def summarize(values):
    return {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)), "max": float(np.max(values))} if values.size else None


def score(source, baseline, candidate):
    sp, sy = chromatic_vector(source * 203.0)
    bp, by = chromatic_vector(baseline)
    cp, cy = chromatic_vector(candidate)
    sn, bn, cn = (np.linalg.norm(p, axis=-1) for p in (sp, bp, cp))
    population = (sy > 1.0) & (by > 1.0) & (sn >= 0.01) & (bn >= 0.01)
    lost = population & ((cy <= 1.0) | (cn < 0.005))
    kept = population & ~lost
    change = np.abs(angles(bp, cp))
    source_error = np.abs(angles(sp, cp))
    source_error_base = np.abs(angles(sp, bp))
    uv_base = M.uv(baseline) - M.D65_UV
    uv_new = M.uv(candidate) - M.D65_UV
    uv_delta = np.abs(angles(uv_base, uv_new))
    uvn, uvb = np.linalg.norm(uv_new, axis=-1), np.linalg.norm(uv_base, axis=-1)
    uv_mask = kept & (uvb >= 0.005)
    lit = cy > 0.05
    p3 = candidate @ O.TO_P3.T
    tolerance = -1e-3 * cy[..., None]
    budget = float(cy.mean() / sy.mean()) if sy.mean() > 1e-12 else None
    return {
        "pixels": int(cy.size), "apl_ratio": budget,
        "outside_p3": float(((p3 < tolerance).any(-1) & lit).mean()),
        "outside_2020": float(((candidate < tolerance).any(-1) & lit).mean()),
        "nonfinite_components": int((~np.isfinite(candidate)).sum()),
        "negative_components": int((candidate < -1e-5).sum()),
        "max_channel_nits": float(candidate.max()), "min_channel_nits": float(candidate.min()),
        "fixed_chromatic_population": int(population.sum()), "excluded_pixels": int((~population).sum()),
        "lost_chromatic_pixels": int(lost.sum()),
        "new_chromatic_pixels": int(((sn < 0.01) & (cn >= 0.01) & (cy > 1.0)).sum()),
        "weighted_direction_change_degrees": summarize(change[kept]),
        "source_direction_error_degrees": summarize(source_error[kept]),
        "baseline_source_direction_error_degrees": summarize(source_error_base[kept]),
        "ordinary_direction_change_degrees": summarize(change[kept & (sn < 1.0)]),
        "tail_direction_change_degrees": summarize(change[kept & (sn >= 1.0)]),
        "cie_uv_hue_change_degrees": summarize(uv_delta[uv_mask]),
        "cie_uv_chroma_ratio": summarize(uvn[uv_mask] / uvb[uv_mask]),
        "direction_changed_gt_15deg_pixels": int((kept & (change > 15)).sum()),
        "direction_changed_gt_45deg_pixels": int((kept & (change > 45)).sum()),
    }


def render_float(chain, source, look, directory):
    h, w, _ = source.shape
    input_path = directory / "source.f32"
    output_path = directory / f"out_{look}.f32"
    source.transpose(2, 0, 1).astype("<f4").tofile(input_path)
    command = [str(chain), "--input", str(input_path), "--width", str(w), "--height", str(h),
               "--order", "D>J>F", "--deband-floor", "4", "--gain", "1.6", "--look", str(look),
               "--output", str(output_path)]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    raw = output_path.read_bytes()
    if len(raw) != h * w * 3 * 4:
        raise RuntimeError(f"Native float output has incorrect length: {output_path}")
    image = np.frombuffer(raw, "<f4").reshape(3, h, w).transpose(1, 2, 0).astype(np.float64)
    return image, {"sha256": sha(raw), "command": command, "stdout": completed.stdout}


def default_identity(raw, height):
    old = BIN / "state_aware_stream_calib1.exe"
    new = BIN / "state_aware_stream.exe"
    outputs = []
    for executable in (old, new):
        completed = subprocess.run([str(executable), str(R.WIDTH), str(height), "D>J>F", "1.6", "4"],
                                   input=raw, check=True, capture_output=True)
        if len(completed.stdout) != len(raw):
            raise RuntimeError("Identity test did not return one complete frame")
        outputs.append(completed.stdout)
    if outputs[0] != outputs[1]:
        raise RuntimeError("Default stream output changed")
    return {"bytes": len(raw), "equal": True, "sha256": sha(outputs[0]),
            "old_exe_sha256": sha(old.read_bytes()), "new_exe_sha256": sha(new.read_bytes())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("G:/state-aware/director/calib2-evidence"))
    parser.add_argument("--case", action="append")
    parser.add_argument("--offsets", type=float, nargs="+", default=[0.0, 2.0, 5.0])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    R.FFMPEG = str(ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe")
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    report = {"reference": "native float32 BT2020 nits, scored as float64 before PQ/video encode",
              "looks": [1.25, 1.4, 1.55], "frames": [], "defaults": []}
    for name, title, part, start in CASES:
        if args.case and name not in args.case:
            continue
        source = choose(inventory, title, part)
        for offset in args.offsets:
            command, height = R.decode_command(source, start + offset, 0, frames=1)
            raw = subprocess.run(command, check=True, capture_output=True).stdout
            if len(raw) != R.WIDTH * height * 6:
                raise RuntimeError("Source decode did not return exactly one frame")
            g, b, r = np.frombuffer(raw, "<u2").reshape(3, height, R.WIDTH).astype(np.float64)
            encoded = np.stack([r, g, b], -1) / S.SWSCALE_FULL_SCALE
            linear = np.clip((np.clip(encoded, 0, 1) ** 2.4) @ M709.T, 0, 1)
            if offset == args.offsets[0]:
                report["defaults"].append({"case": name, **default_identity(raw, height)})
            with tempfile.TemporaryDirectory(prefix="calib2-preflight-") as temp:
                directory = Path(temp)
                baseline, base_info = render_float(BIN / "state_aware_chain.exe", linear, 1.25, directory)
                frame = {"case": name, "source": source, "start": start + offset,
                         "source_raw_sha256": sha(raw), "native_baseline": base_info, "measurements": {}}
                for look in report["looks"]:
                    candidate, info = (baseline, base_info) if look == 1.25 else render_float(
                        BIN / "state_aware_chain.exe", linear, look, directory)
                    frame["measurements"][str(look)] = {"native": info, **score(linear, baseline, candidate)}
                report["frames"].append(frame)
            (args.output / "preflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"case": name, "start": start + offset, "looks": {
                k: {field: value[field] for field in ("apl_ratio", "outside_p3", "outside_2020",
                    "max_channel_nits", "weighted_direction_change_degrees", "cie_uv_hue_change_degrees")}
                for k, value in frame["measurements"].items()}}), flush=True)


if __name__ == "__main__":
    main()
