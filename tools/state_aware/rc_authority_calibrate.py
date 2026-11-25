import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C


def save_fields(path, prefix, reference_prefix, records, width, height):
    captures = C.captures(prefix.with_suffix(".stages"), width, height)
    reference = C.captures(reference_prefix.with_suffix(".stages"), width, height)
    amplitudes = {r["pts"]: float(np.float32(r["amplitude"])) for r in records}
    fields = np.lib.format.open_memmap(path, mode="w+", dtype="<f8", shape=(len(captures), height, width))
    for index, (sample, baseline) in enumerate(zip(captures, reference)):
        if sample["pts"] != baseline["pts"] or not np.array_equal(sample["images"][0], baseline["images"][0]):
            raise ValueError("authority source or sample timeline changed")
        y = np.einsum("c,cyx->yx", C.W, sample["images"][1], dtype=np.float64)
        fields[index] = amplitudes[sample["pts"]] * y**5
    fields.flush()


def local_response(work, rows, amount):
    selected = [r for r in rows if r["amount"] == amount and "fields" in r]
    fields = {(r["amplitude_multiplier"], r["detail_target"], r["name"]): np.load(work / r["fields"], mmap_mode="r") for r in selected}
    baseline = fields[1, 1.6, "envelope"]
    replay = fields[1, 1.6, "analytic_replay"]
    reports = []
    for index in range(len(baseline)):
        base = baseline[index]
        vn = (fields[1.002, 1.6, "envelope"][index] - fields[.998, 1.6, "envelope"][index]) / .004
        vn_coarse = (fields[1.004, 1.6, "envelope"][index] - fields[.996, 1.6, "envelope"][index]) / .008
        vj = (base - fields[1, 1.58, "envelope"][index]) / .02
        vj_coarse = (base - fields[1, 1.56, "envelope"][index]) / .04
        nn = float(np.mean(vn * vn))
        perpendicular = vj - vn * float(np.mean(vn * vj)) / nn if nn else vj
        reports.append({"sample": index, "replay_max_error_nits": float(np.max(np.abs(base - replay[index]))),
                        "N_multiplier_response_rms": float(np.sqrt(nn)), "J_response_rms": float(np.sqrt(np.mean(vj * vj))),
                        "J_perpendicular_rms": float(np.sqrt(np.mean(perpendicular * perpendicular))),
                        "N_refinement_difference_rms": float(np.sqrt(np.mean((vn - vn_coarse)**2))),
                        "J_refinement_difference_rms": float(np.sqrt(np.mean((vj - vj_coarse)**2)))})
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--amounts", default=".25,.5")
    args = parser.parse_args()
    amounts = [float(value) for value in args.amounts.split(",")]
    if not amounts or len(amounts) != len(set(amounts)) or any(value not in (.25, .5) for value in amounts):
        raise ValueError("authority calibration amounts must be unique values from .25,.5")
    root = C.ROOT / "cmake-build-director/rc-v1/phase2"
    manifest = json.loads((root / "manifest.json").read_text())
    source = next(s for s in manifest["sources"] if s["name"] == args.source)
    observed = C.rows(root / args.source / "analysis")
    flags = np.loadtxt(root / args.source / "flags.txt", dtype=int, ndmin=2).tolist()
    if len(flags) != len(observed):
        raise ValueError("authority timeline coverage mismatch")
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("use a fresh authority evidence directory")
    if shutil.disk_usage(work).free < 3 * 1024**3:
        raise RuntimeError("insufficient authority capture headroom")
    decoder = C.ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe"
    recipe = {"schema": "rc-authority-envelope/2", "scope": "calibration only; not teacher labels or learned benefit",
              "source": source, "renderer_sha256": C.sha(C.BIN / "state_aware_gpu.exe"), "decoder_sha256": C.sha(decoder),
              "checker_sha256": C.sha(__file__), "measurement_helper_sha256": C.sha(C.__file__),
              "delivery": "rc-lossless-left/1; explicit-left normative decoder", "amounts": amounts,
              "amplitude_multipliers": [.996, .998, 1, 1.002, 1.004], "detail_targets": [1.56, 1.58, 1.6], "ceiling": 1000,
              "reference": "N1500 J1.6 H1000, chroma1.25 PTWon.25 protectionsOn; fixed native skin policy",
              "stage_sampling": "every sixth frame from state origin; field and colour/detail diagnostics are pre-encoding-guard",
              "timing": "quota-limited pipeline diagnostic, not end-to-end cost qualification",
              "selection": "report analytic, best fixed-J and joint grid residuals only; no teacher or head selected"}
    recipe["field_precision"] = "FP32 post-J capture, FP64 BT.2020 luminance and fifth power; amplitude restored to FP32 from ten-significant-digit log"
    recipe["sensitivity"] = "uniform fixed pixel support; N derivative per amplitude multiplier, inward J derivative per g unit; two finite step sizes, no global optimum claim"
    recipe["analysis_sha256"] = C.sha(root / args.source / "analysis.jsonl")
    recipe["flags_sha256"] = C.sha(root / args.source / "flags.txt")
    width = source["width"]
    height = round(source["crop"][1] * width / source["crop"][0] / 2) * 2
    (work / "protocol.json").write_text(json.dumps(recipe, indent=2) + "\n")
    reference_prefix = work / "reference"
    C.plan(reference_prefix.with_suffix(".plan"), source, observed, flags, [[1, 1]] * len(observed))
    reference, native = C.render(source, reference_prefix, reference_prefix.with_suffix(".plan"), 6, True)
    recipe["reference_plan_sha256"] = C.sha(reference_prefix.with_suffix(".plan"))
    recipe["reference_capture_sha256"] = C.sha(reference_prefix.with_suffix(".stages"))
    recipe["reference_native"] = native
    rows = []
    cases = [{"amount": 1, "amplitude_multiplier": None, "detail_target": 1.6, "name": "reference_replay"}]
    cases += [{"amount": amount, "amplitude_multiplier": multiplier, "detail_target": detail, "name": "envelope"}
              for amount in recipe["amounts"] for multiplier in recipe["amplitude_multipliers"] for detail in recipe["detail_targets"]]
    cases += [{"amount": amount, "amplitude_multiplier": 1, "detail_target": 1.6, "name": "analytic_replay"} for amount in recipe["amounts"]]
    for index, case in enumerate(cases):
        prefix = work / f"case-{index:02}"
        if case["amplitude_multiplier"] is None:
            controls = [[1, 1]] * len(reference)
        else:
            controls = [[min(1, case["amplitude_multiplier"] * case["amount"] * r["amplitude"] / 1297),
                         min(1, (case["detail_target"] - 1) / .6)] for r in reference]
        C.plan(prefix.with_suffix(".plan"), source, observed, flags, controls, amount=case["amount"])
        output, metrics = C.render(source, prefix, prefix.with_suffix(".plan"), 6, True)
        if [r["pts"] for r in output] != [r["pts"] for r in reference]:
            raise ValueError("authority native timeline mismatch")
        measured = C.measure(source, prefix, output, reference_prefix, reference, case["amount"], 0, decoder)
        result = {**case, "native": metrics, **measured,
                  "sampled_mean_field_mae_nits": float(np.mean([r["field_error_mean_nits"] for r in measured["samples"]])),
                  "sampled_max_field_error_nits": max(r["field_error_max_nits"] for r in measured["samples"]),
                  "mean_encoding_guard_loss_nits": float(np.mean([r["encoding_mean_loss_nits"] for r in output])),
                  "plan_sha256": C.sha(prefix.with_suffix(".plan")), "encoded_sha256": C.sha(prefix.with_suffix(".mkv"))}
        result["caps_hold"] = (result["decoded_frames"] == len(reference) and result["decoded_max_channel"] <= 1000 and result["decoded_max_y"] <= 1000)
        if case["amount"] != 1 and (case["amplitude_multiplier"] == 1 or case["detail_target"] == 1.6):
            field_path = prefix.with_suffix(".fields.npy")
            save_fields(field_path, prefix, reference_prefix, output, width, height)
            result["fields"] = field_path.name
        rows.append(result)
        (work / "results.json").write_text(json.dumps({"protocol": recipe, "rows": rows}, indent=2, allow_nan=False) + "\n")
        print(json.dumps({key: result[key] for key in ("amount", "amplitude_multiplier", "detail_target", "sampled_mean_field_mae_nits",
                                                     "sampled_max_field_error_nits", "mean_encoding_guard_loss_nits", "caps_hold")}), flush=True)
        prefix.with_suffix(".stages").unlink()
        if not result["caps_hold"]:
            raise AssertionError("authority candidate violates encoded ceiling; no selection")
    summaries = []
    for amount in recipe["amounts"]:
        subset = [r for r in rows if r["amount"] == amount]
        fixed = [r for r in subset if r["detail_target"] == 1.6]
        analytic = next(r for r in fixed if r["amplitude_multiplier"] == 1)
        summaries.append({"amount": amount, "analytic_field_mae_nits": analytic["sampled_mean_field_mae_nits"],
                          "fixed_J_grid_min_field_mae_nits": min(r["sampled_mean_field_mae_nits"] for r in fixed),
                          "joint_grid_min_field_mae_nits": min(r["sampled_mean_field_mae_nits"] for r in subset),
                          "local_response": local_response(work, rows, amount)})
    (work / "summary.json").write_text(json.dumps({"scope": recipe["scope"], "rows": summaries}, indent=2) + "\n")
    reference_prefix.with_suffix(".stages").unlink()
    print(json.dumps(summaries), flush=True)
    for row in rows:
        if "fields" in row:
            (work / row["fields"]).unlink()


if __name__ == "__main__":
    main()
