import argparse
import json
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_preservation as P
from rc_preservation_panel import decode_one


def summarize_comparison(comparisons, width, height):
    patches = []
    for row, comparison in comparisons:
        for name, patch in comparison["patches"].items():
            x, y = map(int, name.split("_"))
            patches.append({"pts": row["pts"], "patch": name, **patch,
                            "signed_contrast_loss_pq": patch["reference_contrast_pq"]-patch["candidate_contrast_pq"],
                            "source_highlight_pixels": row["patch_source_highlight_pixels"][name],
                            "tile_pixels": min(64, width-x)*min(64, height-y)})
    highlighted = [p for p in patches if p["source_highlight_pixels"]]
    flat = [p for p in patches if p["reference_contrast_pq"] == 0]
    flat_added = dict(max(flat, key=lambda p: p["candidate_contrast_pq"])) if flat else None
    if flat_added is not None:
        flat_added["contrast_ratio_undefined_reason"] = "zero_reference_contrast"
    return {"sample_mean_Y_mae_nits": float(np.mean([c["Y_error_nits"]["all"]["mae"] for _, c in comparisons])),
            "max_Y_absolute_error_nits": max(c["Y_error_nits"]["all"]["abs_max"] for _, c in comparisons),
            "max_frame_Y_abs_p99_nits": max(c["Y_error_nits"]["all"]["abs_p99"] for _, c in comparisons),
            "max_RGB_absolute_error_nits": max(c["rgb_error_nits"]["abs_max"] for _, c in comparisons),
            "max_structure_residual_error_rms_pq": max(c["structure"]["all"]["residual_error_pq"]["rms"] for _, c in comparisons),
            "largest_patch_contrast_loss": max(patches, key=lambda p: p["signed_contrast_loss_pq"]),
            "largest_highlight_containing_tile_contrast_loss": max(highlighted, key=lambda p: p["signed_contrast_loss_pq"]) if highlighted else None,
            "highlight_tile_scope": "contrast over the entire fixed tile, not exclusively its source-highlight pixels",
            "contrast_loss_sign": "reference minus candidate; negative values mean added contrast, not negative damage",
            "zero_reference_contrast_patch_count": len(flat), "largest_flat_reference_added_contrast": flat_added,
            "max_candidate_lost_chromatic_support_fraction": max((c["colour"]["candidate"]["lost_fraction"] for _, c in comparisons
                                                                      if c["colour"]["source_support_pixels"]), default=None),
            "max_baseline_lost_chromatic_support_fraction": max((c["colour"]["baseline"]["lost_fraction"] for _, c in comparisons
                                                                     if c["colour"]["source_support_pixels"]), default=None),
            "max_hue_error_degrees": max((c["colour"]["hue_error_degrees"]["abs_max"] for _, c in comparisons
                                            if c["colour"]["hue_error_degrees"]["count"]), default=None),
            "per_sample": [{"pts": r["pts"], "rgb_error_nits": c["rgb_error_nits"], "Y_error_nits": c["Y_error_nits"],
                            "colour": c["colour"], "structure_all": c["structure"]["all"]} for r, c in comparisons]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("preserve existing panel review output")
    root = C.ROOT / "cmake-build-director/rc-v1/phase2"
    panel = root / "preservation-panel"
    decoder = C.ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe"
    cases = {"face": ["measure-face", "measure-face-tail"],
             "pattern-fixed": ["measure-pattern-fixed", "measure-pattern-fixed-tail"],
             "typical": ["measure-typical", "measure-typical-tail"],
             "worst": ["measure-worst", "measure-worst-recovered"],
             **{name: [f"measure-{name}"] for name in ("pattern-reference", "pattern-source")}}
    report = {"schema": "rc-preservation-panel-report/1", "panel_sha256": C.sha(panel / "manifest.json"),
              "reporter_sha256": C.sha(__file__), "metrics_sha256": C.sha(P.__file__),
              "reconstruction_helper_sha256": C.sha(C.__file__),
              "reconstruction_decode_helper_sha256": C.sha(Path(__file__).with_name("rc_temporal_response.py")),
              "reconstruction_panel_module_sha256": C.sha(Path(__file__).with_name("rc_preservation_panel.py")),
              "stage_summary_additive": False,
              "temporal_scope": {"motion_compensated": False, "natural_motion_qualified": False,
                                 "coverage": "declared sampled intervals only; residual changes are not automatically flicker"},
              "cap_nits": 1000, "cap_stage": "guarded decoded delivery", "cap_scope": "18 declared case-sample measurements",
              "quality_status": "unresolved_limits",
              "scope": "complete declared sampled panel, not full-clip preservation or quality approval",
              "aggregation": "equal-weight sampled-frame averages plus worst individual pixels/patches; not duration-weighted whole clips",
              "rows": []}
    for case, directories in cases.items():
        records, sources = [], []
        protocol = None
        for directory in directories:
            path = panel / directory / "results.json"
            document = json.loads(path.read_text())
            current = document["protocol"]
            if current["case"] != case:
                raise ValueError("receipt belongs to another case")
            excluded = {"checker_sha256", "capture_indices", "expected_video_frames"}
            if protocol is not None and {k: v for k, v in current.items() if k not in excluded} != {k: v for k, v in protocol.items() if k not in excluded}:
                raise ValueError("split panel input or measurement identity mismatch")
            protocol = current
            if current["metrics_sha256"] != C.sha(P.__file__) or current["panel_sha256"] != report["panel_sha256"]:
                raise ValueError("panel metric implementation or manifest changed")
            sources.append({"path": str(path), "sha256": C.sha(path), "checker_sha256": current["checker_sha256"]})
            for summary in document["rows"]:
                frame_path = Path(summary["path"])
                if C.sha(frame_path) != summary["result_sha256"]:
                    raise ValueError("panel frame result changed")
                row = json.loads(frame_path.read_text())
                if row["pts"] != summary["pts"] or not row["matches_retained_native_p010"]:
                    raise ValueError("panel frame identity is incomplete")
                if not all(np.isfinite(row[key]) and 0 <= row[key] <= report["cap_nits"] for key in ("decoded_max_channel", "decoded_max_y")):
                    raise ValueError("sample violates declared decoded cap")
                for mode in ("plain", "guarded"):
                    encoded = frame_path.parent / f"{mode}.mkv"
                    receipt = row[f"{mode}_encoding"]
                    identity = receipt["sample_identity"]
                    if C.sha(encoded) != receipt["encoded_sha256"] or not identity["samples_equal"] or identity["native_sha256"] != identity["decoded_sha256"]:
                        raise ValueError("panel coded sample identity changed")
                records.append((row, frame_path.parent))
        records.sort(key=lambda item: item[0]["pts"])
        expected_samples = [0, 4, 8] if case == "typical" else [0, 1, 2]
        if [row["capture_index"] for row, _ in records] != expected_samples:
            raise ValueError("missing or overlapping declared sample coverage")
        expected_frames = [0, 24, 48] if case == "typical" else ([0, 1, 2] if case == "worst" else [0, 6, 12])
        if [r["expected_video_frame"] for r, _ in records] != expected_frames:
            raise ValueError("unexpected retained video frame coverage")
        if case == "worst" and [r["pts"] for r, _ in records] != [107024, 107065, 107107]:
            raise ValueError("worst-loss triplet does not match declared source timestamps")
        if len({row["pts"] for row, _ in records}) != 3:
            raise ValueError("duplicate panel timestamps")
        width, height = protocol["width"], protocol["height"]
        rows = [row for row, _ in records]
        summary = {"case": case, "source": protocol["source"], "amount": protocol["amount"],
                   "fragments": sources, "sample_pts": [row["pts"] for row in rows], "sample_count": len(rows),
                   "all_native_samples_equal": True, "decoded_max_channel_nits": max(row["decoded_max_channel"] for row in rows),
                   "decoded_max_Y_nits": max(row["decoded_max_y"] for row in rows),
                   "sample_mean_guard_Y_loss_nits": float(np.mean([-row["stages"]["guard"]["Y_error_nits"]["all"]["mean"] for row in rows])),
                   "sample_mean_expansion_mae_nits": float(np.mean([row["expansion_error_nits"]["mae"] for row in rows])),
                   "sample_max_expansion_error_nits": max(row["expansion_error_nits"]["abs_max"] for row in rows),
                   "stages": {stage: summarize_comparison([(row, row["stages"][stage]) for row in rows], width, height) for stage in rows[0]["stages"]},
                   "source_relative_diagnostic_only": True,
                   "source_relative": {stage: summarize_comparison([(row, row["source_relative_diagnostics"][stage]) for row in rows], width, height)
                                       for stage in rows[0]["source_relative_diagnostics"]},
                   "matched_policy": {}}
        if summary["decoded_max_channel_nits"] > 1000 or summary["decoded_max_Y_nits"] > 1000:
            raise ValueError("panel hard cap failure")
        for baseline in rows[0]["matched_policy_diagnostics"]:
            compared = [row["matched_policy_diagnostics"][baseline] for row in rows]
            summary["matched_policy"][baseline] = {
                **{stage: summarize_comparison([(row, row["matched_policy_diagnostics"][baseline][stage]) for row in rows], width, height)
                   for stage in ("native_pre_guard", "delivered")},
                "max_uncompensated_sampled_step_pq": max((r["uncompensated_temporal_pq"]["step"]["abs_max"] for r in compared
                                                           if r["uncompensated_temporal_pq"]["step"] is not None), default=None)}
        if len(directories) > 1:
            if (protocol["helper_sha256"] != report["reconstruction_helper_sha256"] or
                    protocol["decode_helper_sha256"] != report["reconstruction_decode_helper_sha256"]):
                raise ValueError("split temporal reconstruction helper changed")
            capture = {"face": root / "analytic-compare-face_fixture/reference_moments-0.25.stages",
                       "typical": root / "minecraft/reference.stages",
                       "worst": panel / "capture-worst/reference.stages",
                       "pattern-fixed": panel / "capture-pattern/fixed_J156.stages"}[case]
            if C.sha(capture) != protocol["capture_sha256"] or C.sha(decoder) != protocol["decoder_sha256"]:
                raise ValueError("split temporal source/decoder identity changed")
            libraries = {p.name: C.sha(p) for p in sorted(decoder.parent.glob("*.dll"))}
            if libraries != protocol["decoder_libraries"]:
                raise ValueError("split temporal decoder libraries changed")
            width, height = protocol["width"], protocol["height"]
            images = C.captures(capture, width, height)
            observations_path = capture.with_suffix(".jsonl")
            if C.sha(observations_path) != protocol["observations_sha256"]:
                raise ValueError("split temporal observation identity changed")
            observations = {r["pts"]: r for r in [json.loads(line) for line in observations_path.read_text().splitlines()]}
            temporal, previous, previous_pts = [], None, None
            policy_temporal, previous_policy = {}, {}
            for row, directory in records:
                index, pts = row["capture_index"], row["pts"]
                if int(images[index]["pts"]) != pts:
                    raise ValueError("split temporal sample alignment changed")
                delivered = decode_one(directory / "guarded.mkv", width, height, decoder)
                residual = P.pq(P.luminance(delivered))-P.pq(P.luminance(images[index]["images"][2]))
                tb = observations[pts]["time_base"]
                dt = (pts-previous_pts)*tb[0]/tb[1] if previous_pts is not None else None
                cut = any(r["cut"] for t, r in observations.items() if previous_pts is not None and previous_pts < t <= pts)
                temporal.append({"pts": pts, "previous_pts": previous_pts, "dt_seconds": dt, **P.temporal(residual, previous, dt, cut=cut)})
                for baseline, evidence in row["matched_policy_diagnostics"].items():
                    baseline_case = {"reference_moments": "pattern-reference", "source_moments": "pattern-source"}[baseline]
                    base_frame = panel / f"measure-{baseline_case}" / f"frame-{row['expected_video_frame']:04}"
                    base_result = base_frame / "result.json"
                    proof = json.loads(base_result.read_text())
                    base_video = base_frame / "guarded.mkv"
                    if (C.sha(base_result) != evidence["baseline_frame_sha256"] or proof["pts"] != pts or
                            C.sha(base_video) != proof["guarded_encoding"]["encoded_sha256"]):
                        raise ValueError("split matched-policy frame identity changed")
                    baseline_rgb = decode_one(base_video, width, height, decoder)
                    delta = P.pq(P.luminance(delivered))-P.pq(P.luminance(baseline_rgb))
                    policy_temporal.setdefault(baseline, []).append({"pts": pts, "previous_pts": previous_pts, "dt_seconds": dt,
                                                                   **P.temporal(delta, previous_policy.get(baseline), dt, cut=cut)})
                    previous_policy[baseline] = delta
                previous, previous_pts = residual, pts
            summary["sampled_delivery_temporal_pq"] = temporal
            for baseline, values in policy_temporal.items():
                summary["matched_policy"][baseline]["sampled_temporal_pq"] = values
                summary["matched_policy"][baseline]["max_uncompensated_sampled_step_pq"] = max(
                    (row["step"]["abs_max"] for row in values if row["step"] is not None), default=None)
            del images
        else:
            if case == "typical":
                observation_path = root / "minecraft/reference.jsonl"
            elif case == "worst":
                observation_path = panel / "capture-worst/reference.jsonl"
            else:
                name = {"pattern-reference": "reference_moments", "pattern-source": "source_moments"}[case]
                observation_path = panel / "capture-pattern" / f"{name}.jsonl"
            if C.sha(observation_path) != protocol["observations_sha256"]:
                raise ValueError("temporal observation identity changed")
            observations = {r["pts"]: r for r in [json.loads(line) for line in observation_path.read_text().splitlines()]}
            summary["sampled_delivery_temporal_pq"] = []
            for baseline in summary["matched_policy"]:
                summary["matched_policy"][baseline]["sampled_temporal_pq"] = []
            for index, row in enumerate(rows):
                pts = row["pts"]
                previous_pts = rows[index-1]["pts"] if index else None
                tb = observations[pts]["time_base"]
                context = {"pts": pts, "previous_pts": previous_pts,
                           "dt_seconds": (pts-previous_pts)*tb[0]/tb[1] if index else None}
                summary["sampled_delivery_temporal_pq"].append({**context, **row["uncompensated_temporal_pq"]})
                for baseline, evidence in row["matched_policy_diagnostics"].items():
                    summary["matched_policy"][baseline]["sampled_temporal_pq"].append({**context, **evidence["uncompensated_temporal_pq"]})
        report["rows"].append(summary)
    report["declared_case_samples_accounted_for"] = sum(row["sample_count"] for row in report["rows"])
    report["technical_identity_and_caps_pass"] = True
    report["quality_gate_pass"] = None
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"declared_case_samples": report["declared_case_samples_accounted_for"], "cases": len(report["rows"]),
                      "technical_identity_and_caps_pass": True, "quality_gate_pass": None}), flush=True)


if __name__ == "__main__":
    main()
