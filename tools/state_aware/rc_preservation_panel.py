import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_preservation as P
from rc_reference_check import sample_identity
from rc_temporal_response import decoded_frames


def decode_one(path, width, height, decoder):
    frames = decoded_frames(path, width, height, decoder)
    try:
        image = next(frames)
        if next(frames, None) is not None:
            raise ValueError("extra delivery frame in preservation panel")
        return image
    finally:
        frames.close()


def encode_frame(raw, prefix, width, height, decoder):
    packed = prefix.with_suffix(".p010")
    C.run([C.BIN / "rc_pack_probe.exe", width, height, raw, packed], prefix.with_suffix(".pack.log"))
    expected = {"bytes": packed.stat().st_size, "sha256": C.sha(packed)}
    command = [decoder, "-v", "error", "-nostdin", "-y", "-threads", 1, "-f", "rawvideo", "-pixel_format", "p010le",
               "-video_size", f"{width}x{height}", "-framerate", 24, "-color_primaries", "bt2020", "-color_trc", "smpte2084",
               "-colorspace", "bt2020nc", "-color_range", "tv", "-chroma_sample_location", "left", "-i", packed,
               "-frames:v", 1, "-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "lossless", "-profile:v", "main10",
               "-rc", "constqp", "-qp", 0, "-b:v", 0, "-bf", 0, "-color_primaries", "bt2020", "-color_trc", "smpte2084",
               "-colorspace", "bt2020nc", "-color_range", "tv", "-bsf:v",
               "hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0:chroma_sample_loc_type=0",
               prefix.with_suffix(".mkv")]
    C.run(command, prefix.with_suffix(".encode.log"))
    identity = sample_identity(prefix.with_suffix(".mkv"), expected, width, height, 1, decoder)
    if not identity["samples_equal"]:
        raise ValueError("preservation panel codec changed native samples")
    return {"command": list(map(str, command)), "sample_identity": identity, "encoded_sha256": C.sha(prefix.with_suffix(".mkv"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("face", "typical", "pattern-reference", "pattern-source", "pattern-fixed", "worst"), required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--samples", help="comma-separated indices from the declared capture panel")
    parser.add_argument("--retained", type=Path, help="recover staged float, packed and encoded files after an interrupted single-frame job")
    args = parser.parse_args()
    root = C.ROOT / "cmake-build-director/rc-v1/phase2"
    panel = root / "preservation-panel"
    case = args.case
    if case == "face":
        source_name, width, height, amount = "face_fixture", 320, 180, .25
        capture = root / "analytic-compare-face_fixture/reference_moments-0.25.stages"
        observations = root / "analytic-compare-face_fixture/reference_moments-0.25.jsonl"
        reference = root / "analytic-compare-face_fixture/reference"
        expected_video = root / "analytic-compare-r2-face_fixture/reference_moments-u025.mkv"
        samples, frames = [0, 1, 2], [0, 6, 12]
    elif case == "typical":
        source_name, width, height, amount = "minecraft", 1920, 1036, 1
        reference = root / "minecraft/reference"
        capture, observations = reference.with_suffix(".stages"), reference.with_suffix(".jsonl")
        expected_video = root / "native-reference-minecraft/h-1000/reference.mkv"
        samples, frames = [0, 4, 8], [0, 24, 48]
    elif case == "worst":
        source_name, width, height, amount = "minecraft_full", 1920, 1036, 1
        reference = panel / "capture-worst/reference"
        capture, observations = reference.with_suffix(".stages"), reference.with_suffix(".jsonl")
        expected_video = reference.with_suffix(".mkv")
        samples, frames = [0, 1, 2], [0, 1, 2]
    else:
        source_name, width, height, amount = "moving_pattern", 640, 360, .5
        name = {"pattern-reference": "reference_moments", "pattern-source": "source_moments", "pattern-fixed": "fixed_J156"}[case]
        prefix = panel / "capture-pattern" / name
        capture, observations = prefix.with_suffix(".stages"), prefix.with_suffix(".jsonl")
        reference = root / "moving_pattern/reference"
        expected_video = prefix.with_suffix(".mkv")
        samples, frames = [0, 1, 2], [0, 6, 12]
    if args.samples is not None:
        selected = [int(value) for value in args.samples.split(",")]
        if not selected or selected != sorted(set(selected)) or any(value not in samples for value in selected):
            raise ValueError("sample selection must be an ordered subset of the declared panel")
        pairs = [(sample, frame) for sample, frame in zip(samples, frames) if sample in selected]
        samples, frames = map(list, zip(*pairs))
    work = args.work or panel / f"measure-{case}"
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("use a fresh preservation evidence directory")
    if shutil.disk_usage(work).free < 2 * 1024**3:
        raise RuntimeError("insufficient preservation panel disk headroom")
    sdk = C.ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin"
    decoder = sdk / "ffmpeg.exe"
    records = {r["pts"]: r for r in [json.loads(line) for line in observations.read_text().splitlines()]}
    ref_records = {r["pts"]: r for r in C.rows(reference)}
    images, ref_images = C.captures(capture, width, height), C.captures(reference.with_suffix(".stages"), width, height)
    ref_indices = {int(r["pts"]): i for i, r in enumerate(ref_images)}
    protocol = {"schema": "rc-preservation-stage-panel/1", "case": case, "source": source_name, "amount": amount,
                "scope": "calibration stage attribution, not an approved preservation tolerance or learned benefit",
                "panel_sha256": C.sha(panel / "manifest.json"), "capture_sha256": C.sha(capture), "observations_sha256": C.sha(observations),
                "reference_capture_sha256": C.sha(reference.with_suffix(".stages")), "reference_observations_sha256": C.sha(reference.with_suffix(".jsonl")),
                "expected_video_sha256": C.sha(expected_video), "checker_sha256": C.sha(__file__), "metrics_sha256": C.sha(P.__file__),
                "helper_sha256": C.sha(C.__file__), "decode_helper_sha256": C.sha(Path(__file__).with_name("rc_temporal_response.py")),
                "identity_checker_sha256": C.sha(Path(__file__).with_name("rc_reference_check.py")),
                "pack_sha256": C.sha(C.BIN / "rc_pack_probe.exe"), "guard_sha256": C.sha(C.BIN / "rc_guard_probe.exe"),
                "decoder_sha256": C.sha(decoder), "decoder_libraries": {p.name: C.sha(p) for p in sorted(sdk.glob("*.dll"))},
                "width": width, "height": height, "capture_indices": samples, "expected_video_frames": frames,
                "guard": "eight ray-only steps, target970nits, hpos0/vpos128, attenuation1; no encode feedback",
                "patches": "fixed64x64 pixel lattice including partial border tiles; not candidate-selected",
                "temporal": "actual PTS intervals, uncompensated sparse diagnostic; cuts retained as undefined steps",
                "natural_motion_qualified": False}
    baseline_images, baseline_work, previous_policy = {}, {}, {}
    requested_baselines = [("reference_moments", "pattern-reference")] if case in ("pattern-source", "pattern-fixed") else []
    if case == "pattern-fixed":
        requested_baselines.append(("source_moments", "pattern-source"))
    protocol["matched_policy_baselines"] = {}
    for name, baseline_case in requested_baselines:
        prefix = panel / "capture-pattern" / name
        baseline_work[name] = panel / f"measure-{baseline_case}"
        receipt_path = baseline_work[name] / "results.json"
        receipt = json.loads(receipt_path.read_text())
        if receipt["protocol"]["metrics_sha256"] != C.sha(P.__file__) or receipt["protocol"]["checker_sha256"] != C.sha(__file__):
            raise ValueError("matched policy measurement identity changed")
        baseline_images[name] = C.captures(prefix.with_suffix(".stages"), width, height)
        protocol["matched_policy_baselines"][name] = {"capture_sha256": C.sha(prefix.with_suffix(".stages")),
                                                    "stage_results_sha256": C.sha(receipt_path)}
    protocol["source_relative_scope"] = "diagnostic; includes intended tone/chroma/PTW changes, not automatic defects"
    protocol["matched_policy_scope"] = "common requested intent; native and delivered preservation plus uncompensated sparse temporal residual"
    if args.retained:
        prior = json.loads((args.retained / "protocol.json").read_text())
        if len(samples) != 1 or any(v != prior.get(k) for k, v in protocol.items() if k != "checker_sha256"):
            raise ValueError("retained stages do not match the requested single-sample protocol")
    (work / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    regions = {f"{x}_{y}": [x, y, min(x+64, width), min(y+64, height)] for y in range(0, height, 64) for x in range(0, width, 64)}
    results, previous, previous_pts = [], None, None
    for sample, frame in zip(samples, frames):
        directory = work / f"frame-{frame:04}"
        directory.mkdir()
        data = images[sample]
        pts = int(data["pts"])
        target = ref_images[ref_indices[pts]]
        if not np.array_equal(data["images"][0], target["images"][0]):
            raise ValueError("source support changed between candidate and reference")
        source = data["images"][0].astype(np.float64)*203
        formed = data["images"][2].copy()
        raw = directory / "formed.f32"
        probe = directory / "probe"
        command = [C.BIN / "rc_guard_probe.exe", width, height, raw, probe, 970, 8, 0, 1]
        if args.retained:
            previous_dir = args.retained / directory.name
            if not np.array_equal(np.fromfile(previous_dir / "formed.f32", "<f4").reshape(formed.shape), formed):
                raise ValueError("retained pre-guard input differs from source capture")
            command[3:5] = [previous_dir / "formed.f32", previous_dir / "probe"]
            native = json.loads((previous_dir / "guard.log").read_text())
            guarded_path = previous_dir / "probe.guarded.f32"
            receipts = []
            for name, encoded_name in (("plain", "plain.mkv"), ("guarded", "guarded-direct.mkv")):
                packed = previous_dir / f"{name}.p010"
                encoded = previous_dir / encoded_name
                identity = sample_identity(encoded, {"bytes": packed.stat().st_size, "sha256": C.sha(packed)}, width, height, 1, decoder)
                if not identity["samples_equal"]:
                    raise ValueError("recovered lossless encode changed packed samples")
                shutil.copy2(encoded, directory / f"{name}.mkv")
                receipts.append({"reused": str(encoded), "sample_identity": identity, "encoded_sha256": C.sha(encoded)})
            plain_receipt, guarded_receipt = receipts
            recovery = {"input_protocol": prior, "formed_sha256": C.sha(previous_dir / "formed.f32"), "guarded_sha256": C.sha(guarded_path)}
            (directory / "recovery.json").write_text(json.dumps(recovery, indent=2)+"\n")
        else:
            formed.tofile(raw)
            native = json.loads(C.run(command, directory / "guard.log").stdout)
            guarded_path = probe.with_suffix(".guarded.f32")
            plain_receipt = encode_frame(raw, directory / "plain", width, height, decoder)
            guarded_receipt = encode_frame(guarded_path, directory / "guarded", width, height, decoder)
        guarded = np.fromfile(guarded_path, "<f4").reshape(3, height, width)
        retained = directory / "retained.p010"
        C.run([decoder, "-v", "error", "-nostdin", "-threads", 1, "-i", expected_video, "-map", "0:v:0", "-vf",
               f"trim=start_frame={frame}:end_frame={frame+1}", "-frames:v", 1, "-fps_mode", "passthrough", "-pix_fmt", "p010le",
               "-threads", 1, "-f", "rawvideo", retained], directory / "retained-decode.log")
        if retained.stat().st_size != width*height*3 or C.sha(retained) != guarded_receipt["sample_identity"]["native_sha256"]:
            raise ValueError("isolated guard does not reproduce retained native delivery")
        plain = decode_one(directory / "plain.mkv", width, height, decoder)
        delivered = decode_one(directory / "guarded.mkv", width, height, decoder)
        measured = P.attribution(source, formed, guarded, plain, delivered, regions)
        y0, yj = P.luminance(source)/203, P.luminance(data["images"][1])
        yr = P.luminance(target["images"][1])
        expansion = float(np.float32(records[pts]["amplitude"])) * yj**5
        target_expansion = amount * float(np.float32(ref_records[pts]["amplitude"])) * yr**5
        measured["expansion_error_nits"] = P.stats(expansion-target_expansion)
        measured["base_drift_nits"] = P.stats(203*(yj-y0))
        residual = P.pq(P.luminance(delivered))-P.pq(P.luminance(formed))
        tb = records[pts]["time_base"]
        dt = (pts-previous_pts)*tb[0]/tb[1] if previous_pts is not None else None
        cut = any(r["cut"] for t, r in records.items() if previous_pts is not None and previous_pts < t <= pts)
        measured["uncompensated_temporal_pq"] = P.temporal(residual, previous, dt, cut=cut)
        measured["matched_policy_diagnostics"] = {}
        for name, baseline in baseline_images.items():
            matched = next(row for row in baseline if row["pts"] == pts)
            if not np.array_equal(matched["images"][0], data["images"][0]):
                raise ValueError("matched policy source support changed")
            base_frame = baseline_work[name] / f"frame-{frame:04}"
            proof = json.loads((base_frame / "result.json").read_text())
            baseline_video = base_frame / "guarded.mkv"
            if proof["pts"] != pts or proof["guarded_encoding"]["encoded_sha256"] != C.sha(baseline_video):
                raise ValueError("matched policy delivered frame identity changed")
            baseline_delivered = decode_one(baseline_video, width, height, decoder)
            policy_residual = P.pq(P.luminance(delivered))-P.pq(P.luminance(baseline_delivered))
            measured["matched_policy_diagnostics"][name] = {
                "native_pre_guard": P.compare(source, matched["images"][2], formed, regions),
                "delivered": P.compare(source, baseline_delivered, delivered, regions),
                "uncompensated_temporal_pq": P.temporal(policy_residual, previous_policy.get(name), dt, cut=cut),
                "baseline_frame_sha256": C.sha(base_frame / "result.json")}
            previous_policy[name] = policy_residual
        previous, previous_pts = residual, pts
        source_y = P.luminance(source)
        measured["patch_source_highlight_pixels"] = {name: int(np.count_nonzero(source_y[y0:y1, x0:x1] > 203*.85**2.4)) for name, (x0, y0, x1, y1) in regions.items()}
        measured.update(pts=pts, capture_index=sample, expected_video_frame=frame, native_guard=native,
                        guard_command=list(map(str, command)), plain_encoding=plain_receipt, guarded_encoding=guarded_receipt,
                        matches_retained_native_p010=True, decoded_max_channel=float(delivered.max()), decoded_max_y=float(P.luminance(delivered).max()))
        if measured["decoded_max_channel"] > 1000 or measured["decoded_max_y"] > 1000:
            raise AssertionError("preservation panel decoded hard-cap failure")
        (directory / "result.json").write_text(json.dumps(measured, indent=2, allow_nan=False)+"\n")
        results.append({"pts": pts, "path": str(directory / "result.json"), "result_sha256": C.sha(directory / "result.json"),
                        "guard_mean_Y_nits": measured["stages"]["guard"]["Y_error_nits"]["all"]["mean"],
                        "total_delivery_Y_mae_nits": measured["stages"]["total_delivery"]["Y_error_nits"]["all"]["mae"],
                        "total_delivery_Y_max_error_nits": measured["stages"]["total_delivery"]["Y_error_nits"]["all"]["abs_max"],
                        "decoded_max_channel": measured["decoded_max_channel"]})
        (work / "results.json").write_text(json.dumps({"protocol": protocol, "rows": results}, indent=2)+"\n")
        print(json.dumps(results[-1]), flush=True)
        for path in directory.glob("*.f32"):
            path.unlink()
        for path in directory.glob("*.p010"):
            path.unlink()


if __name__ == "__main__":
    main()
