"""Measure every existing brightness1 frame without fitting or changing Loupe v5."""
import argparse
import hashlib
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import audit_brightness_loupe as A
import loupe as L

ROOT = Path(__file__).resolve().parents[2]
FRAMES = 144
ANCHORS = (0, 48, 96)
REGIONS = ("skin", "sky", "neutral", "white", "dark", "mid", "bright")


def check_hashes(pins):
    for path, digest in pins.items():
        if A.sha(path) != digest:
            raise ValueError(f"protected input changed: {path}")


def inputs(session, baseline, model_root, output):
    contract_path = output / "contract.json"
    contract = A.load(contract_path)
    if Path(contract["baseline_audit"]).resolve() != baseline:
        raise ValueError("contract names a different frozen audit")
    pins = {str(contract_path): A.sha(contract_path),
            str(baseline / "verification.json"): contract["baseline_verification_sha256"],
            str(Path(__file__).resolve()): A.sha(__file__)}
    check_hashes(pins)
    verified = A.load(baseline / "verification.json")
    if verified["status"] != "PASS":
        raise ValueError("frozen audit verification did not pass")
    pins.update({str(baseline / name): digest for name, digest in verified["outputs"].items()})
    check_hashes(pins)
    manifest = A.load(baseline / "manifest.json")
    frozen = A.load(baseline / "features.json")
    collisions = A.load(baseline / "collision-frame-audit.json")
    fingerprints = manifest["fingerprints"]
    for name, digest in fingerprints["code"].items():
        pins[str(Path(__file__).with_name(name))] = digest
    for name, digest in fingerprints["models"].items():
        pins[str(model_root / name)] = digest
    tools = fingerprints["tools"]
    for name, path in (("ffmpeg", tools["ffmpeg"]), ("ffprobe", tools["ffprobe"]), ("yunet", L.YUNET)):
        pins[str(path)] = tools[name + "_sha256"]
    pins.update(manifest["array_hashes"])
    check_hashes(pins)
    if frozen["feature_names"] != list(L.FEAT_NAMES) or contract["feature_contract"]["names"] != list(L.FEAT_NAMES):
        raise ValueError("frozen feature order mismatch")
    if contract["feature_contract"]["width"] != A.WIDTH or contract["feature_contract"]["legacy_offsets"] != list(ANCHORS):
        raise ValueError("contract does not match the frozen analysis geometry/samples")
    snapshot, hashes, source_state = A.read_session(session)
    signature = {"input_hashes": hashes, "source_state": source_state}
    if signature != manifest["signature"]:
        raise ValueError("media, ratings or source state differs from the frozen audit")
    if len(frozen["candidates"]) != 39 or len(snapshot["manifest"]["shots"]) != 12 or len(collisions["pairs"]) != 6:
        raise ValueError("unexpected frozen candidate/shot/collision count")
    for pair in collisions["pairs"]:
        changed = [i for i, (a, b) in enumerate(zip(collisions["decodes"][pair["A"]]["frames"],
                                                  collisions["decodes"][pair["B"]]["frames"]))
                   if a["sha256"] != b["sha256"]]
        if changed != pair["changed_full_resolution_frames"] or len(changed) != pair["changed_count"]:
            raise ValueError("inconsistent frozen native-frame collision evidence")
        for token in (pair["A"], pair["B"]):
            if len(collisions["decodes"][token]["frames"]) != FRAMES:
                raise ValueError("incomplete frozen native-frame collision evidence")
    return snapshot, frozen, collisions["pairs"], signature, pins, contract


def decode(cached, path, role, directory, name, width, height):
    identity = cached["identity"]
    if identity["role"] != role or cached["offset_frames"] != list(ANCHORS):
        raise ValueError("unexpected frozen decode role/samples")
    command = list(identity["command"])
    if Path(command[command.index("-i") + 1]).resolve() != Path(path).resolve():
        raise ValueError("frozen decode names a different media file")
    stat = Path(path).stat()
    if (stat.st_size, stat.st_mtime_ns) != (identity["size"], identity["mtime_ns"]):
        raise ValueError(f"media metadata changed: {path}")
    prefix = "select='" + "+".join(f"eq(n,{i})" for i in ANCHORS) + "',"
    vf = command.index("-vf") + 1
    if not command[vf].startswith(prefix):
        raise ValueError("unrecognized frozen select filter")
    command[vf] = command[vf][len(prefix):]
    command[command.index("-frames:v") + 1] = str(FRAMES if role == "sdr" else FRAMES + 1)
    raw = directory / (name + ".rgb48")
    with raw.open("xb") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.PIPE, timeout=180, check=False)
    if result.returncode:
        raise RuntimeError(f"{path}: {result.stderr.decode(errors='replace')[-2000:]}")
    size = raw.stat().st_size
    expected = FRAMES * height * width * 3 * 2
    if size != expected:
        raise ValueError(f"{path}: expected {FRAMES} complete frames ({expected} bytes), got {size} bytes")
    pixels = np.memmap(raw, dtype="<u2", mode="r", shape=(FRAMES, height, width, 3))
    try:
        old = np.load(cached["array"], allow_pickle=False)
        if old.shape != (len(ANCHORS), height, width, 3) or old.dtype != np.dtype("<u2"):
            raise ValueError("invalid frozen sample shape/dtype")
        for index, offset in enumerate(ANCHORS):
            if not np.array_equal(pixels[offset], old[index]):
                raise ValueError(f"{path}: dense pixel anchor {offset} differs from frozen baseline")
    except BaseException:
        pixels._mmap.close()
        raise
    return pixels, {"command": command, "source_identity": identity, "bytes": size,
                    "frames": FRAMES, "pixel_anchor_checks": len(ANCHORS)}


def available(coverage):
    result = {name: True for name in L.FEAT_NAMES}
    for region in ("skin", "sky", "neutral"):
        for suffix in ("colourfulness", "lightness"):
            result[region + "_" + suffix] = coverage[region] > 0
    for name in ("skin_hue_drift", "skin_chroma"):
        result[name] = coverage["skin_hue_valid"] > 0
    result["sky_hue_gain"] = coverage["sky_hue_valid"] > 0
    result["near_white_tint"] = coverage["white"] > 0
    return result


def summarize(rows):
    summary = {}
    for index, name in enumerate(L.FEAT_NAMES):
        values = [row[index] for row in rows if row[index] is not None]
        summary[name] = {"valid_count": len(values),
                         "valid_mean": float(np.mean(values)) if values else None,
                         "valid_min": min(values) if values else None,
                         "valid_max": max(values) if values else None}
    return summary


def collision_frame(pair, index, pixels, measured):
    a, b = pair["A"].split("/")[1], pair["B"].split("/")[1]
    ma, mb = measured[a], measured[b]
    rgb_changed = ma["hash"] != mb["hash"]
    if rgb_changed:
        code_delta = pixels[b].astype(np.int32) - pixels[a].astype(np.int32)
        code_abs = np.abs(code_delta)
        linear_abs = np.abs(mb["linear"] - ma["linear"])
        component_count = int(np.count_nonzero(code_delta))
        code_max, code_mean = int(code_abs.max()), float(code_abs.mean())
        linear_count = int(np.count_nonzero(linear_abs))
        linear_max, linear_mean = float(linear_abs.max()), float(linear_abs.mean())
    else:
        component_count = code_max = linear_count = 0
        code_mean = linear_max = linear_mean = 0.0
    delta = mb["vector"] - ma["vector"]
    both = [ma["availability"][n] and mb["availability"][n] for n in L.FEAT_NAMES]
    interpreted = [float(value) if ok else None for value, ok in zip(delta, both)]
    native_changed = index in pair["changed_full_resolution_frames"]
    if rgb_changed and not native_changed:
        raise ValueError(f"{pair['A']} / {pair['B']} frame {index}: RGB change outside pinned native differences")
    return {"frame": index, "native_changed": native_changed, "rgb48_changed": rgb_changed,
            "rgb48_changed_components": component_count,
            "rgb48_changed_component_fraction": component_count / pixels[a].size,
            "rgb48_max_abs_code_delta": code_max, "rgb48_mean_abs_code_delta": code_mean,
            "linear_changed_components": linear_count, "linear_max_abs_nit_delta": linear_max,
            "linear_mean_abs_nit_delta": linear_mean, "raw_feature_delta_B_minus_A": delta.tolist(),
            "joint_valid_feature_delta_B_minus_A": interpreted,
            "availability_changed": ma["availability"] != mb["availability"],
            "hue_support_counts": {n: [ma["diagnostics"]["coverage"][n], mb["diagnostics"]["coverage"][n]]
                                   for n in ("skin_hue_valid", "sky_hue_valid")}}


def measure(maps, sid, rate, keys, frozen_candidates, pairs):
    sources, candidates = [], {}
    for token in keys:
        cid = token.split("/")[1]
        candidates[cid] = {"frame_vectors": [], "frame_diagnostics": [], "frame_pixel_sha256": []}
    pair_records = [{"baseline": pair, "frames": []} for pair in pairs]
    feature_checks = diagnostic_checks = unique_measurements = 0
    for index in range(FRAMES):
        ref = L.sdr_to_linear(maps["source"][index])
        masks = L.regions(ref)
        pixels = {cid: maps[cid][index] for cid in candidates}
        cache, measured = {}, {}
        for cid, rgb in pixels.items():
            digest = hashlib.sha256(rgb).hexdigest()
            if digest not in cache:
                linear = L.hdr_to_linear(rgb)
                vector = L.feature_vector(linear, ref, masks)
                if vector.shape != (len(L.FEAT_NAMES),) or not np.isfinite(vector).all():
                    raise ValueError(f"{sid}/{cid} frame {index}: invalid feature vector")
                diagnostics = A.diagnostics(linear, ref, masks)
                cache[digest] = {"hash": digest, "linear": linear, "vector": vector,
                                 "diagnostics": diagnostics, "availability": available(diagnostics["coverage"])}
                unique_measurements += 1
            item = measured[cid] = cache[digest]
            vector, diagnostics, validity = item["vector"], item["diagnostics"], item["availability"]
            interpreted = [float(v) if validity[n] else None for n, v in zip(L.FEAT_NAMES, vector)]
            candidates[cid]["frame_vectors"].append(vector.tolist())
            candidates[cid]["frame_pixel_sha256"].append(digest)
            candidates[cid]["frame_diagnostics"].append({"frame": index,
                "nominal_time": str(Fraction(index, 1) / rate), **diagnostics,
                "availability": validity, "interpreted_features": interpreted})
            if index in ANCHORS:
                anchor = ANCHORS.index(index)
                old = frozen_candidates[f"{sid}/{cid}"]
                if not np.array_equal(vector, np.asarray(old["frame_vectors"][anchor])):
                    raise ValueError(f"{sid}/{cid} frame {index}: frozen feature anchor mismatch")
                if diagnostics != old["frame_diagnostics"][anchor]:
                    raise ValueError(f"{sid}/{cid} frame {index}: frozen diagnostic anchor mismatch")
                feature_checks += 1
                diagnostic_checks += 1
        first = next(iter(measured.values()))["diagnostics"]
        sources.append({"frame": index, "nominal_time": str(Fraction(index, 1) / rate),
                        "pixel_sha256": hashlib.sha256(maps["source"][index]).hexdigest(),
                        "coverage": {n: first["coverage"][n] for n in (*REGIONS, "face_count", "pixels")},
                        "measurements": {n: v for n, v in first["measurements"].items() if n.startswith("source_") or n.endswith("_source_mean_nits")}})
        for record in pair_records:
            record["frames"].append(collision_frame(record["baseline"], index, pixels, measured))
    for row in candidates.values():
        diags = row["frame_diagnostics"]
        row["legacy_zero_filled_mean"] = np.mean(row["frame_vectors"], axis=0).tolist()
        row["valid_summary"] = summarize([d["interpreted_features"] for d in diags])
        row["region_missing_frames"] = {r: sum(d["coverage"][r] == 0 for d in diags) for r in REGIONS}
    return {"source_frames": sources, "candidates": candidates, "collisions": pair_records,
            "feature_anchor_checks": feature_checks, "diagnostic_anchor_checks": diagnostic_checks,
            "unique_frame_measurements": unique_measurements}


def collision_summary(record, shot):
    pair, rows = record["baseline"], record["frames"]
    a, b = (shot["candidates"][pair[n].split("/")[1]] for n in ("A", "B"))
    native = pair["changed_full_resolution_frames"]
    rgb = [r["frame"] for r in rows if r["rgb48_changed"]]
    linear = [r["frame"] for r in rows if r["linear_changed_components"]]
    raw = [r["frame"] for r in rows if any(v != 0 for v in r["raw_feature_delta_B_minus_A"])]
    joint = [r["frame"] for r in rows if any(v is not None and v != 0 for v in r["joint_valid_feature_delta_B_minus_A"])]
    return {"shot_id": pair["shot_id"], "A": pair["A"], "B": pair["B"],
            "A_verdict": pair["A_verdict"], "B_verdict": pair["B_verdict"],
            "native_changed_frames": native, "rgb48_changed_frames": rgb,
            "linear_changed_frames": linear, "raw_feature_changed_frames": raw,
            "joint_valid_feature_changed_frames": joint,
            "availability_changed_frames": [r["frame"] for r in rows if r["availability_changed"]],
            "native_changes_lost_in_rgb48": sorted(set(native) - set(rgb)),
            "rgb48_changes_lost_in_linear": sorted(set(rgb) - set(linear)),
            "linear_changes_lost_in_raw_features": sorted(set(linear) - set(raw)),
            "legacy_all_frame_means_equal": a["legacy_zero_filled_mean"] == b["legacy_zero_filled_mean"],
            "joint_valid_delta_summary": summarize([r["joint_valid_feature_delta_B_minus_A"] for r in rows]),
            "max_rgb48_code_delta": max(r["rgb48_max_abs_code_delta"] for r in rows),
            "max_linear_nit_delta": max(r["linear_max_abs_nit_delta"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=Path("G:/state-aware/brightness1"))
    parser.add_argument("--baseline", type=Path, default=ROOT / "cmake-build-director/brightness1-critic-audit-v1")
    parser.add_argument("--models", type=Path, default=ROOT / "cmake-build-director/loupe-pixels-v5")
    parser.add_argument("--output", type=Path, default=ROOT / "cmake-build-director/brightness1-fullshot-v1")
    args = parser.parse_args()
    baseline, output = args.baseline.resolve(), args.output.resolve()
    if output.drive.upper() != "C:":
        parser.error("full-shot audit output must be on local C:")
    if not (output / "contract.json").is_file():
        parser.error("approved contract.json required in the output directory")
    if any(path.name != "contract.json" for path in output.iterdir()):
        parser.error("output must be fresh except for contract.json")
    snapshot, frozen, pairs, signature, pins, contract = inputs(args.session, baseline, args.models, output)
    private = {s["id"]: s for s in snapshot["private"]["shots"]}
    candidates = frozen["candidates"]
    shots = {}
    pixel_checks = 0
    with threadpool_limits(limits=1):
        for ordinal, public in enumerate(snapshot["manifest"]["shots"], 1):
            sid = public["id"]
            key, old = private[sid], frozen["shots"][sid]
            source, provenance = key["source"], key["provenance"]
            if provenance["frames"] != FRAMES or old["source"] != source or old["source_window_sha256"] != provenance["window_sha"]:
                raise ValueError(f"{sid}: source/count differs from frozen provenance")
            rate = Fraction(provenance["rate"])
            width, height = old["geometry"]
            if width != A.WIDTH:
                raise ValueError("unexpected analysis width")
            first_meta = candidates[old["candidate_keys"][0]]["decode"]["identity"]["metadata"]
            if first_meta["height"] != provenance["height"] or height != 2 * round(first_meta["height"] * width / first_meta["width"] / 2):
                raise ValueError(f"{sid}: frozen geometry mismatch")
            if 2 * round(source["crop"][1] * first_meta["width"] / source["crop"][0] / 2) != first_meta["height"]:
                raise ValueError(f"{sid}: source crop mismatch")
            specs = {"source": (old["source_decode"], source["path"], "sdr")}
            for candidate in public["candidates"]:
                token = f"{sid}/{candidate['id']}"
                if candidates[token]["delivered_sha256"] != candidate["sha256"]:
                    raise ValueError(f"{token}: delivered identity mismatch")
                specs[candidate["id"]] = (candidates[token]["decode"], args.session / candidate["file"], "hdr")
            if sorted(old["candidate_keys"]) != sorted(f"{sid}/{cid}" for cid in specs if cid != "source"):
                raise ValueError(f"{sid}: candidate set mismatch")
            maps, decodes = {}, {}
            with tempfile.TemporaryDirectory(prefix="pixels-", dir=output) as directory:
                try:
                    for name, (cached, path, role) in specs.items():
                        metadata = cached["identity"]["metadata"]
                        if Fraction(metadata["avg_frame_rate"]) != rate:
                            raise ValueError(f"{sid}/{name}: source/delivered rate mismatch")
                        if role == "hdr" and any(metadata.get(k) != first_meta.get(k) for k in
                                                ("width", "height", "avg_frame_rate", "color_transfer")):
                            raise ValueError(f"{sid}/{name}: candidate geometry/transfer mismatch")
                        maps[name], decodes[name] = decode(cached, path, role, Path(directory), name, width, height)
                        pixel_checks += decodes[name]["pixel_anchor_checks"]
                    shot_pairs = [p for p in pairs if p["shot_id"] == sid]
                    shot = measure(maps, sid, rate, old["candidate_keys"], candidates, shot_pairs)
                finally:
                    for array in maps.values():
                        array._mmap.close()
            shot.update(shot_id=sid, source=source, geometry=[width, height], rate=str(rate), decodes=decodes)
            shots[sid] = shot
            print(f"COVERAGE {ordinal}/12: {sid}, {len(shot['source_frames'])} source frames, "
                  f"{len(shot['candidates']) * FRAMES} candidate frames", flush=True)
    candidate_ids = sorted(candidates)
    vectors = np.asarray([shots[t.split('/')[0]]["candidates"][t.split('/')[1]]["frame_vectors"] for t in candidate_ids])
    validity = np.asarray([[list(d["availability"][n] for n in L.FEAT_NAMES) for d in
                           shots[t.split('/')[0]]["candidates"][t.split('/')[1]]["frame_diagnostics"]] for t in candidate_ids], dtype=bool)
    if vectors.shape != (39, FRAMES, len(L.FEAT_NAMES)) or validity.shape != vectors.shape or not np.isfinite(vectors).all():
        raise ValueError("invalid complete feature/availability matrices")
    counts = {"shots": len(shots), "candidates": len(candidate_ids),
              "source_frames": sum(len(s["source_frames"]) for s in shots.values()),
              "candidate_frames": sum(len(c["frame_vectors"]) for s in shots.values() for c in s["candidates"].values()),
              "pixel_anchor_checks": pixel_checks,
              "feature_anchor_checks": sum(s["feature_anchor_checks"] for s in shots.values()),
              "diagnostic_anchor_checks": sum(s["diagnostic_anchor_checks"] for s in shots.values()),
              "source_mask_evaluations": sum(len(s["source_frames"]) for s in shots.values()),
              "unique_candidate_frame_measurements": sum(s["unique_frame_measurements"] for s in shots.values())}
    expected = contract["expected"]
    if any(counts[n] != expected[n] for n in ("shots", "candidates", "source_frames", "candidate_frames")) or expected["per_clip_frames"] != FRAMES:
        raise ValueError("full-shot counts differ from approved scope")
    if (pixel_checks, counts["feature_anchor_checks"], counts["diagnostic_anchor_checks"]) != (153, 117, 117):
        raise ValueError("incomplete frozen anchor verification")
    _, after_hashes, after_sources = A.read_session(args.session)
    if {"input_hashes": after_hashes, "source_state": after_sources} != signature:
        raise ValueError("media, ratings or source state changed during measurement")
    check_hashes(pins)
    summary = {"schema": 1, "counts": counts, "feature_names": list(L.FEAT_NAMES),
               "candidates": {}, "source_region_coverage": {},
               "collisions": [collision_summary(r, s) for s in shots.values() for r in s["collisions"]],
               "limitations": [
                   "All-frame coverage is at width 640, not native-resolution peak or perceptual flicker validation.",
                   "Linear nits use frozen PQ / gamma-2.4 and 203-nit SDR assumptions, not display measurements.",
                   "Region availability means nonempty heuristic support, not validated skin/sky/defect evidence.",
                   "Valid-only means weight valid frames equally; candidate frame/pixel supports can differ.",
                   "Joint-valid feature deltas share frame support but candidate chromatic pixel supports can differ.",
                   "Mean or maximum of per-frame percentiles is not a pooled full-shot percentile.",
                   "Nominal frame times are index/rate, not freshly authenticated original-source PTS.",
                   "Source metadata and frozen anchors are checked; full native SDR window hash is not recomputed.",
                   "Native collision hashes are verified prior evidence, not newly repeated full-resolution decodes.",
                   "No feature delta establishes perceptual visibility or explains a human rejection.",
                   "No model was scored, fitted or selected; no native render or new rating was made."]}
    for sid, shot in shots.items():
        summary["source_region_coverage"][sid] = {
            region: {"available_frames": sum(f["coverage"][region] > 0 for f in shot["source_frames"]),
                     "minimum_pixels": min(f["coverage"][region] for f in shot["source_frames"]),
                     "maximum_pixels": max(f["coverage"][region] for f in shot["source_frames"])} for region in REGIONS}
        for cid, row in shot["candidates"].items():
            token = f"{sid}/{cid}"
            summary["candidates"][token] = {"verdict": snapshot["critic"][token]["verdict"],
                "valid_summary": row["valid_summary"], "region_missing_frames": row["region_missing_frames"],
                "legacy_zero_filled_mean": row["legacy_zero_filled_mean"]}
    A.atomic_json(output / "features.json", {"schema": 1, "feature_names": list(L.FEAT_NAMES), "shots": shots})
    temporary = output / "features.npz.tmp"
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, candidate_ids=np.asarray(candidate_ids), feature_names=np.asarray(L.FEAT_NAMES),
                            frame_indices=np.arange(FRAMES), features=vectors, availability=validity)
    temporary.replace(output / "features.npz")
    A.atomic_json(output / "summary.json", summary)
    with np.load(output / "features.npz", allow_pickle=False) as saved:
        if saved["candidate_ids"].tolist() != candidate_ids or saved["feature_names"].tolist() != list(L.FEAT_NAMES):
            raise ValueError("published feature identities mismatch")
        if not np.array_equal(saved["features"], vectors) or not np.array_equal(saved["availability"], validity):
            raise ValueError("published feature/availability arrays mismatch")
    outputs = {name: A.sha(output / name) for name in ("features.json", "features.npz", "summary.json")}
    A.atomic_json(output / "manifest.json", {"schema": 1, "protected_inputs": pins, "signature": signature,
                                           "counts": counts, "outputs": outputs})
    outputs["manifest.json"] = A.sha(output / "manifest.json")
    A.atomic_json(output / "verification.json", {"schema": 1, "status": "PASS", "counts": counts,
        "protected_inputs_unchanged": True, "media_ratings_source_metadata_unchanged": True,
        "frozen_models_and_audit_unchanged": True, "feature_archive_matches": True,
        "model_fits": 0, "model_predictions": 0, "native_renders": 0, "new_ratings": 0, "outputs": outputs})
    print(f"PASS: {counts}; output={output}", flush=True)


if __name__ == "__main__":
    main()
