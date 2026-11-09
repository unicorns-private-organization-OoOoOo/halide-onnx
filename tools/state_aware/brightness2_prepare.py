"""Render, measure and seal the approved fresh-film brightness2 panel locally."""
import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import audit_brightness_loupe as A
import audit_brightness_coverage as AC
import brightness_critic_model as M
import brightness2_models as MODELS
import brightness2_review as REVIEW
from brightness2_sources import PROTOCOL, PROTOCOL_SHA, ROOT, rank
import render_ab as R
import render_calib2 as C
import render_brightness as B
import loupe as L


def raw_decode(command, destination, size):
    with destination.open("wb") as out:
        result = subprocess.run(command, stdout=out, stderr=subprocess.PIPE, timeout=180)
    if result.returncode or destination.stat().st_size != size:
        raise ValueError(f"raw decode failed or unexpected frame bytes: {result.stderr.decode(errors='replace')[-1500:]}")


def check_no_ratings(session):
    if (session / "ratings").exists():
        if any(p.read_bytes().strip() for p in (session / "ratings").glob("*.jsonl")):
            raise ValueError("ratings exist; preparation may not change the panel")


def render(work, ffmpeg, ffprobe, stream):
    protocol, cohort, models = A.load(PROTOCOL), A.load(work / "cohort.json"), A.load(work / "models.json")
    if A.sha(PROTOCOL) != PROTOCOL_SHA or models["cohort_sha256"] != A.sha(work / "cohort.json"):
        raise ValueError("cohort/model freeze mismatch")
    session = work / "session"
    check_no_ratings(session)
    session.mkdir(exist_ok=True)
    (session / "key").mkdir(exist_ok=True)
    pins = {"protocol": PROTOCOL_SHA, "cohort": A.sha(work / "cohort.json"), "models": A.sha(work / "models.json"),
            "amendment": A.sha(work / "source-colour-amendment.json"), "code": A.sha(__file__),
            "ffmpeg": A.sha(ffmpeg), "ffprobe": A.sha(ffprobe), "stream": A.sha(stream),
            "render_ab": A.sha(R.__file__), "render_calib2": A.sha(C.__file__), "render_brightness": A.sha(B.__file__)}
    old_runtime = A.load(ROOT / "cmake-build-director/brightness1-plan.json")["runtime"]
    if pins["stream"] != old_runtime["stream_sha256"]:
        raise ValueError("native pipeline differs from the old calibration runtime")
    R.FFMPEG, R.STREAM, C.ORDER = ffmpeg, stream, "D>J>V"
    public, private = [], []
    for shot in cohort["shots"]:
        sid, source = shot["id"], shot["source"]
        directory = work / "renders" / sid
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "record.json"
        if checkpoint.exists():
            record = A.load(checkpoint)
            if record["pins"] != pins:
                raise ValueError("render checkpoint provenance changed")
            if any(A.sha(session / c["file"]) != c["sha256"] for c in record["public"]["candidates"]):
                raise ValueError("checkpoint media changed")
            public.append(record["public"]); private.append(record["private"])
            continue
        stat = Path(source["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (source["source_size"], source["source_mtime_ns"]):
            raise ValueError("bound source changed before render")
        command, height = R.decode_command(source, source["start"], 6, frames=144, hwaccel=True)
        raw = directory / "source.raw"
        raw_decode(command, raw, 144 * 1920 * height * 6)
        source_sha = A.sha(raw)
        cells, light = {}, [0, 0]
        for cell in protocol["panel"]["cells"]:
            name = cell["id"]
            setting = {"emult": 1.0, "look": 1.25, "budget_factor": cell["budget_factor"], "amp_max": cell["amp_max"]}
            cll, fall, commands = C.render_side(raw, height, 144, source["rate"], setting, directory / f"{name}.hevc", directory,
                                               f"{sid}.{name}", white_log=directory / f"{name}.white.log")
            cells[name] = {"setting": cell, "measured_light": [cll, fall], "commands": commands}
            light = [max(light[0], cll), max(light[1], fall)]
        entry = {"width": 1920, "height": height, "frames": 144, "fps": source["rate"], "light": light}
        ref_timing = None
        presentation = {"width": 1920, "height": height, "frames": 144, "rate": source["rate"],
                        "codec": "hevc", "profile": "Main 10", "format": "yuv420p10le", "transfer": "smpte2084",
                        "primaries": "bt2020", "matrix": "bt2020nc", "range": "tv", "mastering": R.MASTERING, "light": light}
        presentation_sha = hashlib.sha256(json.dumps(presentation, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        groups = {}
        for name, cell in cells.items():
            target = directory / f"{name}.mp4"
            cell["commands"]["mux"] = C.finish_side(directory / f"{name}.hevc", light, source["rate"], target)
            errors = []
            probe = C.probe_output(ffprobe, target, entry, errors)
            if errors or not probe["frame_timing_complete"]:
                raise ValueError(f"{sid}: invalid delivered HDR/timing: {errors}")
            timing = probe["frame_timing_sha256"]
            if ref_timing is not None and timing != ref_timing:
                raise ValueError("candidate frame timing differs within shot")
            ref_timing = timing
            decoded = B.decode_delivered(ffmpeg, target, height, 144, directory, name)
            identity = [shot["segment_identity"], decoded, timing, presentation_sha]
            group_key = (decoded, timing, presentation_sha)
            groups.setdefault(group_key, {"identity": identity, "cells": [], "file": target, "probe": probe})["cells"].append(name)
            cell.update(probe=probe, decoded_sha256=decoded, timing_sha256=timing, presentation_sha256=presentation_sha)
        candidates = []
        ordered = sorted(groups.values(), key=lambda g: rank("candidate-labels", g["identity"]))
        for index, group in enumerate(ordered, 1):
            cid = f"c{index:02d}"
            relative = f"media/{sid}/{cid}.mp4"
            destination = session / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            digest = B.copy_verified(group["file"], destination)
            candidates.append({"id": cid, "file": relative, "sha256": digest, "decoded_sha256": group["identity"][1],
                               "timing_sha256": group["identity"][2], "presentation_sha256": presentation_sha,
                               "frames": 144, "rate": source["rate"]})
            for name in group["cells"]:
                cells[name]["candidate_id"] = cid
        initial = min(range(len(ordered)), key=lambda i: rank("initial-candidate", ordered[i]["identity"]))
        public_shot = {"id": sid, "critic_start_index": initial, "candidates": candidates}
        private_shot = {"id": sid, "source": source, "segment_identity": shot["segment_identity"], "cells": list(cells.values()),
            "provenance": {"height": height, "rate": source["rate"], "frames": 144, "window_sha": source_sha,
                "decode_command": command, "light": light, "presentation": presentation, "source_timing": shot["source_timing"]},
            "candidate_identities": {c["id"]: group["identity"] for c, group in zip(candidates, ordered)}}
        white_dir = session / "key/white" / sid
        white_dir.mkdir(parents=True, exist_ok=True)
        for name, cell in cells.items():
            cell["white_log"] = {"file": f"key/white/{sid}/{name}.log", "sha256": B.copy_verified(directory / f"{name}.white.log", white_dir / f"{name}.log")}
        A.atomic_json(checkpoint, {"pins": pins, "public": public_shot, "private": private_shot})
        public.append(public_shot); private.append(private_shot)
        raw.unlink()
        for name in cells:
            (directory / f"{name}.mp4").unlink()
        print(f"RENDERED {len(public)}/12: {sid}, {len(candidates)} unique candidates", flush=True)
    issues = A.load(ROOT / "cmake-build-director/brightness1-plan.json")["issues"]
    manifest = {"schema": 1, "experiment": protocol["experiment"], "mode": "critic_only", "protocol_sha256": PROTOCOL_SHA,
                "amendment_sha256": pins["amendment"], "issues": issues, "shots": public, "trials": []}
    A.atomic_json(session / "manifest.json", manifest)
    A.atomic_json(session / "key/render.json", {"schema": 1, "protocol_sha256": PROTOCOL_SHA, "amendment_sha256": pins["amendment"],
                                               "manifest_sha256": A.sha(session / "manifest.json"), "pins": pins, "shots": private})
    for src, name in ((PROTOCOL, "protocol.json"), (work / "source-colour-amendment.json", "source-colour-amendment.json"),
                      (work / "cohort.json", "cohort.json"), (work / "models.json", "models.json")):
        B.copy_verified(src, session / "key" / name)
    print("MEDIA COMPLETE; not yet review-ready (measurements/predictions still required)", flush=True)


def analysis_decode(ffmpeg, path, role, geometry, start, crop, directory, name):
    width, height = geometry
    filters = (["crop=" + ":".join(map(str, crop))] if crop else [])
    matrix = "bt709" if role == "sdr" else "bt2020"
    filters += [f"scale={width}:{height}:flags=lanczos+accurate_rnd+full_chroma_int+bitexact:in_color_matrix={matrix}:in_range=tv:out_range=pc", "format=rgb48le"]
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-hwaccel", "none", "-threads", "2",
        "-ss", f"{start:.3f}", "-i", str(path), "-map", "0:v:0", "-an", "-sn", "-filter_threads", "1", "-vf", ",".join(filters),
        "-frames:v", "144" if role == "sdr" else "145", "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb48le", "pipe:1"]
    raw = directory / (name + ".rgb48")
    raw_decode(command, raw, 144 * width * height * 6)
    return np.memmap(raw, dtype="<u2", mode="r", shape=(144, height, width, 3)), command


def measure(work, ffmpeg):
    session = work / "session"
    check_no_ratings(session)
    model_path = session / "key/models.json"
    models, render = A.load(model_path), A.load(session / "key/render.json")
    manifest = A.load(session / "manifest.json")
    frozen_model_sha = A.sha(model_path)
    if A.sha(session / "key/cohort.json") != models["cohort_sha256"]:
        raise ValueError("model/source cohort binding mismatch")
    feature_path = session / "key/features.json"
    prediction_path = session / "key/predictions.json"
    if feature_path.exists() or prediction_path.exists():
        raise ValueError("measurement output already exists; refusing silent rerun")
    all_features, predictions = {}, []
    with threadpool_limits(limits=1):
        for ordinal, shot in enumerate(manifest["shots"], 1):
            sid = shot["id"]
            private = next(s for s in render["shots"] if s["id"] == sid)
            source, provenance = private["source"], private["provenance"]
            source_stat = Path(source["path"]).stat()
            expected_stat = (source["source_size"], source["source_mtime_ns"])
            if (source_stat.st_size, source_stat.st_mtime_ns) != expected_stat:
                raise ValueError("bound source changed before feature measurement")
            with tempfile.TemporaryDirectory(dir=work, prefix="source-replay-") as replay_dir:
                replay_raw = Path(replay_dir) / "source.raw"
                raw_decode(provenance["decode_command"], replay_raw, 144 * 1920 * provenance["height"] * 6)
                if A.sha(replay_raw) != provenance["window_sha"]:
                    raise ValueError("SDR source window differs from the rendered stimulus reference")
            width, height = 640, 2 * round(provenance["height"] * 640 / 1920 / 2)
            checkpoint = work / "measurements" / f"{sid}.json"
            checkpoint.parent.mkdir(exist_ok=True)
            pins = {"models": frozen_model_sha, "manifest": A.sha(session / "manifest.json"), "render": A.sha(session / "key/render.json"),
                    "code": A.sha(__file__), "loupe": A.sha(L.__file__), "diagnostics": A.sha(A.__file__), "ffmpeg": A.sha(ffmpeg)}
            if checkpoint.exists():
                saved = A.load(checkpoint)
                if saved["pins"] != pins:
                    raise ValueError("measurement checkpoint inputs changed")
                rows = saved["candidates"]
            else:
                maps, commands = {}, {}
                rows = {c["id"]: {"frame_vectors": [], "availability": [], "frame_diagnostics": [], "frame_pixel_sha256": []} for c in shot["candidates"]}
                with tempfile.TemporaryDirectory(dir=work, prefix="measure-") as temporary:
                    try:
                        directory = Path(temporary)
                        maps["source"], commands["source"] = analysis_decode(ffmpeg, source["path"], "sdr", (width, height), source["start"], source["crop"], directory, "source")
                        for candidate in shot["candidates"]:
                            if A.sha(session / candidate["file"]) != candidate["sha256"]:
                                raise ValueError("rendered candidate changed")
                            maps[candidate["id"]], commands[candidate["id"]] = analysis_decode(ffmpeg, session / candidate["file"], "hdr", (width, height), 0, None, directory, candidate["id"])
                        source_hashes = []
                        for frame in range(144):
                            ref = L.sdr_to_linear(maps["source"][frame])
                            masks = L.regions(ref)
                            source_hashes.append(hashlib.sha256(maps["source"][frame]).hexdigest())
                            cache = {}
                            for cid, row in rows.items():
                                pixels = maps[cid][frame]
                                pixel_sha = hashlib.sha256(pixels).hexdigest()
                                if pixel_sha not in cache:
                                    linear = L.hdr_to_linear(pixels)
                                    vector = L.feature_vector(linear, ref, masks)
                                    diag = A.diagnostics(linear, ref, masks)
                                    avail = AC.available(diag["coverage"])
                                    if not np.isfinite(vector).all():
                                        raise ValueError("nonfinite measured features")
                                    cache[pixel_sha] = (vector.tolist(), [avail[n] for n in L.FEAT_NAMES], diag)
                                vector, avail, diag = cache[pixel_sha]
                                row["frame_vectors"].append(vector); row["availability"].append(avail)
                                row["frame_diagnostics"].append(diag); row["frame_pixel_sha256"].append(pixel_sha)
                    finally:
                        for array in maps.values():
                            array._mmap.close()
                A.atomic_json(checkpoint, {"pins": pins, "geometry": [width, height], "decode_commands": commands,
                                          "source_frame_hashes": source_hashes, "candidates": rows})
            source_after = Path(source["path"]).stat()
            if (source_after.st_size, source_after.st_mtime_ns) != expected_stat:
                raise ValueError("source changed during feature measurement")
            for candidate in shot["candidates"]:
                cid = candidate["id"]
                row = rows[cid]
                x = np.asarray(row["frame_vectors"])[None, :, :]
                availability = np.asarray(row["availability"], dtype=bool)[None, :, :]
                if x.shape != (1, 144, 17):
                    raise ValueError("full-shot feature coverage incomplete")
                token = f"{sid}/{cid}"
                all_features[token] = {"shot_id": sid, "candidate_id": cid, "title_group": source["title_group"], "file": candidate["file"],
                                       "sha256": candidate["sha256"], "geometry": [width, height], **row}
                scores = {}
                for name, model in models["models"].items():
                    if model["kind"] == "constant":
                        logit = model["logit"]
                    else:
                        representation = model["representation"]
                        statistics = ["valid_mean", "valid_min", "valid_max", "valid_fraction"] if representation == "dense_extrema" else ["valid_mean", "valid_fraction"]
                        offsets = [0, 48, 96] if representation == "sparse_mean" else list(range(144))
                        features, columns = M.aggregate(x, availability, list(L.FEAT_NAMES), statistics, offsets)
                        if columns != model["columns"]:
                            raise ValueError("measurement/frozen model column mismatch")
                        logit = float(MODELS.score(model, features)[0])
                    probability = float(1 / (1 + np.exp(-logit))) if logit >= 0 else float(np.exp(logit) / (1 + np.exp(logit)))
                    scores[name] = {"logit": logit, "probability": probability}
                predictions.append({"id": token, "shot_id": sid, "candidate_id": cid, "title_group": source["title_group"],
                                    "file": candidate["file"], "sha256": candidate["sha256"], "scores": scores})
            print(f"MEASURED {ordinal}/12: {sid}, 144 aligned frames; predictions retained privately", flush=True)
    if A.sha(model_path) != frozen_model_sha:
        raise ValueError("models changed during fresh measurement")
    A.atomic_json(feature_path, {"schema": 1, "protocol_sha256": PROTOCOL_SHA, "manifest_sha256": A.sha(session / "manifest.json"),
                                "models_sha256": frozen_model_sha, "feature_names": list(L.FEAT_NAMES), "candidates": all_features})
    A.atomic_json(prediction_path, {"schema": 1, "experiment": manifest["experiment"], "protocol_sha256": PROTOCOL_SHA,
        "amendment_sha256": manifest["amendment_sha256"], "manifest_sha256": A.sha(session / "manifest.json"),
        "models_sha256": frozen_model_sha, "features_sha256": A.sha(feature_path), "candidates": predictions})
    print("ALL PREDICTIONS SEALED LOCALLY; human ratings remain absent", flush=True)


def publish(work, output):
    session = work / "session"
    check_no_ratings(session)
    if output.exists():
        raise ValueError("review destination exists; refuse overwrite")
    manifest = A.load(session / "manifest.json")
    predictions = A.load(session / "key/predictions.json")
    universe = {f"{s['id']}/{c['id']}": c for s in manifest["shots"] for c in s["candidates"]}
    if len(manifest["shots"]) != 12 or len(universe) != len(predictions["candidates"]) or set(universe) != {r["id"] for r in predictions["candidates"]}:
        raise ValueError("prediction coverage incomplete")
    for row in predictions["candidates"]:
        if row["sha256"] != universe[row["id"]]["sha256"] or A.sha(session / row["file"]) != row["sha256"]:
            raise ValueError("candidate/prediction/media identity mismatch")
        expected_procedures = {*MODELS.PROCEDURES, "old_training_prevalence_constant"}
        if set(row["scores"]) != expected_procedures:
            raise ValueError("sealed prediction procedure set mismatch")
        for score in row["scores"].values():
            z, p = score["logit"], score["probability"]
            expected_p = float(1 / (1 + np.exp(-z))) if z >= 0 else float(np.exp(z) / (1 + np.exp(z)))
            if not np.isfinite(z) or not np.isfinite(p) or abs(p - expected_p) > 1e-12:
                raise ValueError("invalid pre-review logit/probability")
    receipt = {"schema": 1, "experiment": manifest["experiment"], "protocol_sha256": PROTOCOL_SHA,
        "amendment_sha256": manifest["amendment_sha256"], "manifest_sha256": A.sha(session / "manifest.json"),
        "cohort_sha256": A.sha(session / "key/cohort.json"), "models_sha256": A.sha(session / "key/models.json"),
        "render_sha256": A.sha(session / "key/render.json"), "features_sha256": A.sha(session / "key/features.json"),
        "predictions_sha256": A.sha(session / "key/predictions.json"),
        "review_code_sha256": {name: A.sha(Path(__file__).with_name(name)) for name in ("brightness2_review.py", "brightness2_review.lua")},
        "analysis_code_sha256": A.sha(Path(__file__).with_name("brightness2_analyze.py")),
        "sealed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "ratings_rows_at_seal": 0}
    if any(predictions[field] != receipt[field] for field in ("manifest_sha256", "models_sha256", "features_sha256")):
        raise ValueError("prediction receipt bindings inconsistent")
    A.atomic_json(session / "key/freeze-receipt.json", receipt)
    verification = {"schema": 1, "status": "passed", "experiment": manifest["experiment"], "mode": "critic_only",
        "manifest_sha256": receipt["manifest_sha256"], "protocol_sha256": PROTOCOL_SHA, "amendment_sha256": manifest["amendment_sha256"],
        "counts": {"shots": 12, "candidates": len(universe), "trials": 0},
        "freeze_receipt_sha256": A.sha(session / "key/freeze-receipt.json"), "predictions_sha256": receipt["predictions_sha256"],
        "models_sha256": receipt["models_sha256"], "problems": []}
    A.atomic_json(session / "verification.json", verification)
    REVIEW.load_session(session)
    for path in sorted(session.rglob("*")):
        if path.is_file():
            destination = output / path.relative_to(session)
            destination.parent.mkdir(parents=True, exist_ok=True)
            B.copy_verified(path, destination)
    (output / "ratings").mkdir(exist_ok=True)
    REVIEW.load_session(output)
    print(f"READY: {len(universe)} usability judgments; no preference trials. Session={output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "measure", "publish"))
    parser.add_argument("--work", type=Path, default=ROOT / "cmake-build-director/brightness2-validation")
    parser.add_argument("--output", type=Path, default=Path("G:/state-aware/brightness2"))
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe")
    parser.add_argument("--stream")
    args = parser.parse_args()
    if args.stage == "render":
        if not args.ffprobe or not args.stream:
            parser.error("render requires --ffprobe and --stream")
        render(args.work, args.ffmpeg, args.ffprobe, args.stream)
    elif args.stage == "measure":
        measure(args.work, args.ffmpeg)
    else:
        publish(args.work, args.output)


if __name__ == "__main__":
    main()
