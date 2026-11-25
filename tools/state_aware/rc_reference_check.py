import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

import rc_calibrate as C
from rc_p010_stream import P010HashStream


def sample_identity(encoded, expected, width, height, count, decoder):
    command = [decoder, "-v", "error", "-nostdin", "-threads", "1", "-i", encoded,
               "-map", "0:v:0", "-pix_fmt", "p010le", "-threads", "1", "-f", "rawvideo", "-"]
    digest, size = hashlib.sha256(), 0
    with subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            while payload := process.stdout.read(1024**2):
                digest.update(payload)
                size += len(payload)
            message = process.stderr.read().decode(errors="replace")
            if process.wait():
                raise RuntimeError(message)
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
            process.wait()
            process.stderr.close()
    if size != count * width * height * 3 or size != expected["bytes"]:
        raise ValueError("coded native frame coverage mismatch")
    return {"frames": count, "bytes": size, "native_sha256": expected["sha256"],
            "decoded_sha256": digest.hexdigest(), "samples_equal": digest.hexdigest() == expected["sha256"],
            "command": list(map(str, command))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--ceilings", default="500,1000,2000")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=C.ROOT / "cmake-build-director/rc-v1/phase2")
    parser.add_argument("--stage", choices=("all", "render", "validate"), default="all")
    parser.add_argument("--reserve-bytes", type=int)
    args = parser.parse_args()
    root = args.root
    manifest = json.loads((root / "manifest.json").read_text())
    source = next(s for s in manifest["sources"] if s["name"] == args.source)
    ceilings = [float(s) for s in args.ceilings.split(",")]
    if any(not np.isfinite(h) or h < 500 or h > 2000 for h in ceilings):
        raise ValueError("ceiling outside candidate domain")
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    if args.stage != "validate" and any(work.iterdir()):
        raise ValueError("use a fresh evidence directory for rendering")
    observed = C.rows(root / args.source / "analysis")
    flags = np.loadtxt(root / args.source / "flags.txt", dtype=int, ndmin=2).tolist()
    if len(observed) != len(flags):
        raise ValueError("analysis timeline coverage mismatch")
    width = source["width"]
    cw, ch, _, _ = source["crop"]
    height = round(ch * width / cw / 2) * 2
    reserve = args.reserve_bytes if args.reserve_bytes is not None else len(observed) * width * height * 3 + 2 * 1024**3
    if reserve < 2 * 1024**3:
        raise ValueError("disk reservation must cover at least 2 GiB")
    if args.stage != "validate" and shutil.disk_usage(work).free < reserve:
        raise RuntimeError("insufficient reference-delivery disk headroom")
    sdk = C.ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin"
    decoder, ffprobe = sdk / "ffmpeg.exe", sdk / "ffprobe.exe"
    protocol = {"schema": "rc-native-reference-check/4", "scope": "declared calibration source/window; not model qualification",
                "source": source, "ceilings": ceilings, "profile": "rc-lossless-left/1",
                "renderer_sha256": C.sha(C.BIN / "state_aware_gpu.exe"), "decoder_sha256": C.sha(decoder),
                "checker_sha256": C.sha(__file__), "calibration_helper_sha256": C.sha(C.__file__),
                "stream_helper_sha256": C.sha(Path(__file__).with_name("rc_p010_stream.py")),
                "decoder_libraries": {p.name: C.sha(p) for p in sorted(sdk.glob("*.dll"))},
                "analysis_sha256": C.sha(root / args.source / "analysis.jsonl"),
                "timeline_sha256": C.sha(root / args.source / "flags.txt"),
                "decoder_contract": "explicit hpos0/vpos128 Lanczos accurate_rnd full_chroma_int bitexact GBR16 /65280 ST2084",
                "gate": "all frames and exact native coded samples; channel/Y<=H; no encoded overshoot tolerance",
                "guard": "eight steps; target0.97H; radius12; ray-only; no encode feedback",
                "disk_reservation_bytes": reserve,
                "performance_qualified": False}
    if args.stage == "validate":
        if json.loads((work / "protocol.json").read_text()) != protocol:
            raise ValueError("reference validation protocol or identity changed")
    else:
        (work / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    rows = []
    for ceiling in ceilings:
        case = work / f"h-{ceiling:g}"
        prefix = case / "reference"
        plan = case / "reference.plan"
        encoded = prefix.with_suffix(".mkv")
        if args.stage != "validate":
            case.mkdir()
            C.plan(plan, source, observed, flags, [[1, 1]] * len(observed), ceiling=ceiling)
            with P010HashStream() as stream:
                command = [C.BIN / "state_aware_gpu.exe", "--input", source["path"], "--output", encoded,
                           "--width", width, "--crop", ":".join(map(str, source["crop"])), "--rc-plan", plan,
                           "--rc-observe", prefix, "--rc-reference-delivery", "--dump-p010", stream.path]
                native_run = C.run(command, case / "render.log", timeout=600)
                packed = stream.finish(len(observed) * width * height * 3)
            (case / "packed.json").write_text(json.dumps(packed, indent=2) + "\n")
            native = next(json.loads(s) for s in reversed(native_run.stdout.splitlines()) if s.startswith("{"))
            receipt = {"native": native, "command": list(map(str, command)), "encoded_sha256": C.sha(encoded),
                       "packed_sha256": packed["sha256"], "plan_sha256": C.sha(plan),
                       "observations_sha256": C.sha(prefix.with_suffix(".jsonl"))}
            (case / "native.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(json.dumps({"checkpoint": "native", "ceiling": ceiling, "frames": native["frames"], "packed_sha256": packed["sha256"]}), flush=True)
        else:
            packed = json.loads((case / "packed.json").read_text())
            receipt = json.loads((case / "native.json").read_text())
            native = receipt["native"]
            if (receipt["encoded_sha256"] != C.sha(encoded) or receipt["plan_sha256"] != C.sha(plan) or
                    receipt["packed_sha256"] != packed["sha256"] or
                    receipt["observations_sha256"] != C.sha(prefix.with_suffix(".jsonl"))):
                raise ValueError("reference artifact changed after native checkpoint")
        records = C.rows(prefix)
        if [r["pts"] for r in records] != [r["pts"] for r in observed] or native["frames"] != len(observed):
            raise ValueError("native reference PTS/frame coverage mismatch")
        if native["delivery_profile"] != protocol["profile"] or any(not r["delivery_emitted"] for r in records):
            raise ValueError("native reference delivery profile mismatch")
        if args.stage == "render":
            continue
        identity_file = case / "sample-identity.json"
        if identity_file.exists():
            checkpoint = json.loads(identity_file.read_text())
            if checkpoint["encoded_sha256"] != receipt["encoded_sha256"]:
                raise ValueError("coded-sample checkpoint belongs to another encoded artifact")
            identity = checkpoint["result"]
        else:
            identity = sample_identity(encoded, packed, width, height, native["frames"], decoder)
            identity_file.write_text(json.dumps({"encoded_sha256": receipt["encoded_sha256"], "result": identity}, indent=2) + "\n")
            print(json.dumps({"checkpoint": "sample_identity", "ceiling": ceiling, **identity}), flush=True)
        if identity["native_sha256"] != packed["sha256"]:
            raise ValueError("coded-sample checkpoint belongs to another native stream")
        bounds_file = case / "decoded-bounds.json"
        if bounds_file.exists():
            checkpoint = json.loads(bounds_file.read_text())
            if checkpoint["encoded_sha256"] != receipt["encoded_sha256"]:
                raise ValueError("decoded-bound checkpoint belongs to another encoded artifact")
            bounds = checkpoint["result"]
        else:
            bounds = C.decoded_bounds(encoded, width, height, 0, decoder=decoder)
            bounds_file.write_text(json.dumps({"encoded_sha256": receipt["encoded_sha256"], "result": bounds}, indent=2) + "\n")
            print(json.dumps({"checkpoint": "decoded_bounds", "ceiling": ceiling, **bounds}), flush=True)
        info = C.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", encoded],
                     case / "metadata.log")
        metadata = json.loads(info.stdout)["streams"][0]
        tags = {"codec_name": "hevc", "profile": "Main 10", "pix_fmt": "yuv420p10le", "color_range": "tv",
                "color_space": "bt2020nc", "color_transfer": "smpte2084", "color_primaries": "bt2020", "chroma_location": "left"}
        tag_match = all(metadata.get(key) == value for key, value in tags.items())
        passed = (identity["samples_equal"] and bounds["decoded_frames"] == native["frames"] and
                  bounds["decoded_max_channel"] <= ceiling and bounds["decoded_max_y"] <= ceiling and tag_match)
        row = {"ceiling": ceiling, "native": native, "sample_identity": identity, "decoded": bounds,
               "metadata": {key: metadata.get(key) for key in tags}, "metadata_pass": tag_match, "passes": passed,
               "mean_guard_loss_nits": float(np.mean([r["encoding_mean_loss_nits"] for r in records])),
               "max_native_reconstructed_channel": max(r["reconstructed_max_channel"] for r in records),
               "encoded_bytes": encoded.stat().st_size, "encoded_sha256": receipt["encoded_sha256"],
               "packed_sha256": packed["sha256"], "plan_sha256": receipt["plan_sha256"], "command": receipt["command"]}
        rows.append(row)
        (work / "results.json").write_text(json.dumps({"protocol": protocol, "rows": rows}, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        if not passed:
            raise AssertionError("native reference-delivery gate failed; do not continue to training")


if __name__ == "__main__":
    main()
