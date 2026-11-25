import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("pattern", "worst"), required=True)
    args = parser.parse_args()
    root = C.ROOT / "cmake-build-director/rc-v1/phase2"
    panel = root / "preservation-panel"
    work = panel / f"capture-{args.case}"
    work.mkdir()
    if shutil.disk_usage(work).free < 2 * 1024**3:
        raise RuntimeError("insufficient capture headroom")
    protocol = {"schema": "rc-preservation-capture/1", "panel_sha256": C.sha(panel / "manifest.json"),
                "renderer_sha256": C.sha(C.BIN / "state_aware_gpu.exe"), "checker_sha256": C.sha(__file__),
                "case": args.case, "scope": "missing stage acquisition only, no parameter search"}
    (work / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    receipts = []
    if args.case == "pattern":
        source = next(s for s in json.loads((root / "manifest.json").read_text())["sources"] if s["name"] == "moving_pattern")
        previous = root / "analytic-compare-r2-moving_pattern"
        for name in ("reference_moments", "source_moments", "fixed_J156"):
            old = previous / f"{name if name != 'fixed_J156' else 'reference_moments'}-u050"
            lines = old.with_suffix(".plan").read_text().splitlines()
            if name == "fixed_J156":
                lines[2:] = [" ".join([*line.split()[:-1], str((1.56-1)/.6)]) for line in lines[2:]]
            prefix = work / name
            prefix.with_suffix(".plan").write_text("\n".join(lines)+"\n")
            rows, native = C.render(source, prefix, prefix.with_suffix(".plan"), 6, True)
            retained = C.rows(old)
            if [r["pts"] for r in rows] != [r["pts"] for r in retained]:
                raise ValueError("pattern capture timeline changed")
            if name != "fixed_J156" and rows != retained:
                raise ValueError("capture instrumentation changed retained native observations")
            images = C.captures(prefix.with_suffix(".stages"), 640, 360)
            if images["pts"].tolist() != [rows[i]["pts"] for i in (0, 6, 12)]:
                raise ValueError("pattern sample coverage mismatch")
            del images
            receipts.append({"name": name, "native": native, "capture_sha256": C.sha(prefix.with_suffix(".stages")),
                             "plan_sha256": C.sha(prefix.with_suffix(".plan")), "observations_sha256": C.sha(prefix.with_suffix(".jsonl")),
                             "retained_observations_equal": name != "fixed_J156"})
            (work / "receipts.json").write_text(json.dumps(receipts, indent=2)+"\n")
    else:
        source = json.loads((root / "full-title/manifest.json").read_text())["sources"][0]
        previous = root / "native-reference-full-title-r2/h-1000"
        retained = C.rows(previous / "reference")
        first, end = 2566, 2569
        lines = (previous / "reference.plan").read_text().splitlines()
        header = lines[0].split()
        header[10], header[11] = str(retained[first]["pts"]), str(end)
        prefix = work / "reference"
        prefix.with_suffix(".plan").write_text("\n".join([" ".join(header), *lines[1:2+end]])+"\n")
        command = [C.BIN / "state_aware_gpu.exe", "--input", source["path"], "--output", prefix.with_suffix(".mkv"),
                   "--width", source["width"], "--crop", ":".join(map(str, source["crop"])), "--rc-plan", prefix.with_suffix(".plan"),
                   "--rc-observe", prefix, "--rc-reference-delivery", "--rc-dump-every", 1, "--rc-dump-first", first,
                   "--rc-dump-count", end-first, "--dump-p010", prefix.with_suffix(".p010")]
        native_run = C.run(command, work / "render.log", timeout=600)
        native = next(json.loads(s) for s in reversed(native_run.stdout.splitlines()) if s.startswith("{"))
        rows = C.rows(prefix)
        keys = ("pts", "cut", "flash", "endpoint", "detail", "amplitude", "history", "white", "face_count", "face_coverage", "source_mean", "source_m5", "output_mean")
        if len(rows) != end or any(a[key] != b[key] for a, b in zip(rows, retained) for key in keys):
            raise ValueError("worst-frame original process state changed")
        width, height = native["width"], native["height"]
        images = C.captures(prefix.with_suffix(".stages"), width, height)
        if images["pts"].tolist() != [r["pts"] for r in retained[first:end]]:
            raise ValueError("worst-frame capture coverage mismatch")
        del images
        decoder = C.ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe"
        packed = work / "retained.p010"
        C.run([decoder, "-v", "error", "-nostdin", "-threads", 1, "-i", previous / "reference.mkv", "-map", "0:v:0",
               "-vf", f"trim=start_frame={first}:end_frame={end}", "-frames:v", end-first, "-fps_mode", "passthrough",
               "-pix_fmt", "p010le", "-threads", 1, "-f", "rawvideo", packed], work / "retained-decode.log", timeout=600)
        if packed.stat().st_size != (end-first)*width*height*3 or C.sha(packed) != C.sha(prefix.with_suffix(".p010")):
            raise ValueError("worst-frame native output differs from retained coded samples")
        features = prefix.with_suffix(".features")
        digest = hashlib.sha256()
        remaining = features.stat().st_size
        with (root / "full-title/minecraft_full/analysis.features").open("rb") as stream:
            while remaining:
                payload = stream.read(min(1024**2, remaining))
                if not payload:
                    raise ValueError("retained source feature coverage is incomplete")
                digest.update(payload)
                remaining -= len(payload)
        if digest.hexdigest() != C.sha(features):
            raise ValueError("source features changed during selective capture")
        receipt = {"native": native, "command": list(map(str, command)), "state_frames_equal": end,
                   "selected_native_frames": [first, first+1, first+2], "native_p010_equal_retained": True,
                   "native_p010_sha256": C.sha(packed), "source_features_sha256": digest.hexdigest(),
                   "capture_sha256": C.sha(prefix.with_suffix(".stages")), "plan_sha256": C.sha(prefix.with_suffix(".plan")),
                   "observations_sha256": C.sha(prefix.with_suffix(".jsonl")), "decoder_sha256": C.sha(decoder)}
        receipts.append(receipt)
        (work / "receipts.json").write_text(json.dumps(receipts, indent=2)+"\n")
        features.unlink()
        packed.unlink()
        prefix.with_suffix(".p010").unlink()
    print(json.dumps(receipts), flush=True)


if __name__ == "__main__":
    main()
