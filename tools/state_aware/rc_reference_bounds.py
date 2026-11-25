import argparse
import json
import math
from pathlib import Path

import rc_calibrate as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--chunk", type=int, choices=(0, 1, 2), required=True)
    args = parser.parse_args()
    case = args.case
    native_protocol = json.loads((case.parent / "protocol.json").read_text())
    receipt = json.loads((case / "native.json").read_text())
    packed = json.loads((case / "packed.json").read_text())
    identity = json.loads((case / "sample-identity.json").read_text())
    native = receipt["native"]
    count, width, height = native["frames"], native["width"], native["height"]
    encoded = case / "reference.mkv"
    encoded_hash = C.sha(encoded)
    if (encoded_hash != receipt["encoded_sha256"] or encoded_hash != identity["encoded_sha256"] or
            C.sha(case / "reference.plan") != receipt["plan_sha256"] or
            C.sha(case / "reference.jsonl") != receipt["observations_sha256"]):
        raise ValueError("native reference artifact changed")
    if (not identity["result"]["samples_equal"] or
            identity["result"]["native_sha256"] != packed["sha256"] or
            identity["result"]["decoded_sha256"] != packed["sha256"] or
            identity["result"]["frames"] != count or
            packed["bytes"] != count * width * height * 3 or
            identity["result"]["bytes"] != packed["bytes"]):
        raise ValueError("incomplete or mismatched native sample identity")
    sdk = C.ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin"
    decoder = sdk / "ffmpeg.exe"
    libraries = {p.name: C.sha(p) for p in sorted(sdk.glob("*.dll"))}
    if C.sha(decoder) != native_protocol["decoder_sha256"] or libraries != native_protocol["decoder_libraries"]:
        raise ValueError("decoder changed after native sample identity check")
    ceiling = float(case.name.removeprefix("h-"))
    if ceiling not in native_protocol["ceilings"] or count < 3:
        raise ValueError("invalid native ceiling or frame coverage")
    work = case / "bounds-chunks"
    work.mkdir(exist_ok=True)
    edges = [i * count // 3 for i in range(4)]
    protocol = {"schema": "rc-chunked-bounds/1", "checker_sha256": C.sha(__file__), "reducer_sha256": C.sha(C.__file__),
                "encoded_sha256": encoded_hash, "native_protocol_sha256": C.sha(case.parent / "protocol.json"),
                "native_receipt_sha256": C.sha(case / "native.json"), "sample_identity_sha256": C.sha(case / "sample-identity.json"),
                "decoder_sha256": C.sha(decoder), "decoder_libraries": libraries, "frame_edges": edges,
                "width": width, "height": height, "ceiling": ceiling,
                "selection": "decode from frame zero; trim exact frame indices before unchanged explicit-left scale; no seeking",
                "scope": "all-frame calibration bounds; inherited native producer provenance remains as originally recorded"}
    protocol_file = work / "protocol.json"
    if protocol_file.exists():
        if json.loads(protocol_file.read_text()) != protocol:
            raise ValueError("chunked decoder protocol or input identity changed")
    else:
        protocol_file.write_text(json.dumps(protocol, indent=2) + "\n")
    path = work / f"chunk-{args.chunk}.json"
    if path.exists():
        raise ValueError("chunk already measured; do not repeat completed work")
    first, last = edges[args.chunk:args.chunk+2]
    bounds = C.decoded_bounds(encoded, width, height, 0, decoder, first, last-first)
    if any(not math.isfinite(bounds[key]) or bounds[key] < 0 for key in ("decoded_max_channel", "decoded_max_y")):
        raise ValueError("invalid decoded bound")
    row = {"protocol_sha256": C.sha(protocol_file), "first_frame": first, "end_frame": last, "decoded": bounds,
           "caps_hold": bounds["decoded_max_channel"] <= ceiling and bounds["decoded_max_y"] <= ceiling}
    path.write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row), flush=True)
    if not row["caps_hold"]:
        raise AssertionError("decoded reference cap failed")
    paths = [work / f"chunk-{index}.json" for index in range(3)]
    if not all(path.exists() for path in paths):
        return
    rows = [json.loads(path.read_text()) for path in paths]
    for index, row in enumerate(rows):
        if (row["protocol_sha256"] != C.sha(protocol_file) or row["first_frame"] != edges[index] or
                row["end_frame"] != edges[index+1] or row["decoded"]["first_frame"] != edges[index] or
                row["decoded"]["decoded_frames"] != edges[index+1]-edges[index] or not row["caps_hold"]):
            raise ValueError("chunk coverage or provenance mismatch")
    metadata = json.loads(C.run([sdk / "ffprobe.exe", "-v", "error", "-select_streams", "v:0", "-show_streams",
                                "-of", "json", encoded], work / "metadata.log").stdout)["streams"][0]
    tags = {"codec_name": "hevc", "profile": "Main 10", "pix_fmt": "yuv420p10le", "color_range": "tv",
            "color_space": "bt2020nc", "color_transfer": "smpte2084", "color_primaries": "bt2020", "chroma_location": "left"}
    metadata_pass = all(metadata.get(key) == value for key, value in tags.items())
    result = {"protocol": protocol, "rows": rows, "decoded_frames": count,
              "decoded_max_channel": max(row["decoded"]["decoded_max_channel"] for row in rows),
              "decoded_max_y": max(row["decoded"]["decoded_max_y"] for row in rows),
              "sample_identity": identity["result"], "metadata": {key: metadata.get(key) for key in tags},
              "passes": metadata_pass and all(row["caps_hold"] for row in rows)}
    (work / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("decoded_frames", "decoded_max_channel", "decoded_max_y", "passes")}), flush=True)
    if not result["passes"]:
        raise AssertionError("native reference metadata gate failed")


if __name__ == "__main__":
    main()
