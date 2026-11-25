import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_preservation as P


def stream(path, width, height):
    command=["ffmpeg","-v","error","-nostdin","-threads","1","-i",str(path),"-map","0:v:0",
             "-vf","scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:in_h_chr_pos=0:in_v_chr_pos=128:flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le",
             "-fps_mode","passthrough","-threads","1","-f","rawvideo","-"]
    return subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)


def measure(ref, out, frame, previous=None):
    diff = 1023 * np.abs(out - ref)
    ref_rgb = C.pq_decode(np.clip(ref, 0, 1))
    out_rgb = C.pq_decode(np.clip(out, 0, 1))
    ref_y = np.einsum("c,cyx->yx", C.W, ref_rgb)
    out_y = np.einsum("c,cyx->yx", C.W, out_rgb)
    delta = out_y - ref_y
    masks = {"shadow": ref_y < 40, "midtone": (ref_y >= 70) & (ref_y <= 150), "highlight": ref_y > 300}
    row = {"frame": frame, "pq_mae": float(diff.mean()), "pq_p95": float(np.quantile(diff, .95)),
           "pq_max": float(diff.max()), "mean_nits_guard_minus_ref": float(delta.mean()),
           "temporal_residual_step_nits": None, "measurement_schema": P.SCHEMA,
           "colour": P.colour(ref_rgb, ref_rgb, out_rgb), "structure": P.structure(ref_y, ref_y, out_y),
           "Y_error_nits": P.stats(delta)}
    for name, mask in masks.items():
        row[f"{name}_mean_nits"] = float(delta[mask].mean()) if mask.any() else None
    if previous is not None:
        row["temporal_residual_step_nits"] = float(np.mean(np.abs(delta - previous)))
    return row, delta


def paired_frames(left, right, width, height):
    frame_bytes = width * height * 6
    while True:
        a, b = left.read(frame_bytes), right.read(frame_bytes)
        if not a and not b:
            return
        if len(a) != frame_bytes or len(b) != frame_bytes:
            raise RuntimeError("different or partial decoded frame count")
        yield tuple(np.frombuffer(data, "<u2").reshape(3, height, width)[[2, 0, 1]].astype(np.float64) / 65280
                    for data in (a, b))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=C.ROOT/"cmake-build-director/rc-v1/phase2/minecraft/native-guard-clip/target-500-hpos-128")
    parser.add_argument("--reference",type=Path,default=None)
    parser.add_argument("--guarded",type=Path,default=None)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-frames", type=int)
    args=parser.parse_args();reference=args.reference or args.work/"reference.mkv";guarded=args.guarded or args.work/"guarded.mkv";width,height=1920,1036
    left, right = stream(reference, width, height), stream(guarded, width, height)
    rows, previous = [], None
    try:
        for ref, out in paired_frames(left.stdout, right.stdout, width, height):
            row, previous = measure(ref, out, len(rows), previous)
            rows.append(row)
        for process in (left, right):
            error = process.stderr.read().decode(errors="replace")
            if process.wait():
                raise RuntimeError(error)
        if not rows or (args.expected_frames is not None and len(rows) != args.expected_frames):
            raise RuntimeError("decoded frame coverage mismatch")
    finally:
        for process in (left, right):
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
            process.wait()
            process.stderr.close()
    result={"schema":"rc-guard-quality/4", "scope":"retained full-window guard versus unguarded reference; not a preference or RC gate",
            "measurement_sha256":C.sha(P.__file__),
            "decode":"production-left Lanczos GBR16 /65280; ST2084 to linear BT.2020 nits", "motion_compensated":False,
            "reference_sha256":C.sha(reference),"guarded_sha256":C.sha(guarded),"frames":len(rows),
            "summary":{"pq_mae":float(np.mean([r["pq_mae"] for r in rows])),"pq_p95_max":float(max(r["pq_p95"] for r in rows)),
                       "pq_max_max":float(max(r["pq_max"] for r in rows)),
                       "temporal_residual_step_max_nits":float(max(r["temporal_residual_step_nits"] or 0 for r in rows)),
                       "structure_error_rms_pq_max":max(r["structure"]["all"]["residual_error_pq"]["rms"] for r in rows),
                       "chroma_ratio_error_mae_max":max((r["colour"]["chroma_ratio_error"]["mae"] for r in rows if r["colour"]["chroma_ratio_error"]["count"]), default=None)},
            "rows":rows}
    output = args.output or args.work / "quality-preservation-v4.json"
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");print(json.dumps(result["summary"]))


if __name__=="__main__":main()
