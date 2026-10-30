import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import metrics as M
import calib2_preflight as P2
import render_ab as R
import stages as S

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "cmake-build-director/bin/Release"
CHAIN = BIN / "state_aware_chain.exe"
MODEL = ROOT / "ext/pycode/models/face_detection_yunet_2023mar.onnx"
OUT = Path("G:/state-aware/slider1/preflight16.json")
W = 1920

def decode_frame(shot):
    cw, ch, cx, cy = shot["crop"]
    h = int(round(ch * W / cw / 2)) * 2
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{shot['start']:.3f}",
           "-i", shot["path"], "-map", "0:v:0", "-frames:v", "1", "-vf",
           f"crop={cw}:{ch}:{cx}:{cy},scale={W}:{h}:flags=lanczos+accurate_rnd+full_chroma_int+bitexact",
           "-f", "rawvideo", "-pix_fmt", "gbrp16le", "pipe:1"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    assert len(raw) == W * h * 3 * 2, (shot["shot_id"], len(raw))
    g, b, r = np.frombuffer(raw, "<u2").reshape(3, h, W).astype(np.float64)
    enc = np.stack([r, g, b], -1) / S.SWSCALE_FULL_SCALE
    return np.clip((np.clip(enc, 0, 1) ** 2.4) @ P2.M709.T, 0, 1), h

def render(linear, look, tmp):
    ipath, opath = tmp / "in.f32", tmp / f"out.f32"
    linear.transpose(2, 0, 1).astype("<f4").tofile(ipath)
    h, w, _ = linear.shape
    cmd = [str(CHAIN), "--input", str(ipath), "--width", str(w), "--height", str(h),
           "--order", "J>V", "--gain", "1.6", "--look", str(look), "--output", str(opath)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return np.frombuffer(opath.read_bytes(), "<f4").reshape(3, h, w).transpose(1, 2, 0).astype(np.float64)

def skin_drift(source, base, cand, det):
    img8 = np.clip(source * 255.0 + 0.5, 0, 255).astype(np.uint8)
    small = cv2.resize(img8[:, :, ::-1], (640, 640), interpolation=cv2.INTER_LINEAR)
    _, faces = det.detect(small)
    if faces is None or len(faces) == 0:
        return {"faces": 0}
    H, Wd, _ = source.shape
    sx, sy = Wd / 640.0, H / 640.0
    drifts = []
    for f in faces:
        x0, y0 = int(max(f[0] * sx, 0)), int(max(f[1] * sy, 0))
        x1, y1 = int(min((f[0] + f[2]) * sx, Wd)), int(min((f[1] + f[3]) * sy, H))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        for arr, tag in ((base, "b"), (cand, "c")):
            pass
        ub, uc = M.uv(base[y0:y1, x0:x1]) - M.D65_UV, M.uv(cand[y0:y1, x0:x1]) - M.D65_UV
        ang = np.abs((np.degrees(np.arctan2(ub[..., 1], ub[..., 0]) - np.arctan2(uc[..., 1], uc[..., 0])) + 180) % 360 - 180)
        mag = np.hypot(uc[..., 0], uc[..., 1]) / np.maximum(np.hypot(ub[..., 0], ub[..., 1]), 1e-9)
        yy = cand[y0:y1, x0:x1] @ M.WGT
        m = yy > 1.0
        if m.any():
            drifts.append((float(np.percentile(ang[m], 95)), float(np.median(mag[m])), int(m.sum())))
    if not drifts:
        return {"faces": int(len(faces)), "used": 0}
    return {"faces": int(len(faces)), "used": len(drifts),
            "hue_p95_deg": max(d[0] for d in drifts), "chroma_ratio": float(np.median([d[1] for d in drifts]))}

def main():
    shots = json.load(open("G:/state-aware/slider1/shots.json"))
    det = cv2.FaceDetectorYN.create(str(MODEL), "", (640, 640), 0.6, 0.3, 5000)
    recs = []
    for s in shots:
        lin, h = decode_frame(s)
        with tempfile.TemporaryDirectory(prefix="pre16-") as t:
            tmp = Path(t)
            b16 = render(lin, 1.25, tmp)
            c16 = render(lin, 1.6, tmp)
        sc = P2.score(lin, b16, c16)
        sk = skin_drift(lin, b16, c16, det)
        rec = {"shot": s["shot_id"], "title": s["title"],
               "apl_ratio": sc["apl_ratio"], "outside_p3": sc["outside_p3"], "outside_2020": sc["outside_2020"],
               "max_channel_nits": sc["max_channel_nits"],
               "hue_p95": sc["weighted_direction_change_degrees"], "uv_hue": sc["cie_uv_hue_change_degrees"],
               "skin": sk}
        recs.append(rec)
        OUT.write_text(json.dumps(recs, indent=1))
        print(json.dumps({"shot": s["shot_id"], "apl": round(sc["apl_ratio"] or -1, 4),
                          "out2020": round(sc["outside_2020"], 5), "outp3": round(sc["outside_p3"], 5),
                          "hue_p95": sc["weighted_direction_change_degrees"],
                          "maxnits": round(sc["max_channel_nits"], 1), "skin": sk}), flush=True)
    viol = [r for r in recs if (r["apl_ratio"] or 0) > 1.1 + 1e-9 or r["outside_2020"] > 1e-3]
    print("VIOLATIONS:", [v["shot"] for v in viol] or "none")

if __name__ == "__main__":
    main()
