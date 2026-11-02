import hashlib, json, subprocess, sys, types
from pathlib import Path
import numpy as np
import cv2
import calib_features as C
import render_ab as R
INV = Path("G:/state-aware/inventory-films.json")
SPLIT = Path("tools/state_aware/split-films.json")
OUT = Path("G:/state-aware/sd-labels-films")
WIN = OUT / "windows"
NATIVE = Path("cmake-build-director/bin/Release/calib_observe.exe")
MODEL = Path("ext/pycode/models/face_detection_yunet_2023mar.onnx")
FF = R.FFMPEG
CONF = {"order": "D>J>V", "sample_every": 6, "looks": [1.1, 1.25, 1.5]}
def slug(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]
def segs_of(src):
    cs, ce = float(src["content_start"]), float(src["content_end"])
    cuts = sorted(c for c in src.get("cuts", []) if cs < c < ce)
    merged = []
    for c in cuts:
        if merged and c - merged[-1] < 0.5:
            merged[-1] = c
        else:
            merged.append(c)
    bounds = [cs] + merged + [ce]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b - a >= 2.0]
def pick(src, n, seed):
    segs = segs_of(src)
    if not segs:
        raise C.Failure(f"{src['key']}: no segments >=2s")
    cs, ce = float(src["content_start"]), float(src["content_end"])
    rng = np.random.default_rng(seed)
    out, used = [], set()
    for i in range(n):
        lo, hi = cs + (ce - cs) * i / n, cs + (ce - cs) * (i + 1) / n
        cand = [s for s in segs if s[0] < hi and s[1] > lo and (s[0], s[1]) not in used]
        pool = cand or [s for s in segs if (s[0], s[1]) not in used] or segs
        pool = sorted(pool, key=lambda s: -(s[1] - s[0]))
        a, b = pool[0]
        used.add((a, b))
        pt = min(max((a + b) / 2 + float(rng.uniform(-0.5, 0.5)), a + 1.0), b - 1.0) if b - a > 3 else (a + b) / 2
        st = max(a, min(b - 3.0, pt - 1.0))
        out.append((round(st, 3), a, b, i))
    return [(st, a, b) for st, a, b, _ in out]
def detect_crop(src, start):
    try:
        w, h = int(src["width"]), int(src["height"])
        sw, sh = 480, max(2, int(round(480 * h / w / 2)) * 2)
        cmd = [FF, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{start + 1.0:.3f}",
               "-i", src["path"], "-map", "0:v:0", "-an", "-sn", "-frames:v", "3",
               "-vf", f"scale={sw}:{sh}:flags=bilinear,format=gray", "-f", "rawvideo", "pipe:1"]
        raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
        n = sw * sh
        if len(raw) < n:
            return list(src["crop"])
        fr = np.frombuffer(raw[:n], dtype=np.uint8).reshape(sh, sw).astype(np.float64)
        rm, cm = fr.mean(axis=1), fr.mean(axis=0)
        top = int(np.argmax(rm > 12))
        bot = int(sh - np.argmax(rm[::-1] > 12))
        lft = int(np.argmax(cm > 12))
        rgt = int(sw - np.argmax(cm[::-1] > 12))
        if bot - top < sh * 0.5 or rgt - lft < sw * 0.5:
            return list(src["crop"])
        cw = int(round(w * (rgt - lft) / sw / 2) * 2)
        ch = int(round(h * (bot - top) / sh / 2) * 2)
        cx = int(round(w * lft / sw / 2) * 2)
        cy = int(round(h * top / sh / 2) * 2)
        cx = min(max(cx, 0), w - cw)
        cy = min(max(cy, 0), h - ch)
        return [cw, ch, cx, cy]
    except Exception:
        return list(src["crop"])
def main():
    inv = json.loads(INV.read_text())
    sp = json.loads(SPLIT.read_text())
    by_key = {s["key"]: s for s in inv["sources"]}
    series_eps = {k: v for k, v in sp["series_one_title_each"].items()}
    ep_split = {}
    for sname, eps in series_eps.items():
        for e in eps:
            ep_split[e] = "train"
    def split_of(src):
        base = Path(src["path"]).name
        if base == sp["test"][0]:
            return "test"
        if any(src["key"].startswith(n) or n in src["key"] for n in sp["never_train"]):
            return "never_train"
        for v in sp["validation"].values():
            if src["key"] == v:
                return "validation"
        if src["key"] in sp["train"]:
            return "train"
        if src["key"] in ep_split:
            return ep_split[src["key"]]
        if src.get("series"):
            for sname, eps in series_eps.items():
                if src["series"] == sname.split("::")[0] or src["key"] in eps or src["key"].startswith(sname.split("::")[0].split(" (")[0]):
                    return "train"
            for sname, eps in series_eps.items():
                pre = eps[0].split("::")[0]
                if src["key"].startswith(pre) or (src.get("series") and pre.startswith(src["series"])):
                    return "train"
        return None
    seen, missing = {}, []
    for s in inv["sources"]:
        k = split_of(s)
        if k is None:
            missing.append(s["key"])
        else:
            seen.setdefault(k, []).append(s["key"])
    assert len(inv["sources"]) == 42, f"inventory {len(inv['sources'])} != 42"
    assert not missing, f"unmapped: {missing}"
    assert sum(len(v) for v in seen.values()) == 42
    print(f"split map ok: { {k: len(v) for k, v in seen.items()} }", flush=True)
    conf = dict(CONF, native_sha256=C.sha256(str(NATIVE)), model_sha256=C.sha256(str(MODEL)))
    WIN.mkdir(parents=True, exist_ok=True)
    R.FFMPEG = FF
    det = cv2.FaceDetectorYN.create(str(MODEL), "", (640, 640), 0.6, 0.3, 5000)
    meas = types.SimpleNamespace(sample_every=6, native=str(NATIVE), order="D>J>V")
    jobs = []
    for s in inv["sources"]:
        k = split_of(s)
        if k not in ("train", "validation"):
            continue
        if s["key"] in ep_split or s.get("series"):
            jobs.append((s, k, 6, True))
        else:
            jobs.append((s, k, 12, False))
    silo_n = sum(1 for s, _, n, e in jobs if e and "Silo" in s["key"]) * 6
    sev_n = sum(1 for s, _, n, e in jobs if e and "Severance" in s["key"]) * 6
    shots, total = [], sum(n for _, _, n, _ in jobs)
    done = 0
    for src, k, n, is_ep in jobs:
        seed = int.from_bytes(hashlib.sha256(src["key"].encode()).digest()[:4], "little")
        for st, a, b in pick(src, n, seed):
            if "Silo" in src["key"] and is_ep:
                wt = 12.0 / silo_n
            elif "Severance" in src["key"] and is_ep:
                wt = 12.0 / sev_n
            else:
                wt = 1.0
            crop = detect_crop(src, st)
            psrc = dict(src, crop=crop)
            pair = {"uid": f"{slug(src['key'])}_{st:.3f}", "source": psrc, "start": st, "seconds": 3.0}
            sig, ident = C.window_signature(pair, conf)
            fn = f"{slug(src['key'] + str(st))}.json"
            p = WIN / fn
            cached = json.loads(p.read_text()) if p.exists() else None
            if cached is None or cached.get("signature") != sig:
                cached = C.measure_window(pair, sig, ident, meas, det, p)
            agg = cached["aggregate"]
            shots.append({"title": src["title"], "series": src.get("series"), "episode": src["key"] if is_ep else None,
                          "key": src["key"], "start": st, "seconds": 3.0, "crop": crop, "weight": wt, "split": k,
                          "looks": agg["looks"], "face": agg["faces"]["face_fraction"]["mean"], "window": fn,
                          "seg": [a, b]})
            done += 1
            print(f"{done}/{total} {src['key'][:60]} {st:.2f} crop={crop} w={wt:.3f}", flush=True)
    shots.sort(key=lambda s: (s["key"], s["start"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps({"config": conf, "shots": shots}, indent=1))
    print(f"wrote {len(shots)} shots", flush=True)
if __name__ == "__main__":
    try:
        main()
    except (C.Failure, AssertionError, KeyError, OSError) as e:
        print(f"sample_film_shots: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
