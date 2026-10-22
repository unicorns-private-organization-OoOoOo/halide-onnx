"""SD2 label set: native-observer probe loop on train shots + perturbations + feature grids."""
import os
os.environ["SA_STREAM"] = ("C:/converter-project/halide-onnx-scene-director"
                           "/cmake-build-director/bin/Release/state_aware_stream.exe")
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

import render_ab as R
import observe as O
import stages as S

PROBE = "C:/converter-project/halide-onnx-scene-director/cmake-build-director/bin/Release/observe_probe.exe"
FPROBE = "C:/converter-project/halide-onnx-scene-director/cmake-build-director/bin/Release/features_probe.exe"
OUT = Path("G:/state-aware/sd-labels")


def render_window(source, start, seconds, height, emult, look):
    decode, _ = R.decode_command(source, start, seconds)
    size = R.WIDTH * height * 6
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        subprocess.run(decode, stdout=tmp, stderr=subprocess.DEVNULL, check=True)
        raw_path = tmp.name
    p = subprocess.Popen([R.STREAM, str(R.WIDTH), str(height), "D>J>F", "1.6", "4",
                          str(emult), str(look)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)

    def feed():
        with open(raw_path, "rb") as f:
            while chunk := f.read(1 << 20):
                try:
                    p.stdin.write(chunk)
                except BrokenPipeError:
                    return
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    raws, outs = [], []
    with open(raw_path, "rb") as f:
        while True:
            raw = f.read(size)
            if len(raw) != size:
                break
            out = p.stdout.read(size)
            if len(out) != size:
                break
            raws.append(raw)
            outs.append(out)
    t.join()
    p.wait()
    Path(raw_path).unlink(missing_ok=True)
    return raws, outs


def native_obs(raw, out, height):
    g0, b0, r0 = np.frombuffer(raw, "<u2").reshape(3, height, R.WIDTH).astype(np.float32) / S.SWSCALE_FULL_SCALE
    sdr01 = np.clip(np.stack([r0, g0, b0], -1), 0, 1).astype(np.float32)
    g1, b1, r1 = np.frombuffer(out, "<u2").reshape(3, height, R.WIDTH) >> 6
    oc = np.stack([R.PQ_NITS[r1], R.PQ_NITS[g1], R.PQ_NITS[b1]], -1).astype(np.float32)
    with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as tf, tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as ts:
        f32p, s32p = tf.name, ts.name
    oc.tofile(f32p)
    sdr01.tofile(s32p)
    pr = subprocess.run([PROBE, str(R.WIDTH), str(height), f32p, s32p, "1"], capture_output=True, text=True)
    Path(f32p).unlink(missing_ok=True)
    Path(s32p).unlink(missing_ok=True)
    return [float(v) for v in pr.stdout.strip().split()[:8]], sdr01, oc


def probe_shot(source, start, seconds=3.0):
    _, height = R.decode_command(source, start, seconds)
    every = 6
    rec = {"emult_trace": [], "look_trace": []}
    emult = 1.0
    for _ in range(5):
        raws, outs = render_window(source, start, seconds, height, emult, 1.25)
        vals = [native_obs(raws[i], outs[i], height)[0] for i in range(0, len(raws), every)]
        med = float(np.median([v[0] for v in vals]))
        rec['emult_trace'].append([emult, round(med, 4)])
        if not np.isfinite(med) or med <= 1.15:
            break
        emult = round(emult * 0.8, 3)
    look = 1.25
    for _ in range(5):
        raws, outs = render_window(source, start, seconds, height, emult, look)
        vals = [native_obs(raws[i], outs[i], height)[0] for i in range(0, len(raws), every)]
        med = float(np.median([v[2] for v in vals]))
        rec['look_trace'].append([look, round(med, 4)])
        if not np.isfinite(med) or med <= 0.02:
            break
        look = max(1.0, round(look - 0.1, 2))
    rec['emult'], rec['look'] = emult, look
    grids, perts = [], {}
    raws, outs = render_window(source, start, seconds, height, emult, look)
    idx = list(range(0, len(raws), every))[:3]
    for i in idx:
        v, sdr01, oc = native_obs(raws[i], outs[i], height)
        grids.append({"frame": i, "obs": [round(x, 4) for x in v]})
        with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as t:
            lin = (np.clip(sdr01, 0, 1) ** 2.4).astype(np.float32)
            lin.tofile(t.name)
            gp = t.name
        outp = str(OUT / "grids" / f"{source['title']}_{start}_{i}.f32")
        Path(outp).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([FPROBE, str(R.WIDTH), str(height), gp, outp, "1"], capture_output=True, check=True)
        grids[-1]["feat"] = Path(outp).name
        Path(gp).unlink(missing_ok=True)
    for dem, dlook in [(emult * 0.8, look), (min(emult * 1.25, 1.0), look), (emult, max(look - 0.1, 1.0)),
                       (emult, min(look + 0.1, 1.25)), (emult, look)]:
        dem, dlook = round(dem, 3), round(dlook, 2)
        r2, o2 = render_window(source, start, seconds, height, dem, dlook)
        vals = [native_obs(r2[i], o2[i], height)[0] for i in range(0, len(r2), every)]
        perts[f"{dem}/{dlook}"] = {"edge": round(float(np.median([v[0] for v in vals])), 4),
                                   "out709": round(float(np.median([v[2] for v in vals])), 4),
                                   "apl": round(float(np.median([v[4] for v in vals])), 4)}
    rec["grids"], rec["perturb"] = grids, perts
    return rec


def main():
    inv = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    clips = json.loads(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((OUT / "manifest.json").read_text()) if (OUT / "manifest").exists() else []
    if (OUT / "manifest.json").exists():
        manifest = json.loads((OUT / "manifest.json").read_text())
    for title, part in clips:
        source = next(s for s in inv["sources"] if s["title"] == title and part in Path(s["path"]).name)
        key = f"{title}_{part}"
        shots = json.loads(Path(f"G:/state-aware/director/{title}_shots.json").read_text())["shots"]
        n0 = len(shots)
        picks = [s for i, s in enumerate(shots) if i % max(1, len(shots) // 3) == 0][:3]
        for k, sh in enumerate(picks):
            start = round(sh["start"] + 0.5, 2)
            try:
                rec = probe_shot(source, start)
            except Exception as e:
                print(key, k, "FAIL", e, flush=True)
                continue
            rec.update({"title": title, "part": part, "shot": k, "start": start})
            (OUT / f"{key}_{k}.json").write_text(json.dumps(rec))
            manifest.append({"file": f"{key}_{k}.json", "title": title, "start": start,
                             "emult": rec["emult"], "look": rec["look"]})
            (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
            print(key, k, "emult", rec["emult"], "look", rec["look"], flush=True)


if __name__ == "__main__":
    main()
