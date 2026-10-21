"""Director rule 2: bounded look step-down on out-of-gamut area (colourful clips)."""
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


def render_look(source, start, seconds, height, order, emult, look):
    decode, _ = R.decode_command(source, start, seconds)
    size = R.WIDTH * height * 6
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        subprocess.run(decode, stdout=tmp, stderr=subprocess.DEVNULL, check=True)
        raw_path = tmp.name
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        out_path = tmp.name
    p = subprocess.Popen([R.STREAM, str(R.WIDTH), str(height), order, "1.6", "4", str(emult), str(look)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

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
    with open(raw_path, "rb") as f, open(out_path, "wb") as o:
        while True:
            raw = f.read(size)
            if len(raw) != size:
                break
            out = p.stdout.read(size)
            if len(out) != size:
                break
            o.write(out)
    t.join()
    p.wait()
    Path(raw_path).unlink(missing_ok=True)
    return out_path


def observe_file(source, start, seconds, every, raw_frames, height, order, emult, look):
    out_path = render_look(source, start, seconds, height, order, emult, look)
    size = R.WIDTH * height * 6
    rows = []
    with open(raw_frames, "rb") as f, open(out_path, "rb") as o:
        i = 0
        while True:
            raw, out = f.read(size), o.read(size)
            if len(raw) != size or len(out) != size:
                break
            if i % every == 0:
                g, b, r = np.frombuffer(raw, "<u2").reshape(3, height, R.WIDTH).astype(np.float32) / S.SWSCALE_FULL_SCALE
                ref = 203.0 * (np.clip(np.stack([r, g, b], -1), 0, 1) ** 2.4) @ O.M709_2020F.T
                g, b, r = np.frombuffer(out, "<u2").reshape(3, height, R.WIDTH) >> 6
                rows.append(O.observe(ref, np.stack([R.PQ_NITS[r], R.PQ_NITS[g], R.PQ_NITS[b]], -1).astype(np.float32)))
            i += 1
    Path(out_path).unlink(missing_ok=True)
    o709 = np.array([r["outside_709"] for r in rows], float)
    med = float(np.nanmedian(o709[np.isfinite(o709)]))
    return med, rows


def direct(source, start, seconds=4.0, every=8, order="D>J>F", thresh=0.02):
    decode, height = R.decode_command(source, start, seconds)
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        subprocess.run(decode, stdout=tmp, stderr=subprocess.DEVNULL, check=True)
        raw_frames = tmp.name
    look, best, trace = 1.25, None, []
    for probe in range(5):
        med, rows = observe_file(source, start, seconds, every, raw_frames, height, order, 1.0, look)
        trace.append((look, med))
        print(f"probe {probe}: look={look:.3f} out709={med:.4f}", flush=True)
        if best is None or (np.isfinite(med) and med < best[0]):
            best = (med, look, rows)
        if not np.isfinite(med) or med <= thresh or probe == 4:
            break
        look = max(1.0, look - 0.1)
    Path(raw_frames).unlink(missing_ok=True)
    log = Path("G:/state-aware/director") / f"{source['title']}_{start}_rule2.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({"trace": trace, "best": [best[1], best[0]]}, indent=1))
    return best, trace


def main():
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    for title, part, start in json.loads(sys.argv[1]):
        source = next(s for s in inventory["sources"] if s["title"] == title and part in Path(s["path"]).name)
        (med, look, _), trace = direct(source, start)
        print(title, start, "best", json.dumps({"look": look, "out709": round(med, 4),
              "trace": [[l, round(m, 4)] for l, m in trace]}), flush=True)


if __name__ == "__main__":
    main()
