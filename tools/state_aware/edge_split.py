"""Step 5a: worst-block crops + edge/flat dark HF gain split."""
import json
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import scipy.ndimage as nd

import render_ab as R

import observe as O
import stages as S


def render_both(source, start, seconds, height):
    decode, _ = R.decode_command(source, start, seconds)
    size = R.WIDTH * height * 6
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
        subprocess.run(decode, stdout=tmp, stderr=subprocess.DEVNULL, check=True)
        raw_path = tmp.name
    outs = {}
    for order in ("F", "D>J>F"):
        p = subprocess.Popen([R.STREAM, str(R.WIDTH), str(height), order, "1.6", "4", "1"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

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
        frames = []
        with open(raw_path, "rb") as f:
            while True:
                raw = f.read(size)
                if len(raw) != size:
                    break
                out = p.stdout.read(size)
                if len(out) != size:
                    break
                frames.append((raw, out))
        t.join()
        p.wait()
        outs[order] = frames
    Path(raw_path).unlink(missing_ok=True)
    return outs


def pq_tm(code10):
    nits = R.PQ_NITS[np.clip(code10, 0, 1023)]
    return np.clip((nits / 400.0) ** (1 / 2.2), 0, 1)


def crops(clip, source, start, frame_ids, outdir, seconds=4.0):
    _, height = R.decode_command(source, start, seconds)
    outs = render_both(source, start, seconds, height)
    fps = float(source.get("fps", 24000 / 1001))
    stamps = []
    for fid in frame_ids:
        row = fid * 8
        raw, _ = outs["D>J>F"][row]
        g, b, r = np.frombuffer(raw, "<u2").reshape(3, height, R.WIDTH).astype(np.float32) / S.SWSCALE_FULL_SCALE
        ref = 203.0 * (np.clip(np.stack([r, g, b], -1), 0, 1) ** 2.4)
        y = (ref @ O.Y2020F)[::2, ::2]
        dark = nd.uniform_filter(y, 5) < 5.0
        dy, dx = np.abs(np.diff((O.pq_encode(y)), axis=0)), np.abs(np.diff((O.pq_encode(y)), axis=1))
        edge = np.zeros_like(dark, bool)
        edge[:-1] |= dy > 3.0
        edge[:, :-1] |= dx > 3.0
        edge &= dark
        ys, xs = np.where(edge)
        cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (y.shape[0] // 2, y.shape[1] // 2)
        cy, cx = min(max(cy, 64), y.shape[0] - 65), min(max(cx, 128), y.shape[1] - 129)
        win = (slice(2 * (cy - 64), 2 * (cy + 64)), slice(2 * (cx - 128), 2 * (cx + 128)))
        panels, raws = [], []
        for order in ("F", "D>J>F"):
            _, out = outs[order][row]
            g, b, r = np.frombuffer(out, "<u2").reshape(3, height, R.WIDTH) >> 6
            tm = (pq_tm(r)[win] + pq_tm(g)[win] + pq_tm(b)[win]) / 3.0
            panels.append((tm * 255).astype("u1"))
            raws.append(np.stack([r[win], g[win], b[win]], -1))
        side = np.concatenate(panels, axis=1)
        t = start + fid * 8 / fps
        p = outdir / f"{clip}_f{fid}_{t:.2f}s.png"
        import cv2
        cv2.imwrite(str(p), cv2.cvtColor(np.repeat(side[:, :, None], 3, -1), cv2.COLOR_RGB2BGR))
        np.savez_compressed(outdir / f"{clip}_f{fid}_raw.npz",
                            base=raws[0].astype("u2"), jd4=raws[1].astype("u2"))
        stamps.append((fid, round(t, 2), str(p)))
    return stamps


def edge_flat_gains(source, start, seconds=4.0, every=8):
    _, height = R.decode_command(source, start, seconds)
    outs = render_both(source, start, seconds, height)
    res = {}
    for order in ("F", "D>J>F"):
        eg, fg = [], []
        for i, (raw, out) in enumerate(outs[order]):
            if i % every:
                continue
            g, b, r = np.frombuffer(raw, "<u2").reshape(3, height, R.WIDTH).astype(np.float32) / S.SWSCALE_FULL_SCALE
            ref = 203.0 * (np.clip(np.stack([r, g, b], -1), 0, 1) ** 2.4) @ O.M709_2020F.T
            g, b, r = np.frombuffer(out, "<u2").reshape(3, height, R.WIDTH) >> 6
            o = np.stack([R.PQ_NITS[r], R.PQ_NITS[g], R.PQ_NITS[b]], -1).astype(np.float32)
            y = (ref @ O.Y2020F)[::2, ::2]
            oy = (o @ O.Y2020F)[::2, ::2]
            rc, oc = O.pq_encode(y), O.pq_encode(oy)
            dark = nd.uniform_filter(y, 5) < 5.0
            rng = nd.maximum_filter(rc, 5) - nd.minimum_filter(rc, 5)
            edge, flat = (dark & (rng >= 12)), (dark & (rng < 12))
            hr = lambda c: c - nd.gaussian_filter(c, 0.5)
            er = lambda c, m: float(np.sqrt(np.mean(hr(c)[m] ** 2))) if m.sum() > 500 else np.nan
            for m, acc in ((edge, eg), (flat, fg)):
                acc.append((er(rc, m), er(oc, m)))
        def stat(acc):
            rs = np.array([a[0] for a in acc], float)
            os = np.array([a[1] for a in acc], float)
            r = os / rs
            return {"n_ref": round(float(np.nanmedian(rs)), 4), "n_out": round(float(np.nanmedian(os)), 4),
                    "ratio": round(float(np.nanmedian(r[np.isfinite(r)])), 4),
                    "ratio_p90": round(float(np.nanpercentile(r[np.isfinite(r)], 90)), 4)}
        res[order] = {"edge": stat(eg), "flat": stat(fg)}
    return res
