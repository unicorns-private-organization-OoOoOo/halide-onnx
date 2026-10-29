"""Single-pass GPU film/show ingest. ONE NVDEC ffmpeg pass per file, NumPy in chunks."""
import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

W = 256
CUT_THRESH = 0.45
CHUNK = 1200


def probe(ffprobe, path):
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,color_transfer,color_primaries,color_space:format=duration",
        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    data = json.loads(out.stdout)
    s = data["streams"][0]
    n, d = (int(v) for v in s["r_frame_rate"].split("/"))
    return {
        "codec": s["codec_name"], "pix_fmt": s.get("pix_fmt", "?"),
        "width": s["width"], "height": s["height"], "fps": n / d if d else 0,
        "transfer": s.get("color_transfer", "unknown"),
        "primaries": s.get("color_primaries", "unknown"),
        "matrix": s.get("color_space", "unknown"),
        "duration": float(data["format"].get("duration") or 0),
        "v_duration": float(s.get("duration") or 0),
        "v_nb_frames": s.get("nb_frames"),
    }
def out_height(width, height):
    return max(2, round(height * W / width / 2) * 2)


def ingest(ffmpeg, path, meta):
    bit10 = ("10" in (meta["pix_fmt"] or "")) or ("p10" in meta["pix_fmt"])
    sw = W
    sh = out_height(meta["width"], meta["height"])
    fmt = "p010" if bit10 else "nv12"
    dl = "p010le" if bit10 else "nv12"
    vf = f"scale_cuda={sw}:{sh}:format={fmt},hwdownload,format={dl},extractplanes=y"
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error",
           "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
           "-i", str(path), "-an", "-sn", "-vf", vf, "-f", "rawvideo", "pipe:1"]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err_tail = []
    def _drain():
        try:
            for line in p.stderr:
                err_tail.append(line)
                if len(err_tail) > 200:
                    del err_tail[:100]
        except Exception:
            pass
    threading.Thread(target=_drain, daemon=True).start()
    bpp = 2 if bit10 else 1
    fsize = sw * sh * bpp
    rows_any = np.zeros(sh, bool)
    cols_any = np.zeros(sw, bool)
    cut_frames = []
    means = []
    nframes = 0
    carry = b""
    pending = None
    while True:
        data = p.stdout.read(fsize * CHUNK)
        if not data and not carry:
            break
        blob = carry + (data or b"")
        n = len(blob) // fsize
        if n == 0:
            carry = blob
            if not data:
                break
            continue
        carry = blob[n * fsize:]
        a = np.frombuffer(blob[:n * fsize], np.uint8).reshape(n, sh, sw * bpp)
        if bit10:
            raw16 = (a[:, :, 0::2].astype(np.uint16)
                     | (a[:, :, 1::2].astype(np.uint16) << 8))
            chunk = (raw16 >> 2).astype(np.float32)  # 10->8 bit, matches shots.py
        else:
            chunk = a.astype(np.float32)
        lum = chunk > 14.0
        rows_any |= lum.any(axis=(0, 2))
        cols_any |= lum.any(axis=(0, 1))
        small = chunk[:, ::2, ::2]
        hist = np.stack([np.bincount(f.astype(np.int32).ravel(), minlength=256)
                         for f in chunk]).astype(np.float32)
        hist /= hist.sum(1, keepdims=True)
        if pending is not None:
            hist = np.vstack([pending[0][None], hist])
            small = np.vstack([pending[1][None], small])
            base = nframes - 1
        else:
            base = nframes
        if len(hist) > 1:
            dhist = np.abs(np.diff(hist, axis=0)).sum(1) / 2.0
            dstruct = np.abs(np.diff(small, axis=0)).mean((1, 2)) / 255.0
            score = np.maximum(dhist, dstruct * 3.0)
            flash = dhist < 0.12
            j = 0
            while j < len(score):
                if score[j] > CUT_THRESH and not (
                        flash[j] and j + 1 < len(score) and score[j + 1] > CUT_THRESH):
                    cut_frames.append(base + 1 + j)
                    j += 2
                else:
                    j += 1
        if nframes == 0 and chunk.max() > 255:
            raise RuntimeError(f'luma out of 8-bit range: max={chunk.max()}')
        pending = (hist[-1], small[-1])
        means.extend(chunk.mean(axis=(1, 2)).tolist())
        nframes += n
        if not data:
            break
    rc = p.wait()
    err = b"".join(err_tail).decode("utf-8", "replace")
    wall = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"CUDA decode failed rc={rc} vf={vf}: {err[-1500:]}")
    if carry:
        raise RuntimeError(f"pipe left {len(carry)} trailing bytes (fsize={fsize}); "
                           f"height assumption wrong? stderr: {err[-500:]}")
    if nframes == 0:
        raise RuntimeError(f"no frames decoded; stderr: {err[-1500:]}")
    fps = meta["fps"]
    vdur = meta.get("v_duration") or meta["duration"]
    expect = (float(meta["v_nb_frames"]) if meta.get("v_nb_frames") else vdur * fps)
    if expect > 0 and abs(nframes - expect) / expect > 0.005:
        raise RuntimeError(f"short decode: got {nframes} frames, video stream expects {expect:.0f}")
    if nframes / fps < vdur * 0.995:
        raise RuntimeError(f"short decode: {nframes} frames = {nframes/fps:.1f}s < stream {vdur:.1f}s")
    Hh, Wd = meta["height"], meta["width"]
    top = int(int(np.argmax(rows_any)) / sh * Hh) // 2 * 2 if rows_any.any() else 0
    bot = int((1.0 - int(np.argmax(rows_any[::-1])) / sh) * Hh + 0.5) // 2 * 2 if rows_any.any() else Hh
    lft = int(int(np.argmax(cols_any)) / sw * Wd) // 2 * 2 if cols_any.any() else 0
    rgt = int((1.0 - int(np.argmax(cols_any[::-1])) / sw) * Wd + 0.5) // 2 * 2 if cols_any.any() else Wd
    means = np.asarray(means, dtype=np.float32)
    need = max(1, int(round(fps * 5)))
    ok = means > 20.0  # video black is ~16; 6.0 fires on letterbox/black
    cs, ce = 0.0, meta["duration"]
    c = np.convolve(ok, np.ones(need, dtype=np.float32), mode="valid")
    hits = np.nonzero(c >= need)[0]
    if len(hits):
        cs = round(float(hits[0] / fps), 2)
        ce = round(float(min((hits[-1] + need) / fps, meta["duration"])), 2)
    cuts = sorted(set(round(f / fps, 3) for f in cut_frames))
    bounds = [0.0] + cuts + [meta["duration"]]
    scenes = [(b, e) for b, e in zip(bounds, bounds[1:]) if e - b >= 1.0]
    lens = [e - s for s, e in scenes]
    return {
        "bit10": bit10, "crop": [rgt - lft, bot - top, lft, Hh - bot],
        "cuts": cuts, "scenes": len(scenes),
        "median_shot": round(float(np.median(lens)), 2) if lens else 0.0,
        "content_start": cs, "content_end": ce,
        "frames": nframes, "decode_fps": round(nframes / wall, 1),
        "wall_s": round(wall, 1),
    }



def pick_feature(d):
    """Largest non-sample .mkv, else largest .mkv, else _/ + recursive."""
    cands = [x for x in d.glob("*.mkv") if not x.name.lower().startswith("sample")]
    if not cands:
        cands = list(d.glob("*.mkv"))
    if cands:
        return sorted(cands, key=lambda x: -x.stat().st_size)
    return sorted(d.glob("_/*.mkv")) or sorted(d.rglob("*.mkv"))


def collect(films):
    videos = []
    for item in sorted(films.iterdir()):
        if item.name == "shows":
            continue
        if "spider" in item.name.lower() and "verse" in item.name.lower():
            continue
        if item.is_dir():
            mks = pick_feature(item)
            if mks:
                videos.append((item.name, mks[0]))
        elif item.suffix.lower() in (".mkv", ".mp4"):
            videos.append((item.name, item))
    for series_dir in sorted((films / "shows").iterdir()):
        if not series_dir.is_dir():
            continue
        for ep in sorted(series_dir.glob("*.mkv")):
            videos.append((f"{series_dir.name}::{ep.stem}", ep))
    return videos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffmpeg-bin", required=True)
    ap.add_argument("--films", required=True)
    ap.add_argument("--progress", required=True)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    ff = str(Path(args.ffmpeg_bin) / "ffmpeg.exe")
    fp = str(Path(args.ffmpeg_bin) / "ffprobe.exe")
    films = Path(args.films)
    prog = Path(args.progress)
    done = json.loads(prog.read_text()) if prog.exists() else {}
    videos = collect(films)
    if args.only:
        videos = [(k, p) for k, p in videos if args.only in k]
    for key, path in videos:
        if key in done and done[key].get("status") == "ok" and not args.only:
            continue
        t0 = time.time()
        try:
            m = probe(fp, path)
            if m["duration"] <= 0:
                raise RuntimeError("zero duration (truncated?)")
            if m["transfer"] in ("smpte2084", "arib-std-b67") or "hdr" in path.name.lower():
                done[key] = {"status": "skipped",
                             "reason": f'not SDR BT.709 (transfer={m["transfer"]})'}
                continue
            r = ingest(ff, path, m)
            done[key] = {"status": "ok", **{k: m[k] for k in
                ("codec", "pix_fmt", "width", "height", "transfer", "primaries", "matrix")},
                "fps": round(m["fps"], 3), "duration": round(m["duration"], 2),
                "path": str(path), **r}
        except Exception as e:
            done[key] = {"status": "error", "reason": str(e)[:500],
                         "wall_s": round(time.time() - t0, 1)}
        prog.write_text(json.dumps(done, indent=1))
        d = done[key]
        print(f"[{d['status']}] {key} wall={d.get('wall_s')}s fps={d.get('decode_fps')} "
              f"frames={d.get('frames')} cuts={len(d.get('cuts', []))} crop={d.get('crop')}",
              flush=True)


if __name__ == "__main__":
    main()
