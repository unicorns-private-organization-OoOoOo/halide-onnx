"""Colour gate measures of delivered HDR against the SDR source, report-only: no thresholds.

Measures the stored renders of the user's blind A/B reviews, each side against the original SDR window; with
--slider every look level of slider session 1; with --qualification an RC qualification's deliveries per shot."""
import argparse
import json
import math
import re
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

import loupe as Lp
import loupe_lint as LL

LUMA = np.array([0.2627002120112671, 0.6779980715188708, 0.059301716469862])
P3_TO_2020 = np.array([[0.753833, 0.198597, 0.047570], [0.045744, 0.941777, 0.012479],
                       [-0.001210, 0.017602, 0.983609]])
GAMUTS = {"709": Lp.BT2020_TO_709, "p3": np.linalg.inv(P3_TO_2020)}
SKIN_LINE = (0.9199004885904384, 0.3921518724819161)
WHITE = 203.0
MIN_PIXELS = 200
WIDTH, COUNT, STRIDE = 480, 12, 12
ROUNDS = ("calib", "calib2", "calib3", "calib5", "v4review2")
_detector = None


def smooth(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def sky_pastel(rgb):
    y = rgb @ LUMA
    z = np.where(y[..., None] > 0, rgb / np.where(y > 0, y, 1)[..., None] - 1, 0)
    w0, w1, w2 = LUMA
    d = math.sqrt(w0 * w1 * (w0 + w1))
    q = math.sqrt(w0 * w1 * w2) / d
    p1 = w0 * w1 / d * (z[..., 0] - z[..., 1])
    p2 = q * (w0 * z[..., 0] + w1 * z[..., 1] - (w0 + w1) * z[..., 2])
    cos = (SKIN_LINE[0] * p1 + SKIN_LINE[1] * p2) / np.maximum(np.hypot(p1, p2), 1e-8)
    s0 = np.linalg.norm(z, axis=-1)
    return smooth(.01, .05, s0) * (1 - smooth(.12, .3, s0)) * smooth(.35, .6, y / WHITE) * (1 - smooth(.75, .92, cos))


def faces(disp):
    global _detector
    h, w = disp.shape[:2]
    size = (640, 2 * round(320 * h / w))
    image = cv2.resize(np.rint(disp[..., ::-1] * 255).astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
    if _detector is None:
        _detector = cv2.FaceDetectorYN.create(str(Lp.YUNET), "", size, 0.6, 0.3, 5000)
    _detector.setInputSize(size)
    found = _detector.detect(image)[1]
    return [] if found is None else [[round(v * w / size[0]) for v in f[:4]] for f in found]


def skin(src):
    disp = np.clip(src / WHITE @ Lp.BT2020_TO_709.T, 0, 1) ** (1 / 2.4)
    luma = 16 + 219 * disp @ np.array([0.2126, 0.7152, 0.0722])
    cb = 128 + 224 * (disp[..., 2] - (luma - 16) / 219) / 1.8556
    cr = 128 + 224 * (disp[..., 0] - (luma - 16) / 219) / 1.5748
    face = np.zeros(luma.shape, bool)
    for x, y, w, h in faces(disp):
        face[max(0, y - h // 4):y + h + h // 2, max(0, x - w // 4):x + w + w // 4] = True
    return face & (cb >= 85) & (cb <= 125) & (cr >= 135) & (cr <= 170) & (luma >= 60) & (luma <= 220)


def outside(rgb, matrix):
    return (rgb @ matrix.T).min(-1) < -1e-4 * np.maximum(rgb @ LUMA, 1e-9)


def frame(src, out):
    s, h = Lp.rgb_to_ictcp(src), Lp.rgb_to_ictcp(out)
    cs, ch = np.hypot(s[..., 1], s[..., 2]), np.hypot(h[..., 1], h[..., 2])
    ys, yh = src @ LUMA, out @ LUMA
    tp_s, tp_h = s[..., 1:] * (.5, 1), h[..., 1:] * (.5, 1)
    sk = skin(src) & (cs > .004) & (s[..., 0] > .05)
    chromatic = (cs >= .02) & (ys > 1)
    lean = tp_s[chromatic].sum(0)
    delta = 720 * (tp_h - tp_s)
    bright = ys >= max(10, np.percentile(ys, 90))
    return {"skin": sk, "near_white": (cs < .03) & bright, "pastel": (sky_pastel(src) >= .5) & ~sk,
            "shadow": (ys > .05) & (ys < 5), "chromatic": chromatic & ~sk, "lit": yh >= 1,
            "gain": ch / np.maximum(cs, 1e-6), "weight": cs, "chroma": ch,
            "hue": np.degrees(np.angle(np.exp(1j * (np.arctan2(h[..., 2], h[..., 1]) - np.arctan2(s[..., 2], s[..., 1]))))),
            "tint": np.linalg.norm(delta, axis=-1), "toward": delta @ (lean / max(np.linalg.norm(lean), 1e-12)),
            "lift": yh / np.maximum(ys, 1e-9), "lift_max": out.max(-1) / np.maximum(src.max(-1), 1e-9),
            "dominance": np.linalg.norm(lean) / max(np.linalg.norm(tp_s[chromatic], axis=-1).sum(), 1e-12),
            "alignment": np.corrcoef(np.log1p(ys).ravel(), np.log1p(yh).ravel())[0, 1] if ys.std() > 1e-3 else np.nan,
            **{"out" + g: outside(out, m) & (yh >= 1) for g, m in GAMUTS.items()}}


def pct(values, p, weights=None):
    if values.size < MIN_PIXELS:
        return None
    if weights is None:
        return float(np.percentile(values, p))
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, p / 100 * cumulative[-1])])


def worst(values, mask, key):
    return max((b[0] for b in LL.block_medians(values, mask, len(mask))), key=key, default=None)


def spread(values, mask):
    medians = [v for v in (pct(values[i][mask[i]], 50) for i in range(len(mask))) if v is not None]
    return max(medians) - min(medians) if len(medians) > 1 else None


def summarise(frames):
    st = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    sk, nw, pa, sh, ch = (st[k] for k in ("skin", "near_white", "pastel", "shadow", "chromatic"))
    hue, gain = st["hue"], st["gain"]
    return {
        "frames": len(frames),
        "alignment_min": float(np.nanmin(st["alignment"])) if np.isfinite(st["alignment"]).any() else None,
        "skin": {"pixels": int(sk.sum()), "gain_median": pct(gain[sk], 50), "gain_block_worst": worst(gain, sk, float),
                 "chroma_median": pct(st["chroma"][sk], 50), "source_chroma_median": pct(st["weight"][sk], 50),
                 "hue_median": pct(hue[sk], 50), "hue_abs_p95": pct(np.abs(hue[sk]), 95),
                 "hue_block_worst": worst(hue, sk, abs)},
        "near_white": {"pixels": int(nw.sum()), "tint_median": pct(st["tint"][nw], 50), "tint_p95": pct(st["tint"][nw], 95),
                       "toward_median": pct(st["toward"][nw], 50), "toward_p95": pct(st["toward"][nw], 95),
                       "dominance": float(np.median(st["dominance"]))},
        "pastel": {"pixels": int(pa.sum()), "gain_median": pct(gain[pa], 50), "gain_p95": pct(gain[pa], 95),
                   "chroma_median": pct(st["chroma"][pa], 50), "hue_abs_p95": pct(np.abs(hue[pa]), 95)},
        "gamut": {"lit_pixels": int(st["lit"].sum()),
                  **{"outside_" + g: float(st["out" + g].sum() / max(st["lit"].sum(), 1)) for g in GAMUTS}},
        "shadow": {"pixels": int(sh.sum()), "lift_median": pct(st["lift"][sh], 50), "lift_p95": pct(st["lift"][sh], 95),
                   "max_channel_median": pct(st["lift_max"][sh], 50)},
        "hue": {"pixels": int(ch.sum()),
                **{f"weighted_abs_p{p}": pct(np.abs(hue[ch]), p, st["weight"][ch]) for p in (50, 95, 99)}},
        "pale": {"gain_median": pct(gain[ch], 50), "gain_p05": pct(gain[ch], 5)},
        "temporal": {"skin_gain_range": spread(gain, sk), "chromatic_gain_range": spread(gain, ch),
                     "near_white_tint_range": spread(st["tint"], nw)},
    }


def review_pairs(data):
    prefs = [json.loads(line) for line in (data / "director/preferences.jsonl").read_text().splitlines() if line.strip()]
    inventory = Lp.load_json(data / "inventory-v2.json")["sources"] + Lp.load_json(data / "inventory-films.json")["sources"]
    keys = {name: (lambda doc: doc.get("pairs", doc))(Lp.load_json(data / name / "key.json")) for name in ROUNDS}
    for pref in prefs:
        setname, clip = pref.get("set", "review"), pref["clip"]
        if (setname, clip) in Lp.CREDIT_PAIRS:
            continue
        if (setname, clip) == ("review", "barbie_full44"):
            review = data / "director/review"
            start = float(re.search(r"clip barbie_full44 start ([\d.]+)", (review / "README.txt").read_text()).group(1))
            source = next(s for s in inventory if s["title"] == "barbie" and "Full Trailer" in Path(s["path"]).name)
            yield pref, None, source, start, [review / pref[side] for side in "AB"], {"A": {"look": 1.25}, "B": {"look": 1.15}}
            continue
        entry = keys.get(setname, {}).get(clip)
        if entry is None:
            continue
        settings = Lp.side_settings(entry)
        if entry.get("control") or settings["A"] == settings["B"]:
            continue
        paths = [data / setname / f"{clip}_{side}.mkv" for side in "AB"]
        yield pref, entry, Lp.inventory_source(entry, inventory), Lp.entry_start(entry), paths, settings


def decode(args, path, role, height, fps, count, start=0.0, crop=None):
    out = Lp.decode_frames(path, args.cache, role, WIDTH, height, fps, start, crop, count, args.ffmpeg,
                           Lp.probe(path, args.ffprobe), stride=STRIDE)
    return np.load(out["array"], mmap_mode="r")


def geometry(args, render, crop):
    info = Lp.probe(render, args.ffprobe)
    if 2 * round(crop[1] * info["width"] / crop[0] / 2) != info["height"]:
        raise ValueError(f"{render}: source crop disagrees with render geometry")
    return float(Fraction(info["avg_frame_rate"])), 2 * round(info["height"] * WIDTH / info["width"] / 2)


def measured(args, source, start, crop, renders, fps, height):
    sdr = [Lp.sdr_to_linear(f) for f in decode(args, source, "sdr", height, fps, COUNT, start, crop)]
    return [summarise([frame(s, Lp.hdr_to_linear(x)) for s, x in zip(sdr, decode(args, r, "hdr", height, fps, COUNT))])
            for r in renders]


def judged(args):
    results = json.loads(args.output.read_text()) if args.output.exists() else {}
    args.cache.mkdir(parents=True, exist_ok=True)
    for pref, entry, source, start, paths, settings in review_pairs(args.data):
        key = f"{pref.get('set', 'review')}/{pref['clip']}"
        if key in results:
            continue
        crop = source.get("crop", [source["width"], source["height"], 0, 0])
        sides = dict(zip("AB", measured(args, source["path"], start, crop, paths, *geometry(args, paths[0], crop))))
        results[key] = {"title": source["title"], "start": start, "order": (entry or {}).get("order"),
                        "versions": {side: entry[side] for side in "AB"} if key.startswith("v4review2") else None,
                        "settings": settings, "pick": pref.get("pick"), "strength": pref.get("strength"),
                        "tags": pref.get("tags"), "note": pref.get("note"), "saw": pref.get("saw"), **sides}
        args.output.write_text(json.dumps(results, indent=1))
        print(key, flush=True)


def delivered(args):
    protocol = json.loads((args.qualification / "protocol.json").read_text())
    results = json.loads(args.output.read_text()) if args.output.exists() else {}
    args.cache.mkdir(parents=True, exist_ok=True)
    for title, amount in protocol["runs"]:
        key = f"{title}@{amount}"
        if key in results:
            continue
        clip = protocol["clips"][title]
        run = args.qualification / title / f"a{round(100 * amount):03d}" / "controller"
        shot = np.cumsum([int(line.split()[1]) for line in (run / "output.plan").read_text().splitlines()[2:]])[::STRIDE]
        info = Lp.probe(run / "output.mkv", args.ffprobe)
        fps = float(Fraction(info["avg_frame_rate"]))
        height = 2 * round(info["height"] * WIDTH / info["width"] / 2)
        sdr = decode(args, clip["path"], "sdr", height, fps, len(shot), clip["start"], clip["crop"])
        hdr = decode(args, run / "output.mkv", "hdr", height, fps, len(shot))
        shots = []
        for k in np.unique(shot):
            index = np.flatnonzero(shot == k)
            frames = [frame(Lp.sdr_to_linear(sdr[i]), Lp.hdr_to_linear(hdr[i])) for i in index]
            shots.append({"shot": int(k), "first_frame": int(index[0] * STRIDE), "samples": len(index), **summarise(frames)})
        results[key] = {"title": title, "amount": amount, "delivered": str(run / "output.mkv"), "shots": shots}
        args.output.write_text(json.dumps(results, indent=1))
        print(key, len(shots), flush=True)


def slider(args):
    root = args.data / "slider1"
    picks = {r["shot"]: r for r in map(json.loads, filter(str.strip, (args.data / "director/slider.jsonl").read_text().splitlines()))}
    results = json.loads(args.output.read_text()) if args.output.exists() else {}
    args.cache.mkdir(parents=True, exist_ok=True)
    for shot in json.loads((root / "shots.json").read_text()):
        name = shot["shot_id"]
        if name in results:
            continue
        renders = sorted((root / name).glob("look_*.mp4"))
        levels = measured(args, shot["path"], shot["start"], shot["crop"], renders, *geometry(args, renders[0], shot["crop"]))
        pick = picks.get(name, {})
        results[name] = {"title": shot["title"], "start": shot["start"], "chosen": pick.get("chosen_level"),
                         "censored": pick.get("censored"), "levels": {r.stem.removeprefix("look_"): m for r, m in zip(renders, levels)}}
        args.output.write_text(json.dumps(results, indent=1))
        print(name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("G:/state-aware"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe", required=True)
    parser.add_argument("--qualification", type=Path, help="measure an RC qualification's controller deliveries per shot")
    parser.add_argument("--slider", action="store_true", help="measure every look level of slider session 1")
    args = parser.parse_args()
    (delivered if args.qualification else slider if args.slider else judged)(args)


if __name__ == "__main__":
    main()
