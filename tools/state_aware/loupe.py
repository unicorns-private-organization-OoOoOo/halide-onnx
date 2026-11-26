"""Loupe: serial pixel extraction, title-held-out preference fitting, and defect diagnostics.

Run --prepare-only once to snapshot/decode the inputs, then --offline to fit without
accessing G:. The cache is local; source videos and preference files are read-only.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import expit, log_ndtr, ndtr
from threadpoolctl import threadpool_limits

from training_progress import Progress

ROOT = Path(__file__).resolve().parents[2]
YUNET = ROOT / "ext/pycode/models/face_detection_yunet_2023mar.onnx"
CACHE_VERSION = 4
PIXEL_CACHE_VERSION = 3
CREDIT_PAIRS = frozenset(("calib5", clip) for clip in ("pair04", "pair11", "pair15", "pair18"))
PROGRESS = None
RGB_TO_LMS = np.array([[1688, 2146, 262], [683, 2951, 462], [99, 309, 3688]]) / 4096.0
LMS_TO_ICTCP = np.array([[2048, 2048, 0], [6610, -13613, 7003],
                       [17933, -17390, -543]]) / 4096.0
ICTCP_TO_LMS = np.linalg.inv(LMS_TO_ICTCP)
LMS_TO_RGB = np.linalg.inv(RGB_TO_LMS)
BT709_TO_2020 = np.array([[0.627404, 0.329283, 0.043313],
                          [0.069097, 0.919540, 0.011362],
                          [0.016391, 0.088013, 0.895595]])
BT2020_TO_709 = np.linalg.inv(BT709_TO_2020)
LUMA = np.array([0.2627, 0.6780, 0.0593])
DAMAGE_NAMES = ("skin_hue_2deg", "skin_hue_5deg", "skin_hue_10deg",
                "black_lift_0.2nit", "black_lift_0.5nit", "black_lift_1nit",
                "white_tint", "clip")
# Fixed before fitting: spread over the session, including the preflight's face-positive shot.
DAMAGE_SHOTS = ("slider01", "slider03", "slider05", "slider07", "slider09",
                "slider11", "slider13", "slider15", "slider17", "slider18")
GP_GRID = tuple({"sv": sv, "sigma": sigma} for sv in (0.25, 0.5, 1.0, 2.0)
                for sigma in (1.0, 2.0))
BT_GRID = tuple({"l2": l2} for l2 in (0.1, 1.0, 10.0))
_face_detector = None


def inv_pq(v):
    """ST 2084 EOTF: full-range PQ RGB code -> linear RGB, in nits."""
    m1, m2 = 2610 / 16384, 2523 / 32
    c1, c2, c3 = 3424 / 4096, 2413 / 128, 2392 / 128
    vp = np.clip(v, 0, 1) ** (1 / m2)
    return 10000 * (np.maximum(vp - c1, 0) / (c2 - c3 * vp)) ** (1 / m1)


def pq_encode(nits):
    m1, m2 = 2610 / 16384, 2523 / 32
    c1, c2, c3 = 3424 / 4096, 2413 / 128, 2392 / 128
    p = (np.maximum(nits, 0) / 10000) ** m1
    return ((c1 + c2 * p) / (1 + c3 * p)) ** m2


def hdr_to_linear(rgb16):
    # ffmpeg already inverted BT.2020 YCbCr into R'G'B'. No RGB/XYZ matrix here.
    return inv_pq(rgb16.astype(np.float64) / 65535.0)


def sdr_to_linear(rgb16):
    # Match the renderer's display-referred gamma 2.4, with 203-nit reference white.
    rgb709 = (rgb16.astype(np.float64) / 65535.0) ** 2.4
    return (rgb709 @ BT709_TO_2020.T) * 203.0


def rgb_to_ictcp(rgb):
    return pq_encode(rgb @ RGB_TO_LMS.T) @ LMS_TO_ICTCP.T


def ictcp_to_rgb(ictcp):
    return inv_pq(ictcp @ ICTCP_TO_LMS.T) @ LMS_TO_RGB.T


def ictcp_hue_rotate(rgb, deg, mask):
    result = rgb.copy()
    if mask.any():
        values = rgb_to_ictcp(rgb[mask])
        ct, cp = values[:, 1].copy(), values[:, 2].copy()
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        values[:, 1], values[:, 2] = c * ct - s * cp, s * ct + c * cp
        result[mask] = np.clip(ictcp_to_rgb(values), 0, 10000)
    return result


def yunet_boxes(reference):
    global _face_detector
    if _face_detector is None:
        _face_detector = cv2.FaceDetectorYN.create(str(YUNET), "", (640, 640), 0.6, 0.3, 5000)
    # Reconstruct SDR display RGB rather than normalising each image by its peak.
    rgb709 = np.clip((reference / 203.0) @ BT2020_TO_709.T, 0, 1) ** (1 / 2.4)
    bgr = np.ascontiguousarray(np.rint(rgb709[..., ::-1] * 255).astype(np.uint8))
    image = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
    _, faces = _face_detector.detect(image)
    boxes = []
    h, w = reference.shape[:2]
    if faces is not None:
        for x, y, bw, bh, *_ in faces:
            x0, y0 = max(0, int(x * w / 640)), max(0, int(y * h / 640))
            x1, y1 = min(w, int((x + bw) * w / 640)), min(h, int((y + bh) * h / 640))
            if x1 > x0 and y1 > y0:
                boxes.append((x0, y0, x1, y1))
    return boxes


def regions(reference, detect=True):
    y = reference @ LUMA
    chroma = np.linalg.norm(rgb_to_ictcp(reference)[..., 1:], axis=-1)
    boxes = yunet_boxes(reference) if detect else []
    face = np.zeros(y.shape, bool)
    for x0, y0, x1, y1 in boxes:
        face[y0:y1, x0:x1] = True
    neutral = chroma < 0.015
    rgb709 = reference @ BT2020_TO_709.T
    sky = ((rgb709[..., 2] > 1.05 * rgb709[..., 0]) &
           (rgb709[..., 2] > 1.02 * rgb709[..., 1]) & (y > np.quantile(y, 0.5)))
    return {"skin": face, "sky": sky, "neutral": neutral,
            "white": neutral & (y >= np.quantile(y, 0.8)) & (y > 10),
            "face_count": len(boxes)}


def masked_mean(values, mask):
    return float(values[mask].mean()) if mask.any() else 0.0


def extract_pair(hdr_rgb, sdr_rgb, masks=None):
    """The sole feature path. Both arguments are linear BT.2020 RGB in nits."""
    if hdr_rgb.shape != sdr_rgb.shape or not np.isfinite(hdr_rgb).all() or not np.isfinite(sdr_rgb).all():
        raise ValueError("pair pixels must have matching geometry and finite values")
    masks = regions(sdr_rgb) if masks is None else masks
    h, s = rgb_to_ictcp(hdr_rgb), rgb_to_ictcp(sdr_rgb)
    ch, cs = np.linalg.norm(h[..., 1:], axis=-1), np.linalg.norm(s[..., 1:], axis=-1)
    angle = np.abs((np.degrees(np.arctan2(h[..., 2], h[..., 1]) -
                               np.arctan2(s[..., 2], s[..., 1])) + 180) % 360 - 180)
    chromatic = (ch > 0.002) & (cs > 0.002)
    out = {"colourfulness": float((ch - cs).mean()),
           "lightness": float(100 * (h[..., 0] - s[..., 0]).mean()),
           "contrast": float(100 * (h[..., 0].std() - s[..., 0].std()))}
    for name in ("skin", "sky", "neutral"):
        mask = masks[name]
        out[name + "_colourfulness"] = masked_mean(ch - cs, mask)
        out[name + "_lightness"] = 100 * masked_mean(h[..., 0] - s[..., 0], mask)
    skin = masks["skin"] & chromatic
    out["skin_hue_drift"] = float(np.quantile(angle[skin], 0.95)) if skin.any() else 0.0
    out["skin_chroma"] = masked_mean(np.log((ch + 1e-6) / (cs + 1e-6)), skin)
    out["face_count"] = float(masks["face_count"])
    out["near_white_tint"] = masked_mean(np.linalg.norm(h[..., 1:] - s[..., 1:], axis=-1), masks["white"])
    yh, ys = hdr_rgb @ LUMA, sdr_rgb @ LUMA
    out["black_floor"] = float(np.quantile(yh, 0.01) - np.quantile(ys, 0.01))
    def plateau(y):
        peak = y.max()
        return float((y >= peak - max(peak * 1e-4, 1e-6)).mean()) if peak > 1 else 0.0
    out["highlight_clip"] = plateau(yh) - plateau(ys)
    sky = masks["sky"] & chromatic
    out["sky_hue_gain"] = masked_mean(angle, sky)
    def edge(image):
        dx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        dy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        return float(np.hypot(dx, dy).mean() / max(image.std(), 1e-6))
    out["edge_gain"] = math.log((edge(h[..., 0]) + 1e-6) / (edge(s[..., 0]) + 1e-6))
    return out


_zero = np.zeros((8, 8, 3))
FEAT_NAMES = tuple(extract_pair(_zero, _zero, regions(_zero, detect=False)))
del _zero
DEFECT_GROUPS = {
    "skin": ("skin_hue_drift", "skin_chroma", "skin_colourfulness", "skin_lightness"),
    "black_floor": ("black_floor",),
    "white_tint": ("near_white_tint", "neutral_colourfulness", "neutral_lightness"),
    "clip": ("highlight_clip",),
    "gamut_sky": ("sky_colourfulness", "sky_lightness", "sky_hue_gain", "colourfulness"),
    "detail_tone": ("edge_gain", "contrast", "lightness"),
}


def feature_vector(hdr, ref, masks):
    values = extract_pair(hdr, ref, masks)
    return np.array([values[name] for name in FEAT_NAMES])


def damage(rgb, name, masks):
    if name.startswith("skin_hue_"):
        if not masks["skin"].any():
            return None, "no YuNet face boxes; no invented face mask"
        degrees = float(name.removeprefix("skin_hue_").removesuffix("deg"))
        return ictcp_hue_rotate(rgb, degrees, masks["skin"]), None
    if name.startswith("black_lift_"):
        return rgb + float(name.removeprefix("black_lift_").removesuffix("nit")), None
    if name == "white_tint":
        if not masks["white"].any():
            return None, "no bright neutral source pixels"
        out = rgb.copy()
        ictcp = rgb_to_ictcp(out[masks["white"]])
        ictcp[:, 1] += 0.01
        ictcp[:, 2] += 0.005
        out[masks["white"]] = np.clip(ictcp_to_rgb(ictcp), 0, 10000)
        return out, None
    if name == "clip":
        y = rgb @ LUMA
        positive = y[y > 1]
        if not positive.size:
            return None, "no highlights above 1 nit"
        cap = float(np.quantile(positive, 0.95))
        out = rgb * np.minimum(1, cap / np.maximum(y, 1e-12))[..., None]
        if np.max(np.abs(out - rgb)) < 1e-8:
            return None, "highlight clipping would be a no-op"
        return out, None
    raise ValueError(name)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def title_group(title):
    lowered = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    if "severance" in lowered:
        return "severance_s01"
    if "silo" in lowered:
        return "silo_s01"
    if "spider" in lowered or lowered == "sv":
        return "spider_verse_into" if "into" in lowered else "spider_verse_across"
    if "matrix" in lowered:
        if "reloaded" in lowered:
            return "matrix_reloaded"
        if "revolutions" in lowered:
            return "matrix_revolutions"
        return "matrix_1999"
    if "dune" in lowered:
        return "dune_part_two" if "part" in lowered else "dune_2021"
    aliases = (("cat_in_the_hat", ("cat_in_the_hat", "cat")),
               ("hunger_games", ("hunger_games", "hg")),
               ("quiet_place", ("quiet_place", "qp")),
               ("nocturne", ("nocturne", "noc")),
               ("civil_war", ("civil_war",)), ("ad_astra", ("ad_astra",)),
               ("minecraft", ("minecraft",)), ("oppenheimer", ("oppenheimer",)),
               ("john_wick", ("john_wick",)), ("mad_max", ("mad_max",)),
               ("black_panther", ("black_panther",)), ("drive", ("drive",)),
               ("f1", ("f1", "formula")), ("ferrari", ("ferrari",)),
               ("dunkirk", ("dunkirk",)), ("hereditary", ("hereditary",)),
               ("budapest", ("budapest",)), ("barbie", ("barbie",)))
    if "wakanda_forever" in lowered:
        return "black_panther_wakanda_forever"
    for canonical, names in aliases:
        if any(re.search(r"(?:^|_)" + name + r"(?:_|$)", lowered) for name in names):
            return canonical
    return lowered

def preference_label(pref):
    pick = pref.get("pick", "")
    if pick in ("same", "nopref"):
        return 0.5, 1.0, False
    if pick.endswith("-implied"):
        # No vote from A-implied: direction was never explicitly stated.
        return None, 0.0, False
    token = pick.removesuffix("-weak")
    if token in ("A", "B"):
        label = float(token == "B")
    elif token in ("v3", "v4") and pref.get("A") != pref.get("B"):
        label = float(pref.get("B") == token)
    else:
        return None, 0.0, False
    # calib5 strength=slight is weak evidence even with a bare A/B pick; no arbitrary margins.
    hard = (pick == token) and (pref.get("strength", "clear") != "slight")
    if not hard:
        label = 0.7 if label else 0.3
    return label, 1.0, hard

def inventory_source(entry, inventory):
    source = entry["source"]
    if "path" in source:
        matches = [s for s in inventory if Path(s["path"]) == Path(source["path"])]
        if matches:
            return {**matches[0], **source}
        if "title" in source:
            return source
        raise ValueError(f"source absent from inventory: {source['path']}")
    matches = [s for s in inventory if s["title"] == source["title"]
               and source["part"] in Path(s["path"]).name]
    if not matches:
        raise ValueError(f"legacy source absent from inventory: {source}")
    return matches[0]


def entry_start(entry):
    value = entry.get("start", entry["source"].get("start"))
    if value is None or not math.isfinite(float(value)) or float(value) < 0:
        raise ValueError("review key has no valid source start time")
    return float(value)


def side_settings(entry):
    settings = entry.get("settings", entry)
    result = {}
    for side in ("A", "B"):
        value = settings[side]
        if isinstance(value, str):
            value = entry[value]
        if not isinstance(value, dict):
            raise ValueError(f"invalid {side} settings in review key")
        result[side] = value
    return result


def progress(phase, **values):
    if PROGRESS is not None:
        PROGRESS(phase, **values)

def run(command):
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-2000:])
    return result.stdout


def probe(path, ffprobe):
    command = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=width,height,avg_frame_rate,color_range,color_space,color_transfer,color_primaries",
               "-of", "json", str(path)]
    return json.loads(run(command))["streams"][0]


def decode_frames(path, cache, role, width, height, fps, start=0.0, crop=None,
                  count=3, ffmpeg="ffmpeg", metadata=None, reuse=(), stride=None):
    """Serial CPU decode, cached locally as RGB uint16. R,G,B order is unchanged."""
    path = Path(path)
    stat = path.stat()
    metadata = metadata or {}
    transfer = metadata.get("color_transfer")
    if role == "sdr" and transfer in ("smpte2084", "arib-std-b67"):
        raise ValueError(f"HDR file cannot be used as SDR reference: {path}")
    if role == "hdr" and transfer != "smpte2084":
        raise ValueError(f"expected stored PQ render: {path} ({transfer})")
    step = stride or round(2 * fps)
    select = f"not(mod(n,{step}))" if stride else "+".join(f"eq(n,{i * step})" for i in range(count))
    filters = [f"select='{select}'"]
    if crop:
        filters.append("crop=" + ":".join(map(str, crop)))
    matrix = "bt2020" if role == "hdr" else "bt709"
    input_range = "pc" if metadata.get("color_range") == "pc" else "tv"
    filters += [f"scale={width}:{height}:flags=lanczos+accurate_rnd+full_chroma_int+bitexact:"
                f"in_color_matrix={matrix}:in_range={input_range}:out_range=pc", "format=rgb48le"]
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-hwaccel", "none",
               "-threads", "2", "-ss", f"{start:.3f}", "-i", str(path), "-map", "0:v:0",
               "-an", "-sn", "-filter_threads", "1", "-vf", ",".join(filters), "-frames:v", str(count),
               "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb48le", "pipe:1"]
    identity = {"version": PIXEL_CACHE_VERSION, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                "command": command, "role": role, "metadata": metadata}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = (cache / (key + ".npy")).resolve()
    if not output.exists():
        candidate = next((Path(directory) / output.name for directory in reuse
                          if (Path(directory) / output.name).is_file()), None)
        if candidate is not None:
            output = candidate.resolve()
        else:
            raw = run(command)
            expected = count * height * width * 3 * 2
            if len(raw) != expected:
                raise ValueError(f"{path}: expected {expected} RGB bytes, got {len(raw)}")
            array = np.frombuffer(raw, dtype="<u2").reshape(count, height, width, 3)
            np.save(output, array, allow_pickle=False)
    stored = np.load(output, mmap_mode="r", allow_pickle=False)
    if stored.shape != (count, height, width, 3) or stored.dtype != np.dtype("<u2"):
        raise ValueError(f"invalid cached RGB frame array: {output}")
    return {"array": str(output), "identity": identity, "offset_frames": [i * step for i in range(count)]}


def slider_constraints(record):
    """In-range ordinal evidence only, including censored endpoint choices."""
    levels = tuple(round(1 + .1 * i, 1) for i in range(7))
    chosen = float(record["chosen_level"])
    if chosen not in levels:
        raise ValueError(f"unsupported accepted slider level: {chosen}")
    censor = "at-most" if chosen == levels[0] else ("at-least" if chosen == levels[-1] else None)
    if record.get("censored") not in (None, censor):
        raise ValueError("accepted slider censor flag disagrees with chosen endpoint")
    return [(other, 1.0) for other in levels if other != chosen]


def accepted_slider_records(path):
    if not path.exists():
        return []
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("accepted") is False:
            continue
        slider_constraints(record)
        latest[record["shot"]] = record
    return list(latest.values())


def prepare(args):
    args.cache.mkdir(parents=True, exist_ok=True)
    root = args.data
    preference_path = root / "director/preferences.jsonl"
    slider_log = root / "director/slider.jsonl"
    preferences = [json.loads(line) for line in preference_path.read_text().splitlines() if line.strip()]
    inventory = load_json(root / "inventory-v2.json")["sources"]
    films_path = root / "inventory-films.json"
    if films_path.exists():
        inventory += load_json(films_path)["sources"]
    keys, key_hashes = {}, {}
    for name in ("calib", "calib2", "calib3", "calib5", "v4review2"):
        path = root / name / "key.json"
        if path.exists():
            doc = load_json(path)
            keys[name] = doc.get("pairs", doc)
            key_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"version": CACHE_VERSION, "width": args.width, "frames": args.frames,
                "damage_look": args.damage_look, "pairs": [], "shots": [], "census": [], "sliders": [],
                "preflight": load_json(root / "slider1/preflight16.json"), "key_hashes": key_hashes,
                "ratings_sha256": hashlib.sha256(preference_path.read_bytes()).hexdigest(),
                "slider_sha256": hashlib.sha256(slider_log.read_bytes()).hexdigest() if slider_log.exists() else None}
    metadata_cache = {}

    def metadata(path):
        key = str(path)
        if key not in metadata_cache:
            metadata_cache[key] = probe(path, args.ffprobe)
        return metadata_cache[key]

    def sample(path, role, geometry, fps, start=0, crop=None):
        return decode_frames(path, args.cache, role, *geometry, fps, start, crop,
                             args.frames, args.ffmpeg, metadata(path), args.reuse_cache)

    for line, pref in enumerate(preferences, 1):
        progress("prepare_pairs", completed=line - 1, total=len(preferences))
        label, weight, hard = preference_label(pref)
        setname, clip = pref.get("set", "review"), pref["clip"]
        credit = (setname, clip) in CREDIT_PAIRS
        row = {"line": line, "set": setname, "clip": clip, "pick": pref.get("pick"),
               "start": pref.get("start"), "hard": hard, "target": label,
               "credit": credit, "disposition": "excluded"}
        manifest["census"].append(row)
        entry = keys.get(setname, {}).get(clip)
        settings = side_settings(entry) if entry is not None else None
        if entry is not None and (entry.get("control") or settings["A"] == settings["B"]):
            row.update(hard=False, reason="identical A/B settings: control")
            continue
        if label is None:
            row["reason"] = "no explicit directional preference"
            continue
        row["disposition"] = "dropped"
        if setname == "review" and clip == "barbie_full44":
            review = root / "director/review"
            readme = (review / "README.txt").read_text()
            match = re.search(r"clip barbie_full44 start ([\d.]+)", readme)
            if match is None:
                raise ValueError("Barbie source start absent from review README")
            start = float(match.group(1))
            source = next(s for s in inventory if s["title"] == "barbie" and "Full Trailer" in Path(s["path"]).name)
            paths = [review / pref[side] for side in ("A", "B")]
            settings = {"A": {}, "B": {}}
        elif entry is not None:
            source = inventory_source(entry, inventory)
            paths = [root / setname / f"{clip}_{side}.mkv" for side in ("A", "B")]
            start = entry_start(entry)
            if pref.get("start") is not None and abs(float(pref["start"]) - start) > 0.001:
                raise ValueError(f"{setname}/{clip}: preference start does not match key")
            for side in ("A", "B"):
                if setname == "v4review2":
                    if entry[side] != pref[side] or settings[side].get("look") != pref.get("look"):
                        raise ValueError(f"{setname}/{clip}: {side} version/look disagrees with key")
                elif not all(settings[side].get(k) == v for k, v in pref[side].items()):
                    raise ValueError(f"{setname}/{clip}: {side} settings disagree with key")
        else:
            row["reason"] = "no exact set/clip key or review provenance"
            continue
        row.update(start=start, title=source["title"])
        absent = [p.name for p in paths if not p.is_file()]
        if absent:
            row["reason"] = "missing stored renders: " + ", ".join(absent)
            continue
        if source.get("role", "sdr") != "sdr":
            raise ValueError(f"non-SDR source in {setname}/{clip}")
        info, other_info = metadata(paths[0]), metadata(paths[1])
        for field in ("width", "height", "avg_frame_rate", "color_transfer", "color_primaries"):
            if info.get(field) != other_info.get(field):
                raise ValueError(f"{setname}/{clip}: A/B {field} differs")
        fps_num, fps_den = map(int, info["avg_frame_rate"].split("/"))
        fps = fps_num / fps_den
        geometry = (args.width, 2 * round(info["height"] * args.width / info["width"] / 2))
        crop = source.get("crop", [source["width"], source["height"], 0, 0])
        if 2 * round(crop[1] * info["width"] / crop[0] / 2) != info["height"]:
            raise ValueError(f"{setname}/{clip}: source crop disagrees with render geometry")
        item = {"id": f"{setname}/{clip}", "raw_title": source["title"],
                "title": title_group(source["title"]), "y": label, "weight": weight, "hard": hard,
                "start": start, "crop": crop, "source": source["path"], "credit": credit,
                "settings": settings, "looks": {side: settings[side].get("look") for side in ("A", "B")}}
        item["A"] = sample(paths[0], "hdr", geometry, fps)
        item["B"] = sample(paths[1], "hdr", geometry, fps)
        item["S"] = sample(source["path"], "sdr", geometry, fps, start, crop)
        manifest["pairs"].append(item)
        row.update(disposition="kept", reason="exact key/source start/crop and original SDR decoded")
    progress("prepare_pairs", completed=len(preferences), total=len(preferences))
    shots = {s["shot_id"]: s for s in load_json(root / "slider1/shots.json")}
    records = accepted_slider_records(slider_log)
    manifest["slider_log_present"] = slider_log.exists()
    for index, record in enumerate(records):
        progress("prepare_sliders", completed=index, total=len(records))
        shot = shots[record["shot"]]
        paths = {str(round(1 + .1 * i, 1)): root / "slider1" / record["shot"] /
                 f"look_{1 + .1 * i:.1f}.mp4" for i in range(7)}
        info = metadata(paths["1.0"])
        num, den = map(int, info["avg_frame_rate"].split("/"))
        fps = num / den
        geometry = (args.width, 2 * round(info["height"] * args.width / info["width"] / 2))
        for path in paths.values():
            level_info = metadata(path)
            if any(info.get(k) != level_info.get(k) for k in ("width", "height", "avg_frame_rate", "color_transfer")):
                raise ValueError(f"{record['shot']}: slider level geometry/timing/transfer differs")
        item = {"record": record, "raw_title": shot["title"], "title": title_group(shot["title"]),
                "source": shot["path"], "start": shot["start"], "crop": shot["crop"],
                "seconds": shot.get("seconds", 6.0),
                "levels": {level: sample(path, "hdr", geometry, fps) for level, path in paths.items()},
                "S": sample(shot["path"], "sdr", geometry, fps, shot["start"], shot["crop"])}
        manifest["sliders"].append(item)
    progress("prepare_sliders", completed=len(records), total=len(records))
    for index, shot_id in enumerate(DAMAGE_SHOTS):
        progress("prepare_damage", completed=index, total=len(DAMAGE_SHOTS))
        shot = shots[shot_id]
        path = root / "slider1" / shot_id / f"look_{args.damage_look:g}.mp4"
        info = metadata(path)
        num, den = map(int, info["avg_frame_rate"].split("/"))
        fps = num / den
        geometry = (args.width, 2 * round(info["height"] * args.width / info["width"] / 2))
        if 2 * round(shot["crop"][1] * info["width"] / shot["crop"][0] / 2) != info["height"]:
            raise ValueError(f"{shot_id}: original SDR crop disagrees with render geometry")
        item = {"id": shot_id, "raw_title": shot["title"], "title": title_group(shot["title"]),
                "source": shot["path"], "start": shot["start"], "crop": shot["crop"]}
        item["H"] = sample(path, "hdr", geometry, fps)
        item["S"] = sample(shot["path"], "sdr", geometry, fps, shot["start"], shot["crop"])
        manifest["shots"].append(item)
    progress("prepare_damage", completed=len(DAMAGE_SHOTS), total=len(DAMAGE_SHOTS))
    validate_manifest(manifest)
    (args.cache / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    progress("prepare_complete", pairs=len(manifest["pairs"]), sliders=len(manifest["sliders"]))
    return manifest


def validate_manifest(manifest):
    if manifest["version"] != CACHE_VERSION:
        raise ValueError("source manifest schema changed; prepare the exact review references again")
    missing = [r for r in manifest["census"] if r["disposition"] == "dropped"]
    if missing:
        raise ValueError(f"{len(missing)} unresolved rated pairs; inspect preparation census")
    for row in [*manifest["pairs"], *manifest["sliders"], *manifest["shots"]]:
        reference = row["S"]["identity"]
        command = reference["command"]
        if reference["role"] != "sdr" or Path(command[command.index("-i") + 1]) != Path(row["source"]):
            raise ValueError("cached reference is not the original SDR source")
        if abs(float(command[command.index("-ss") + 1]) - float(row["start"])) > 0.000501:
            raise ValueError("cached SDR seek does not match the rated window")
        expected_crop = "crop=" + ":".join(map(str, row["crop"]))
        if expected_crop not in command[command.index("-vf") + 1].split(","):
            raise ValueError("cached SDR crop does not match the rated window")
        if not row.get("raw_title"):
            raise ValueError("raw source title is required for title-held-out grouping")


def pixel_design(manifest):
    validate_manifest(manifest)
    X, labels, weights, titles, ids, hard, credit, looks = [], [], [], [], [], [], [], []
    peaks, damage_rows, damage_names, damage_titles, damage_ids, direct, skipped = [], [], [], [], [], [], []
    decisions, sliders_detail = [], []
    for index, row in enumerate(manifest["pairs"]):
        progress("features_pairs", completed=index, total=len(manifest["pairs"]))
        arrays = {side: np.load(row[side]["array"], allow_pickle=False) for side in ("A", "B", "S")}
        if arrays["A"].shape != arrays["B"].shape or arrays["A"].shape != arrays["S"].shape:
            raise ValueError(f"{row['id']}: frame arrays are not aligned")
        vectors_a, vectors_b = [], []
        for a, b, s in zip(arrays["A"], arrays["B"], arrays["S"]):
            ref = sdr_to_linear(s)
            masks = regions(ref)
            vectors_a.append(feature_vector(hdr_to_linear(a), ref, masks))
            vectors_b.append(feature_vector(hdr_to_linear(b), ref, masks))
        a, b = np.mean(vectors_a, axis=0), np.mean(vectors_b, axis=0)
        title = title_group(row["raw_title"])
        X.append(b - a)
        labels.append(row["y"])
        hard.append(row["hard"])
        weights.append(row["weight"])
        titles.append(title)
        ids.append(row["id"])
        credit.append(bool(row["credit"]))
        looks.append([row["looks"][side] if row["looks"][side] is not None else np.nan for side in ("A", "B")])
        decisions.append({"id": row["id"], "title": title, "kind": "pair", "hard": row["hard"],
                          "credit": row["credit"], "features": [a.tolist(), b.tolist()],
                          "target": [1 - row["y"], row["y"]], "weight": row["weight"],
                          "looks": row["looks"], "source": row["source"], "start": row["start"]})
    progress("features_pairs", completed=len(manifest["pairs"]), total=len(manifest["pairs"]))
    for index, slider in enumerate(manifest["sliders"]):
        progress("features_sliders", completed=index, total=len(manifest["sliders"]))
        ref_frames = np.load(slider["S"]["array"], allow_pickle=False)
        refs = [sdr_to_linear(frame) for frame in ref_frames]
        masks = [regions(ref) for ref in refs]
        vectors = {}
        for level, cached in slider["levels"].items():
            hdr_frames = np.load(cached["array"], allow_pickle=False)
            if hdr_frames.shape != ref_frames.shape:
                raise ValueError("slider HDR/reference frame arrays are not aligned")
            vectors[float(level)] = np.mean([feature_vector(hdr_to_linear(h), s, m)
                                           for h, s, m in zip(hdr_frames, refs, masks)], axis=0)
        record = slider["record"]
        chosen = float(record["chosen_level"])
        title = title_group(slider["raw_title"])
        neighbours = sum(Path(other["source"]) == Path(slider["source"])
                         and abs(float(other["start"]) - float(slider["start"])) < 0.5 * min(
                             float(other["seconds"]), float(slider["seconds"]))
                         for other in manifest["sliders"])
        weight = 1.0 / neighbours
        sliders_detail.append({"shot": record["shot"], "title": title, "chosen": chosen,
                               "censored": record.get("censored"), "weight": weight,
                               "vectors": {k: v.tolist() for k, v in vectors.items()}})
        alternatives = sorted(vectors)
        decisions.append({"id": f"slider/{record['shot']}", "title": title, "kind": "slider",
                          "hard": False, "credit": False, "features": [vectors[v].tolist() for v in alternatives],
                          "target": [float(v == chosen) for v in alternatives], "weight": weight,
                          "levels": alternatives, "chosen": chosen, "censored": record.get("censored")})
        constraints = slider_constraints(record)
        for other, _ in constraints:
            X.append(vectors[chosen] - vectors[other])
            labels.append(1.0)
            weights.append(weight / len(constraints))
            hard.append(False)
            titles.append(title)
            ids.append(f"slider/{record['shot']}/{chosen:g}>{other:g}")
            credit.append(False)
            looks.append([other, chosen])
    progress("features_sliders", completed=len(manifest["sliders"]), total=len(manifest["sliders"]))
    for index, shot in enumerate(manifest["shots"]):
        progress("features_damage", completed=index, total=len(manifest["shots"]))
        hdr = np.load(shot["H"]["array"], allow_pickle=False)
        sdr = np.load(shot["S"]["array"], allow_pickle=False)
        if hdr.shape != sdr.shape:
            raise ValueError("damage HDR/reference frame arrays are not aligned")
        rows, diagnostics = {n: [] for n in DAMAGE_NAMES}, {n: [] for n in DAMAGE_NAMES}
        for frame, (h, s) in enumerate(zip(hdr, sdr)):
            clean, ref = hdr_to_linear(h), sdr_to_linear(s)
            peaks.append({"shot": shot["id"], "frame": frame, "max_nits": float(clean.max())})
            masks = regions(ref)
            base = feature_vector(clean, ref, masks)
            clean_self = feature_vector(clean, clean, masks)
            for name in DAMAGE_NAMES:
                changed, reason = damage(clean, name, masks)
                if changed is None:
                    skipped.append({"shot": shot["id"], "frame": frame, "damage": name, "reason": reason})
                    continue
                rows[name].append((base, feature_vector(changed, ref, masks)))
                diagnostics[name].append(feature_vector(changed, clean, masks) - clean_self)
        title = title_group(shot["raw_title"])
        for name in DAMAGE_NAMES:
            if rows[name]:
                a, b = np.mean(rows[name], axis=0)
                damage_rows.append(b - a)
                damage_names.append(name)
                direct.append(np.mean(diagnostics[name], axis=0))
                damage_titles.append(title)
                damage_ids.append(shot["id"])
                decisions.append({"id": f"damage/{shot['id']}/{name}", "title": title, "kind": "damage",
                                  "hard": False, "credit": False, "damage": name,
                                  "features": [a.tolist(), b.tolist()], "target": [1.0, 0.0], "weight": 0.5})
    progress("features_damage", completed=len(manifest["shots"]), total=len(manifest["shots"]))
    data = {"X": np.asarray(X), "y": np.asarray(labels), "weights": np.asarray(weights),
            "hard": np.asarray(hard), "margins": np.zeros(len(labels)), "credit": np.asarray(credit),
            "titles": np.array(titles), "ids": ids, "looks": np.asarray(looks, dtype=np.float64),
            "DX": np.asarray(damage_rows).reshape(-1, len(FEAT_NAMES)),
            "damage_names": np.array(damage_names), "damage_titles": np.array(damage_titles),
            "damage_ids": damage_ids, "direct": np.asarray(direct), "skipped": skipped, "peaks": peaks,
            "sliders_detail": sliders_detail, "decisions": decisions}
    if len(data["DX"]) != len(data["damage_names"]) or len(data["X"]) != len(data["looks"]):
        raise ValueError("feature rows and fold identities differ in length")
    if not np.isfinite(data["X"]).all() or not np.isfinite(data["DX"]).all():
        raise ValueError("nonfinite preference features")
    return data


def kern(A, B, sv=1.0):
    """Odd RBF + linear covariance on differences: k(-a,b)=-k(a,b)."""
    dot = A @ B.T / A.shape[1]
    norms = (A * A).mean(axis=1)[:, None] + (B * B).mean(axis=1)[None, :]
    same = np.exp(-0.5 * np.maximum(norms - 2 * dot, 0))
    opposite = np.exp(-0.5 * np.maximum(norms + 2 * dot, 0))
    return sv * (0.5 * (same - opposite) + dot)


def probit_terms(f, y, weight, sigma, margin=0.0):
    """Expected signed-margin log likelihood; ordinary Bernoulli when margin=0."""
    zp, zn = (f - margin) / sigma, (-f - margin) / sigma
    positive, negative = log_ndtr(zp), log_ndtr(zn)
    constant = 0.5 * math.log(2 * math.pi)
    pos_mills = np.exp(-0.5 * zp * zp - constant - positive)
    neg_mills = np.exp(-0.5 * zn * zn - constant - negative)
    grad = weight * (y * pos_mills - (1 - y) * neg_mills) / sigma
    curvature = weight * (y * pos_mills * (pos_mills + zp) +
                          (1 - y) * neg_mills * (neg_mills + zn)) / sigma ** 2
    return float(weight @ (y * positive + (1 - y) * negative)), grad, curvature


def laplace_fit(X, y, weight, sv=1.0, sigma=1.0, margin=0.0, callback=None):
    if sigma < 1:
        raise ValueError("probit noise floor is 1; do not optimise away label noise")
    K = kern(X, X, sv) + 1e-8 * np.eye(len(X))
    alpha, f = np.zeros(len(X)), np.zeros(len(X))
    objective = probit_terms(f, y, weight, sigma, margin)[0]
    if callback is not None:
        callback({"iteration": 0, "max_iterations": 100, "loss": float(-objective / weight.sum())})
    for iteration in range(1, 101):
        _, grad, W = probit_terms(f, y, weight, sigma, margin)
        sqrtw = np.sqrt(W)
        L = np.linalg.cholesky(np.eye(len(X)) + sqrtw[:, None] * K * sqrtw[None, :])
        b = W * f + grad
        proposed = b - sqrtw * cho_solve((L, True), sqrtw * (K @ b))
        step = 1.0
        while step > 1e-8:
            new_alpha = alpha + step * (proposed - alpha)
            new_f = K @ new_alpha
            value = probit_terms(new_f, y, weight, sigma, margin)[0] - 0.5 * new_alpha @ new_f
            if value >= objective - 1e-12:
                break
            step *= 0.5
        change = np.max(np.abs(new_f - f))
        alpha, f, objective = new_alpha, new_f, value
        if callback is not None:
            callback({"iteration": iteration, "max_iterations": 100, "loss": float(-objective / weight.sum())})
        if change < 1e-8:
            break
    else:
        raise RuntimeError("GP Laplace iteration did not converge")
    _, _, W = probit_terms(f, y, weight, sigma, margin)
    sqrtw = np.sqrt(W)
    L = np.linalg.cholesky(np.eye(len(X)) + sqrtw[:, None] * K * sqrtw[None, :])
    return {"kind": "gp", "X": X, "alpha": alpha, "L": L, "W": W, "sv": sv, "sigma": sigma,
            "n_iter": iteration, "train_loss": float(-objective / weight.sum())}


def laplace_predict(model, X):
    cross = kern(X, model["X"], model["sv"])
    mu = cross @ model["alpha"]
    V = solve_triangular(model["L"], np.sqrt(model["W"])[:, None] * cross.T, lower=True)
    variance = np.maximum(np.diag(kern(X, X, model["sv"])) - np.sum(V * V, axis=0), 0)
    return mu, variance, ndtr(mu / np.sqrt(model["sigma"] ** 2 + variance))


def bt_terms(f, y, weight, margin=0.0):
    positive, negative = expit(margin - f), expit(margin + f)
    loss = weight @ (y * np.logaddexp(0, margin - f) + (1 - y) * np.logaddexp(0, margin + f))
    grad = weight * ((1 - y) * negative - y * positive)
    curvature = weight * (y * positive * (1 - positive) + (1 - y) * negative * (1 - negative))
    return float(loss), grad, curvature


def lin_bt_fit(X, y, weight, l2=1.0, margin=0.0, callback=None):
    beta = np.zeros(X.shape[1])
    def objective(w):
        return bt_terms(X @ w, y, weight, margin)[0] + 0.5 * l2 * (w @ w)
    if callback is not None:
        callback({"iteration": 0, "max_iterations": 100, "loss": float(objective(beta) / weight.sum())})
    for iteration in range(1, 101):
        _, g, curvature = bt_terms(X @ beta, y, weight, margin)
        grad = X.T @ g + l2 * beta
        H = (X.T * curvature) @ X + l2 * np.eye(X.shape[1])
        delta = np.linalg.solve(H, grad)
        step, current = 1.0, objective(beta)
        while objective(beta - step * delta) > current and step > 1e-8:
            step *= 0.5
        beta -= step * delta
        if callback is not None:
            callback({"iteration": iteration, "max_iterations": 100, "loss": float(objective(beta) / weight.sum())})
        if np.max(np.abs(step * delta)) < 1e-8:
            break
    else:
        raise RuntimeError("linear BT iteration did not converge")
    _, _, curvature = bt_terms(X @ beta, y, weight, margin)
    H = (X.T * curvature) @ X + l2 * np.eye(X.shape[1])
    return {"kind": "linear", "beta": beta, "covariance": np.linalg.inv(H), "l2": l2,
            "n_iter": iteration, "train_loss": float(objective(beta) / weight.sum())}


def load_model(path, kind=None):
    """Load the selected default, or explicitly request 'gp'/'linear'. No pickle."""
    with np.load(path, allow_pickle=False) as saved:
        kind = str(saved["default"].item()) if kind is None else kind
        if kind not in ("gp", "linear"):
            raise ValueError(kind)
        if tuple(saved["feature_names"].tolist()) != FEAT_NAMES:
            raise ValueError("saved model feature schema differs from extract_pair")
        prefix = kind + "_"
        model = {k[len(prefix):]: saved[k].copy() for k in saved.files if k.startswith(prefix)}
    model["kind"] = kind
    return model


def predict(model, differences):
    """Return latent margin, posterior margin variance, and P(B>A)."""
    X = np.atleast_2d(differences) / model["scale"]
    if model["kind"] == "gp":
        return laplace_predict(model, X)
    mu = X @ model["beta"]
    variance = np.einsum("ij,jk,ik->i", X, model["covariance"], X)
    return mu, variance, expit(mu)




def logloss(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if y.shape != p.shape or not y.size or not np.isfinite(p).all():
        raise ValueError("log-loss requires matching, nonempty, finite observations")
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def accuracy(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if y.shape != p.shape or not y.size or not np.isfinite(p).all():
        raise ValueError("accuracy requires matching, nonempty, finite observations")
    return float(np.where(np.isclose(p, 0.5, rtol=0, atol=1e-12), 0.5, (p > 0.5) == y).mean())


def fixed_look_probability(a, b, look=1.25):
    da, db = abs(a - look), abs(b - look)
    return 0.5 if abs(da - db) <= 1e-9 else float(db < da)


def select_parameters(data, real, damages, kind):
    cache = data.setdefault("parameter_cache", {})
    key = (kind, real.tobytes(), damages.tobytes())
    if key in cache:
        return cache[key]
    grid = GP_GRID if kind == "gp" else BT_GRID
    scored = real & data["hard"] & ~data["credit"]
    if not scored.any():
        raise ValueError("hyperparameter selection has no held-out hard training picks")
    scores = []
    for params in grid:
        p = np.full(len(data["y"]), np.nan)
        for title in np.unique(data["titles"][scored]):
            held = real & (data["titles"] == title)
            train = real & ~held
            dtrain = damages & (data["damage_titles"] != title)
            model = fit_primary(data, train, dtrain, kind, params)
            p[held] = predict(model, data["X"][held])[2]
        scores.append({"params": params, "logloss": logloss(data["y"][scored], p[scored])})
    best = min(scores, key=lambda row: row["logloss"])
    cache[key] = (best["params"], scores)
    return cache[key]

def fit_primary(data, real, damages, kind, params, callback=None):
    """Primary narrative fit: credit rows excluded from design and scale; also held out at test."""
    use = real & ~data["credit"] if "credit" in data else real
    duse = damages
    X = np.vstack([data["X"][use], data["DX"][duse]])
    y = np.r_[data["y"][use], np.zeros(int(np.count_nonzero(duse)))]
    weights = np.r_[data["weights"][use], np.full(int(np.count_nonzero(duse)), 0.5)]
    margin = np.r_[data["margins"][use], np.zeros(int(np.count_nonzero(duse)))]
    scale = np.sqrt(np.average(X * X, axis=0, weights=weights))
    scale = np.where(scale < 1e-10, 1.0, scale)
    model = (laplace_fit if kind == "gp" else lin_bt_fit)(X / scale, y, weights, margin=margin,
                                                       callback=callback, **params)
    model["scale"], model["training_margins"] = scale, margin
    return model


def slider_oof(data, kind, fold_models):
    details = data["sliders_detail"]
    rows = []
    for slider in details:
        title = slider["title"]
        model = fold_models[(kind, title)]
        vecs = {float(level): np.asarray(vector, dtype=np.float64) for level, vector in slider["vectors"].items()}
        scores = {}
        for level, vector in vecs.items():
            differences = np.stack([vector - other for alternative, other in vecs.items() if alternative != level])
            scores[level] = float(predict(model, differences)[2].mean())
        order = sorted(scores, key=lambda level: (-scores[level], abs(level - 1.25), level))
        chosen = slider["chosen"]
        rank = sum(score > scores[chosen] + 1e-12 for score in scores.values())
        rank += 0.5 * sum(abs(score - scores[chosen]) <= 1e-12 for level, score in scores.items() if level != chosen)
        others = [s for s in details if s["title"] != title]
        constant = min(vecs, key=lambda level: (sum(s["weight"] * abs(level - s["chosen"]) for s in others),
                                               abs(level - 1.25), level))
        rows.append({"shot": slider["shot"], "title": title, "chosen": chosen, "pred_top": order[0],
                     "rank_err": float(rank), "scores": scores, "censored": slider["censored"],
                     "weight": slider["weight"], "const": constant,
                     "fixed_sel_err": abs(1.25 - chosen), "const_sel_err": abs(constant - chosen),
                     "sel_err": abs(order[0] - chosen)})
    def mean(key):
        return float(np.mean([row[key] for row in rows])) if rows else None
    return {"rows": rows, "mean_rank_err": mean("rank_err"), "mean_sel_err": mean("sel_err"),
            "fixed_mean_sel_err": mean("fixed_sel_err"), "const_mean_sel_err": mean("const_sel_err"),
            "scoring": "mean preference probability against the six real alternatives; no synthetic opponent"}

def evaluate(data, manifest=None):
    if len(data["damage_names"]) != len(data["DX"]) or set(data["damage_names"]) - set(DAMAGE_NAMES):
        raise ValueError("damage fold identities do not cover the feature rows")
    y = data["y"]
    hard = data["hard"] & ~data["credit"]
    real, damages = np.ones(len(y), bool), np.ones(len(data["DX"]), bool)
    predictions = {kind: np.full(len(y), np.nan) for kind in ("gp", "linear", "majority")}
    groups = np.unique(data["titles"])
    folds, fold_models = [], {}
    for index, title in enumerate(groups):
        held = data["titles"] == title
        train, dtrain = ~held, data["damage_titles"] != title
        ptr = train & ~data["credit"]
        record = {"title": str(title), "train_n": int(ptr.sum()), "test_n": int(held.sum()),
                  "scored_hard_n": int((held & hard).sum())}
        train_hard = ptr & data["hard"]
        predictions["majority"][held] = y[train_hard].mean() if train_hard.any() else 0.5
        for kind in ("gp", "linear"):
            progress("validation", model=kind, completed=index, total=len(groups))
            params, _ = select_parameters(data, train, dtrain, kind)
            model = fit_primary(data, train, dtrain, kind, params)
            fold_models[(kind, str(title))] = model
            predictions[kind][held] = predict(model, data["X"][held])[2]
            record[kind] = params
            available = hard & np.isfinite(predictions[kind])
            if available.any():
                progress("validation", model=kind, completed=index + 1, total=len(groups),
                         validation_logloss=logloss(y[available], predictions[kind][available]),
                         validation_accuracy=accuracy(y[available], predictions[kind][available]))
        folds.append(record)
    scores = {kind: {"n": int(hard.sum()), "accuracy": accuracy(y[hard], p[hard]), "logloss": logloss(y[hard], p[hard])}
              for kind, p in predictions.items()}
    default = min(("linear", "gp"), key=lambda kind: scores[kind]["logloss"])
    fixed_indices = [i for i, identity in enumerate(data["ids"]) if identity.startswith("calib5/") and hard[i]
                     and np.isfinite(data["looks"][i]).all()]
    fixed_probabilities = np.array([fixed_look_probability(*data["looks"][i]) for i in fixed_indices])
    fixed = {"n": len(fixed_indices), "scope": "calib5 hard noncredit pairs only", "logloss": None,
             "accuracy": accuracy(y[fixed_indices], fixed_probabilities) if fixed_indices else None,
             "reason": "deterministic distance-to-1.25 heuristic; equal distances receive half credit"}
    final, grids, models = {}, {}, {}
    for kind in ("gp", "linear"):
        final[kind], grids[kind] = select_parameters(data, real, damages, kind)
        callback = lambda values, name=kind: progress("fit", model=name, **values)
        models[kind] = fit_primary(data, real, damages, kind, final[kind], callback=callback)
    lodo_p = {kind: np.full(len(data["DX"]), np.nan) for kind in ("gp", "linear")}
    lodo = []
    for index, name in enumerate(DAMAGE_NAMES):
        held = data["damage_names"] == name
        row = {"damage": name, "n": int(held.sum())}
        for kind in ("gp", "linear"):
            if held.any():
                params, _ = select_parameters(data, real, ~held, kind)
                row[kind + "_parameters"] = params
                probabilities = predict(fit_primary(data, real, ~held, kind, params), data["DX"][held])[2]
                lodo_p[kind][held] = probabilities
                row[kind] = float(np.mean(probabilities < 0.5))
            else:
                row[kind] = None
        lodo.append(row)
        progress("damage_validation", completed=index + 1, total=len(DAMAGE_NAMES), scored=int(held.sum()))
    for probabilities in lodo_p.values():
        if not np.isfinite(probabilities).all():
            raise ValueError("damage evaluation left unscored rows; refusing a fabricated aggregate")
    slider_models = {kind: slider_oof(data, kind, fold_models) for kind in ("gp", "linear")}
    credit_eval = None
    credit = data["credit"] & data["hard"]
    if credit.any():
        probabilities = predictions[default][credit]
        credit_eval = {"n": int(credit.sum()), "accuracy": accuracy(y[credit], probabilities),
                       "logloss": logloss(y[credit], probabilities),
                       "ids": [data["ids"][i] for i in np.where(credit)[0]], "scope": "whole-title-out"}
    return {"scores": scores, "default": default, "predictions": {kind: values.tolist() for kind, values in predictions.items()},
            "folds": folds, "parameters": final, "grids": grids, "lodo": lodo,
            "slider": slider_models[default], "slider_models": slider_models,
            "fixed125": fixed, "credit_sensitivity": credit_eval, "damage_scored_n": len(data["DX"]),
            "damage_accuracy": {kind: float(np.mean(p < 0.5)) if len(p) else None for kind, p in lodo_p.items()}}, models

def shares(model, differences):
    X = differences / model["scale"]
    contributions = {}
    if model["kind"] == "linear":
        terms = X * model["beta"]
        for name, features in DEFECT_GROUPS.items():
            idx = [FEAT_NAMES.index(f) for f in features]
            contributions[name] = float(np.abs(terms[:, idx]).sum(axis=1).mean())
    else:
        base = laplace_predict(model, X)[0]
        for name, features in DEFECT_GROUPS.items():
            reduced = X.copy()
            reduced[:, [FEAT_NAMES.index(f) for f in features]] = 0
            contributions[name] = float(np.abs(base - laplace_predict(model, reduced)[0]).mean())
    total = sum(contributions.values())
    return {k: v / total if total else 0.0 for k, v in contributions.items()}


def self_check():
    assert preference_label({"pick": "B-weak"}) == (0.7, 1.0, False)
    assert preference_label({"pick": "B", "strength": "slight"}) == (0.7, 1.0, False)
    assert preference_label({"pick": "A-implied"}) == (None, 0.0, False)
    assert preference_label({"pick": "same"}) == (0.5, 1.0, False)
    endpoint = slider_constraints({"chosen_level": 1.0, "censored": "at-most"})
    assert len(endpoint) == 6 and all(level > 1.0 for level, _ in endpoint)
    assert len(slider_constraints({"chosen_level": 1.6, "censored": "at-least"})) == 6
    levels = np.array([0.0, 0.1, 1.0, 100.0, 203.0, 1000.0, 10000.0])
    np.testing.assert_allclose(inv_pq(pq_encode(levels)), levels, atol=2e-8, rtol=1e-10)
    np.testing.assert_allclose(inv_pq(np.array([0.508078421517399])), [100], atol=1e-8)
    rgb = np.array([[[100., 60., 30.], [20., 50., 80.]]])
    np.testing.assert_allclose(ictcp_to_rgb(rgb_to_ictcp(rgb)), rgb, atol=1e-8)
    mask = np.array([[True, False]])
    rotated = ictcp_hue_rotate(rgb, 5, mask)
    np.testing.assert_array_equal(rotated[~mask], rgb[~mask])
    old, new = rgb_to_ictcp(rgb)[mask], rgb_to_ictcp(rotated)[mask]
    observed = np.degrees(np.arctan2(new[:, 2], new[:, 1]) - np.arctan2(old[:, 2], old[:, 1]))
    np.testing.assert_allclose(observed, [5], atol=1e-7)
    ramp = np.repeat(np.linspace(1, 200, 100).reshape(10, 10, 1), 3, axis=2)
    masks = regions(ramp, detect=False)
    clean = extract_pair(ramp, ramp, masks)
    lifted, _ = damage(ramp, "black_lift_0.2nit", masks)
    np.testing.assert_allclose(extract_pair(lifted, ramp, masks)["black_floor"], .2, atol=1e-10)
    tinted, _ = damage(ramp, "white_tint", masks)
    assert extract_pair(tinted, ramp, masks)["near_white_tint"] > clean["near_white_tint"]
    clipped, _ = damage(ramp, "clip", masks)
    assert extract_pair(clipped, ramp, masks)["highlight_clip"] > clean["highlight_clip"]
    f, y = np.array([-2., -.3, .4, 2.]), np.array([0., 0.3, 0.7, 1.])
    weight, sigma = np.array([0.5, 1.0, 0.6, 2.0]), 1.25
    margin = np.array([0.1, 0.3, 0.2, 0.5])
    eps = 1e-5
    for terms, curvature_sign in ((lambda v: probit_terms(v, y, weight, sigma, margin), -1),
                                   (lambda v: bt_terms(v, y, weight, margin), 1)):
        _, grad, curvature = terms(f)
        for j in range(len(f)):
            step = np.zeros_like(f)
            step[j] = eps
            plus, minus = terms(f + step), terms(f - step)
            np.testing.assert_allclose((plus[0] - minus[0]) / (2 * eps), grad[j], atol=1e-8)
            np.testing.assert_allclose(curvature_sign * (plus[1][j] - minus[1][j]) / (2 * eps), curvature[j], atol=1e-8)
    X = np.array([[1., .2], [2., .5], [-.3, -1.]])
    labels = np.array([1., 1., 0.])
    probes = np.array([[1., .2], [0., 0.], [-1., -.2]])
    for kind, model in (("gp", laplace_fit(X, labels, np.ones(3))),
                        ("linear", lin_bt_fit(X, labels, np.ones(3)))):
        model["scale"] = np.ones(2)
        mu, variance, p = predict(model, probes)
        assert p[0] > 0.5 and p[2] < 0.5 and np.isfinite(variance).all(), kind
        np.testing.assert_allclose(p[0] + p[2], 1, atol=1e-10)
        np.testing.assert_allclose(p[1], .5, atol=1e-10)
        swapped = (laplace_fit if kind == "gp" else lin_bt_fit)(-X, 1 - labels, np.ones(3))
        swapped["scale"] = np.ones(2)
        np.testing.assert_allclose(predict(swapped, probes)[2], p, atol=1e-8)
        if kind == "gp":
            np.testing.assert_allclose(p, ndtr(mu / np.sqrt(model["sigma"] ** 2 + variance)), atol=1e-12)
            K = kern(X, X) + np.eye(3) * 1e-8
            _, stationary_grad, _ = probit_terms(K @ model["alpha"], labels, np.ones(3), model["sigma"])
            np.testing.assert_allclose(model["alpha"], stationary_grad, atol=1e-7)
            cross = kern(probes, X)
            direct_var = np.diag(kern(probes, probes) - cross @ np.linalg.solve(
                K + np.diag(1 / model["W"]), cross.T))
            np.testing.assert_allclose(variance, direct_var, atol=1e-8)
    for fit_model in (laplace_fit, lin_bt_fit):
        examples, labels = np.array([[1.], [-1.]]), np.array([1., 0.])
        baseline = fit_model(examples, labels, np.ones(2))
        separated = fit_model(examples, labels, np.ones(2), margin=.5)
        baseline["scale"] = separated["scale"] = np.ones(1)
        before, after = predict(baseline, examples)[0], predict(separated, examples)[0]
        assert after[0] > before[0] and after[1] < before[1]
    return "PQ anchors/round-trip; ICtCp masked +5deg hue; pixel defect responses; soft/margin probit and BT finite-difference gradients/curvatures; GP/BT sign, swap symmetry, zero-difference, MAP stationarity and posterior variance; censored slider constraints and positive-margin separation checks passed"


def reliability(y, p):
    rows = []
    p = np.asarray(p)
    for lo, hi in zip(np.arange(0, 1, .2), np.arange(.2, 1.01, .2)):
        m = (p >= lo) & (p < hi if hi < .999 else p <= 1)
        if m.any():
            rows.append(f"| {lo:.1f}–{hi:.1f} | {m.sum()} | {p[m].mean():.3f} | {y[m].mean():.3f} |")
    return rows


def preflight_text(records):
    def maximum(values):
        return max((float(v) for v in values if v is not None), default=None)
    def text(value):
        return "n/a" if value is None else f"{value:.10g}"
    full = all(r.get("order") == "D>J>V" for r in records)
    apl = maximum(r.get("apl_ratio") for r in records)
    outside = maximum(r.get("outside_2020") for r in records)
    hue95 = maximum((r.get("hue_p95") or {}).get("p95") for r in records)
    hue_max = maximum((r.get("hue_p95") or {}).get("max") for r in records)
    skin95 = maximum(r.get("skin", {}).get("hue_p95_deg") for r in records)
    faces = sum(r.get("skin", {}).get("faces", 0) for r in records)
    if full:
        samples = sum(len(r["sampled_frames"]) for r in records)
        frames = sum(r["decoded_frames"] for r in records)
        violations = [{"shot": r["shot"], **v} for r in records for v in r["violations"]]
        scope = (f"## Preflight (full temporal processing, sampled checks)\n\n"
                 f"{len(records)} six-second shots; native **D>J>V**, ShotWhite enabled, looks 1.25 and 1.6. "
                 f"All {frames} frames processed in sequence; **{samples} sampled frames** checked. "
                 "This validates the sampled outputs with full temporal state, not every output frame.\n\n")
        tolerance = "; ".join(f"{r['shot']}: APL {r['apl_tolerance']:g}, gamut {r['gamut_tolerance_nits']:g} nit"
                              for r in records[:1])
        tail = f"Violation list: `{json.dumps(violations)}`. Tolerance example: {tolerance}."
    else:
        scope = (f"## Preflight (original first-frame evidence)\n\n"
                 f"{len(records)} shots, native **J>V**, one first frame per shot, look 1.6 versus 1.25. "
                 "This is not full D>J>V or a full-session certification.\n\n")
        violations = [r["shot"] for r in records if
                      (r.get("apl_ratio") is not None and r["apl_ratio"] > 1.1 + 1e-6) or r["outside_2020"] > 0]
        tail = (f"Material APL/gamut violations at 1e-6 APL tolerance: `{violations}`. "
                "The original code flags slider18 because 1.1000002298 exceeds 1.1 + 1e-9; "
                "the excess is 2.30e-7, within numerical tolerance. The separately reported x265 MaxFALL "
                "mismatch (127 vs 63) is container metadata, not the cause of that code's APL flag.")
    return (scope + f"Reported maximum APL ratio **{text(apl)}**, maximum out-of-BT.2020 fraction **{text(outside)}**. "
            f"Worst sampled hue p95 **{text(hue95)}°**, pixel maximum **{text(hue_max)}°**. "
            f"YuNet face instances: {faces}; worst sampled skin-hue p95 **{text(skin95)}°**.\n\n" + tail)


def report(args, manifest, data, results, models, checks):
    path = args.report or ROOT / "results-postreview-loupe.md"
    primary = data["hard"] & ~data["credit"]
    pairs = [row for row in manifest["pairs"] if not row["credit"]]
    default = results["default"]
    def number(value):
        return "unavailable" if value is None else f"{value:.4f}"
    lines = ["# Loupe post-review: corrected reference pairing and choice evaluation", "",
             "This supersedes the invalid post-review cache v4: most source seeks there were incorrectly 44.56 s, "
             "damage identities were missing, and one baseline was unfilled. No scores from that cache are accepted.", "",
             "## Data and supervision", "",
             f"{len(manifest['census'])} recorded A/B responses; {len(manifest['pairs'])} paired records resolved; "
             f"{len(pairs)} primary noncredit records ({int(primary.sum())} hard, "
             f"{sum(not row['hard'] and row['y'] != .5 for row in pairs)} weak, "
             f"{sum(not row['hard'] and row['y'] == .5 for row in pairs)} ties). "
             f"{len(manifest['sliders'])} independent slider records before overlap down-weighting; "
             f"{sum(bool(row['record'].get('censored')) for row in manifest['sliders'])} endpoint choices.", "",
             "Controls, ambiguous observations and the archived hotkey-reset answers are excluded. "
             "Credits identified by the reviewer remain in the raw record but not primary training or scoring. "
             "An endpoint means best among the seven offered levels, not an optimum beyond the offered range. "
             "No rankings among unchosen levels or distance-based margins are invented. "
             "The pairwise baseline splits one slider choice equally over six comparisons; the PL model uses one seven-way choice. "
             "Overlapping slider windows split one scene's weight. Room metadata is not a feature.", "",
             f"Each render uses {manifest['frames']} sampled frames, {manifest['width']} pixels wide, "
             "with the original SDR reference, exact source start and crop. SDR uses gamma 2.4 and BT.709→BT.2020; "
             "HDR uses ST 2084 and BT.2020. These are sampled image features, not full-video temporal certification. "
             "All raw title identities are retained and regrouped consistently across trailers, films and series. "
             "Distinct Matrix and Dune films are separate title groups; franchise correlation remains a limitation.", "",
             "## Nested held-title A/B results", "",
             f"{int(primary.sum())} hard primary decisions across {len(set(data['titles'][primary]))} title groups. "
             "Training, scaling and inner hyperparameter selection exclude the outer title, including its damage examples. "
             "Exactly 0.5 predictions receive half credit, not an automatic A win.", "",
             "| Model | Hard decisions | Accuracy | Log-loss |", "|---|---:|---:|---:|"]
    for kind, score in results["scores"].items():
        lines.append(f"| {kind} | {score['n']} | {number(score['accuracy'])} | {number(score['logloss'])} |")
    lines += ["", f"Pairwise candidate selected for A/B: **{default}**. Selection uses these OOF scores; "
              "a separate blind validation is still required. Parameter choices: `" + json.dumps(results["parameters"], sort_keys=True) + "`.", "",
              "The fixed-look A/B heuristic is scoped to new calib5 hard noncredit comparisons, not old rounds "
              "that helped choose 1.25. It has no calibrated probability or log-loss: "
              f"n={results['fixed125']['n']}, accuracy={number(results['fixed125']['accuracy'])}.", "",
              "### Reliability of selected pairwise candidate", "",
              "| Probability bin | n | Mean p(B) | Observed B rate |", "|---|---:|---:|---:|"]
    lines += reliability(data["y"][primary], np.asarray(results["predictions"][default])[primary])
    lines += ["", "## Held-title slider selection", "",
              "Pairwise models rank candidates by their mean predicted win probability against the six real alternatives. "
              "They no longer compare against a synthetic average image. Errors measure distance to the selected offered "
              "level, not to an inferred continuous optimum. The fitted constant minimises training-only weighted absolute error. "
              "Fixed 1.25 is a numeric policy baseline, not one of the seven selectable levels.", "",
              "| Pairwise model | Mean selected-level error | Fixed 1.25 error | Training-only constant error | Mean rank error |",
              "|---|---:|---:|---:|---:|"]
    for kind, score in results["slider_models"].items():
        lines.append(f"| {kind} | {number(score['mean_sel_err'])} | {number(score['fixed_mean_sel_err'])} | "
                     f"{number(score['const_mean_sel_err'])} | {number(score['mean_rank_err'])} |")
    choice = results.get("choice")
    if choice is not None:
        lines += ["", "## Shared-utility Bradley–Terry / Plackett–Luce comparison", "",
                  choice["objective"] + ". Linear utility and elementwise-quadratic utility use the same visual feature vector. "
                  "Quadratic utility can represent an interior optimum; an odd function of feature differences generally "
                  "cannot do so when changes along the look axis are approximately linear. "
                  "Inner selection uses " + choice["hyperparameter_selection"] + ". "
                  "The optional nonlinear GP remains a pairwise baseline, not a scalar utility model.", "",
                  "| Choice model | Hard A/B accuracy | Hard A/B log-loss | Slider mean error | Slider title-mean error | Choice NLL | Prior NLL |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for kind, score in choice["models"].items():
            slider = score["slider"]
            lines.append(f"| {kind} | {number(score['hard_ab']['accuracy'])} | {number(score['hard_ab']['logloss'])} | "
                         f"{number(slider['mean_sel_err'])} | {number(slider['title_mean_sel_err'])} | "
                         f"{number(slider['mean_nll'])} | {number(slider['mean_prior_nll'])} |")
        selected = choice["selected"]
        lines += ["", f"Best choice candidate: **{selected}**. Teacher gate: **{choice['teacher_gate']}** against "
                  f"the best fixed/training-only constant title-mean error {number(choice['teacher_baseline_mae'])}. "
                  + choice["selection_caveat"] + ". Uniform seven-way NLL is ln(7), about 1.946. "
                  "The prior uses training-title slider counts only. No validation mappings are printed in live progress."]
    lines += ["", "## Damage evaluation", "",
              "Leave one named damage type/magnitude out, not an entire defect family or unseen source title. "
              "Real-pixel damage uses the original SDR as reference. No-op damages are explicitly skipped. "
              "Every feature row must belong to exactly one scored damage fold; absent folds cannot produce a PASS.", "",
              "| Type | Scored rows | GP accuracy | Linear accuracy |", "|---|---:|---:|---:|"]
    for row in results["lodo"]:
        lines.append(f"| {row['damage']} | {row['n']} | {number(row['gp'])} | {number(row['linear'])} |")
    damage = results["damage_accuracy"][default]
    covered = all(row["n"] > 0 for row in results["lodo"])
    passed = covered and damage is not None and damage >= .9
    lines += ["", f"Selected pairwise model: {number(damage)} over {results['damage_scored_n']} scored rows; "
              f"coverage plus ≥0.9 gate: **{'PASS' if passed else 'MISS'}**. No damage target is used to select hyperparameters.", "",
              "## Reproducibility and live progress", "",
              f"Cache: `{args.cache.resolve()}`; source manifest schema {CACHE_VERSION}. "
              "`manifest.json` records every source seek/crop/decoder command and rating/key fingerprints; "
              "`results.json` contains the full census and predictions. `features.npz` uses numeric/string arrays only "
              "and loads with allow_pickle=False. The original v0 report is historical, not a result of this refit.", "",
              "`progress.jsonl` mirrors the live job output: phase, completed/total folds, accepted optimizer iteration, "
              "iteration limit, objective loss and elapsed time. Loupe iterations are not SD-net epochs. "
              "No fictional ETA or withheld clip identities are emitted.", "",
              "Numerical checks: " + checks + ".", "",
              f"Ratings SHA256: `{manifest['ratings_sha256']}`. Slider SHA256: `{manifest['slider_sha256']}`.", "",
              "## Record dispositions", "",
              "| Line | Pair | Source start | Disposition | Credit | Reason |", "|---:|---|---:|---|---|---|"]
    for row in manifest["census"]:
        lines.append(f"| {row['line']} | {row['set']}/{row['clip']} | {row.get('start')} | "
                     f"{row['disposition']} | {row['credit']} | {row['reason']} |")
    lines += ["", "## Limits", "",
              "Small, correlated dataset from one observer. These are cross-validation comparisons used for development, "
              "not a fresh blind quality win. Source masks and three sampled frames can miss localized/temporal defects. "
              "The 17 pixel features are not interchangeable with the old ten aggregate features. "
              "No full film relabelling or SD training is certified by this report.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    catalog_path = ROOT / "docs/MODEL_CATALOG.md"
    rows = catalog_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(rows):
        if line.startswith("| **Loupe** |"):
            fields = line.split("|")
            fields[2] = " Critic: corrected pixel-feature BT/GP baselines plus shared-utility BT/PL choice models "
            fields[5] = " Exact source-matched A/B and slider choices; credits/controls excluded from primary fit "
            fields[7] = (f" Corrected refit: {int(primary.sum())} hard pairs, {len(manifest['sliders'])} sliders; "
                         f"pairwise default {default}; " + (f"PL teacher gate {choice['teacher_gate']}" if choice else "PL pending") + " ")
            rows[index] = "|".join(fields)
    catalog_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    global PROGRESS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=Path("G:/state-aware"))
    parser.add_argument("--cache", type=Path, default=ROOT / "cmake-build-director/loupe-pixels-v5")
    parser.add_argument("--reuse-cache", type=Path, action="append", default=[])
    parser.add_argument("--progress-log", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--frames", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--damage-look", type=float, default=1.2)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    if args.prepare_only and args.offline:
        parser.error("--prepare-only and --offline are mutually exclusive")
    PROGRESS = Progress("Loupe", args.progress_log or args.cache / "progress.jsonl")
    progress("starting", mode="prepare" if args.prepare_only else "fit")
    with threadpool_limits(limits=1):
        cv2.setNumThreads(1)
        checks = self_check()
        print(checks, flush=True)
        if args.self_check_only:
            return
        manifest = load_json(args.cache / "manifest.json") if args.offline else prepare(args)
        validate_manifest(manifest)
        if args.prepare_only:
            return
        data = pixel_design(manifest)
        np.savez(args.cache / "features.npz", **{key: value for key, value in data.items() if isinstance(value, np.ndarray)})
        (args.cache / "choice-data.json").write_text(json.dumps({"feature_names": FEAT_NAMES,
            "ratings_sha256": manifest["ratings_sha256"], "slider_sha256": manifest["slider_sha256"],
            "decisions": data["decisions"]}, indent=2, allow_nan=False), encoding="utf-8")
        results, models = evaluate(data, manifest)
        from loupe_choice_eval import evaluate_choices
        results["choice"], choice_models = evaluate_choices(data["decisions"], progress)
        serializable = {name: {key: value.tolist() if isinstance(value, np.ndarray) else value
                              for key, value in model.items()} for name, model in choice_models.items()}
        (args.cache / "choice-models.json").write_text(json.dumps({"selected": results["choice"]["selected"],
            "teacher_gate": results["choice"]["teacher_gate"], "feature_names": FEAT_NAMES,
            "models": serializable}, indent=2, allow_nan=False), encoding="utf-8")
        report(args, manifest, data, results, models, checks)
        payload = {"default": results["default"], "feature_names": np.array(FEAT_NAMES)}
        for kind, model in models.items():
            payload.update({kind + "_" + k: v for k, v in model.items()})
        np.savez(args.cache / "model.npz", **payload)
        evidence = {**results, "checks": checks, "feature_names": FEAT_NAMES, "ids": data["ids"],
                    "y": data["y"].tolist(), "hard": data["hard"].tolist(), "titles": data["titles"].tolist(),
                    "weights": data["weights"].tolist(), "credit": data["credit"].tolist(), "peaks": data["peaks"],
                    "skipped": data["skipped"], "census": manifest["census"],
                    "ratings_sha256": manifest["ratings_sha256"], "slider_sha256": manifest["slider_sha256"],
                    "code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                    for name in ("loupe.py", "loupe_choice.py", "loupe_choice_eval.py")}}
        (args.cache / "results.json").write_text(json.dumps(evidence, indent=2, allow_nan=False), encoding="utf-8")
        progress("complete", hard_pairs=int((data["hard"] & ~data["credit"]).sum()),
                 sliders=len(manifest["sliders"]), teacher_gate=results["choice"]["teacher_gate"])
        print(json.dumps({"default": results["default"], "scores": results["scores"],
                          "choice_selected": results["choice"]["selected"], "teacher_gate": results["choice"]["teacher_gate"],
                          "damage_accuracy": results["damage_accuracy"], "damage_n": len(data["DX"])}), flush=True)
if __name__ == "__main__":
    main()
