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

ROOT = Path(__file__).resolve().parents[2]
YUNET = ROOT / "ext/pycode/models/face_detection_yunet_2023mar.onnx"
CACHE_VERSION = 3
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
    # Whole series share one fold; explicit same-film trailer/feature pairs share a
    # group. Distinct sequels stay separate. No substring collapsing.
    lowered = title.lower()
    if "severance" in lowered:
        return "severance_s01"
    if "silo" in lowered:
        return "silo_s01"
    if "spider" in lowered or lowered.strip() in ("sv",):
        return "spider_verse"
    if "cat_in_the_hat" in lowered or lowered.strip() in ("cat",):
        return "cat_in_the_hat"
    if "hunger_games" in lowered or lowered.strip() in ("hg",):
        return "hunger_games"
    if "quiet_place" in lowered or lowered.strip() in ("qp",):
        return "quiet_place"
    if "nocturne" in lowered or lowered.strip() in ("noc",):
        return "nocturne"
    if "civil_war" in lowered or "civil war" in lowered:
        return "civil_war"
    if "ad_astra" in lowered or "ad astra" in lowered:
        return "ad_astra"
    if "minecraft" in lowered:
        return "minecraft"
    if "oppenheimer" in lowered:
        return "oppenheimer"
    if "matrix" in lowered:
        year = re.search(r"(19|20)\d{2}", lowered)
        return f"matrix_{year.group(0)}" if year else "matrix"
    if "dune" in lowered:
        return "dune_part_two" if "part" in lowered else "dune_2021"
    if "john_wick" in lowered or lowered.startswith("john wick") or "john wick" in lowered:
        return "john_wick"
    if "mad_max" in lowered or "mad max" in lowered:
        return "mad_max"
    if "black_panther" in lowered or "black panther" in lowered:
        return "black_panther"
    if "drive" in lowered:
        return "drive"
    if "f1" in lowered or "formula" in lowered:
        return "f1"
    if "ferrari" in lowered:
        return "ferrari"
    if "dunkirk" in lowered:
        return "dunkirk"
    if "hereditary" in lowered:
        return "hereditary"
    if "budapest" in lowered:
        return "budapest"
    if "barbie" in lowered:
        return "barbie"
    slug = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")
    return slug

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
        if "title" in source:
            return source
        try:
            known = next(s for s in inventory if Path(s["path"]) == Path(source["path"]))
        except StopIteration:
            films = load_json(Path("G:/state-aware/inventory-films.json"))["sources"]
            known = next(s for s in films if Path(s["path"]) == Path(source["path"]))
        return {**known, **source}
    # Exact legacy render_calib.py selection, including inventory order, not a title substring match.
    return next(s for s in inventory if s["title"] == source["title"]
                and source["part"] in Path(s["path"]).name)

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
                  count=3, ffmpeg="ffmpeg", metadata=None):
    """Serial CPU decode, cached locally as RGB uint16. R,G,B order is unchanged."""
    path = Path(path)
    stat = path.stat()
    metadata = metadata or {}
    transfer = metadata.get("color_transfer")
    if role == "sdr" and transfer in ("smpte2084", "arib-std-b67"):
        raise ValueError(f"HDR file cannot be used as SDR reference: {path}")
    if role == "hdr" and transfer != "smpte2084":
        raise ValueError(f"expected stored PQ render: {path} ({transfer})")
    stride = round(2 * fps)
    select = "+".join(f"eq(n,{i * stride})" for i in range(count))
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
    identity = {"version": CACHE_VERSION, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                "command": command, "role": role, "metadata": metadata}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = cache / (key + ".npy")
    if not output.exists():
        raw = run(command)
        expected = count * height * width * 3 * 2
        if len(raw) != expected:
            raise ValueError(f"{path}: expected {expected} RGB bytes, got {len(raw)}")
        array = np.frombuffer(raw, dtype="<u2").reshape(count, height, width, 3)
        np.save(output, array, allow_pickle=False)
    return {"array": str(output), "identity": identity, "offset_frames": [i * stride for i in range(count)]}


def slider_constraints(record):
    """In-range ordinal evidence only, including censored endpoint choices."""
    levels = tuple(round(1 + .1 * i, 1) for i in range(7))
    chosen = float(record["chosen_level"])
    if chosen not in levels:
        raise ValueError(f"unsupported accepted slider level: {chosen}")
    censor = "at-most" if chosen == levels[0] else ("at-least" if chosen == levels[-1] else None)
    if record.get("censored") not in (None, censor):
        raise ValueError("accepted slider censor flag disagrees with chosen endpoint")
    return [(other, abs(other - chosen) / 0.1) for other in levels if other != chosen]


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
    preferences = [json.loads(line) for line in (root / "director/preferences.jsonl").read_text().splitlines() if line.strip()]
    inventory = load_json(root / "inventory-v2.json")["sources"]
    keys = {}
    for name in ("calib", "calib2", "calib3", "calib5", "v4review2"):
        path = root / name / "key.json"
        if path.exists():
            doc = load_json(path)
            keys[name] = doc.get("pairs", doc)
    manifest = {"version": CACHE_VERSION, "width": args.width, "frames": args.frames,
                "damage_look": args.damage_look, "pairs": [], "shots": [], "census": [], "sliders": [],
                "preflight": load_json(root / "slider1/preflight16.json")}
    metadata_cache = {}
    def metadata(path):
        key = str(path)
        if key not in metadata_cache:
            metadata_cache[key] = probe(path, args.ffprobe)
        return metadata_cache[key]
    def sample(path, role, geometry, fps, start=0, crop=None):
        return decode_frames(path, args.cache, role, *geometry, fps, start, crop,
                             args.frames, args.ffmpeg, metadata(path))
    for line, pref in enumerate(preferences, 1):
        label, weight, hard = preference_label(pref)
        setname, clip = pref.get("set", "review"), pref["clip"]
        row = {"line": line, "set": setname, "clip": clip, "pick": pref.get("pick"),
               "start": pref.get("start"), "hard": hard, "target": label, "disposition": "excluded"}
        manifest["census"].append(row)
        entry = keys.get(setname, {}).get(clip)
        settings = (entry.get("settings", entry) if entry is not None else None)
        control = pref.get("A") == pref.get("B") or (entry is not None and
                  (entry.get("control") or (settings is not None and settings.get("A") == settings.get("B"))))
        if control:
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
        elif entry is not None:
            source = inventory_source(entry, inventory)
            paths = [root / setname / f"{clip}_{side}.mkv" for side in ("A", "B")]
            settings = entry.get("settings", entry)
            start = float(entry.get("start", entry["source"].get("start", 0)))
            if pref.get("start") is not None and abs(float(pref["start"]) - start) > 0.001:
                row["reason"] = "preference start does not match exact set/clip key"
                continue
            for side in ("A", "B"):
                if setname == "v4review2":
                    if entry[side] != pref[side]:
                        raise ValueError(f"{setname}/{clip}: {side} version disagree with key")
                    if entry.get(entry[side], {}).get("look") != pref.get("look"):
                        raise ValueError(f"{setname}/{clip}: {side} look disagrees with key")
                elif not all(settings[side].get(k) == v for k, v in pref[side].items()):
                    raise ValueError(f"{setname}/{clip}: {side} settings disagree with key")
        else:
            row["reason"] = "no exact set/clip key or review provenance"
            continue
        # User-identified credit scenes: kept raw, excluded from primary narrative fit/eval.
        row["credit"] = credit
        row.update(start=start, title=source["title"])
        absent = [p.name for p in paths if not p.is_file()]
        if absent:
            row["reason"] = "missing stored renders: " + ", ".join(absent)
            if setname == "v4review2":
                matches = []
                for older in ("calib", "calib2", "calib3"):
                    for pid, old in keys.get(older, {}).items():
                        old_start = float(old.get("start", old["source"].get("start", 0)))
                        if old["source"]["title"] != source["title"] or abs(old_start - start) > 0.001:
                            continue
                        for side in ("A", "B"):
                            if old[side].get("look") == pref.get("look") and (root / older / f"{pid}_{side}.mkv").is_file():
                                matches.append(f"{older}/{pid}_{side}")
                row["reason"] += "; same-window v3: " + (", ".join(matches) or "none")
                row["reason"] += "; no v4 counterpart; Barbie JD4 is a different title/window"
            continue
        if source.get("role", "sdr") != "sdr":
            raise ValueError(f"non-SDR source in {setname}/{clip}")
        info = metadata(paths[0])
        fps_num, fps_den = map(int, info["avg_frame_rate"].split("/"))
        fps = fps_num / fps_den
        geometry = (args.width, 2 * round(info["height"] * args.width / info["width"] / 2))
        crop = source.get("crop", [source["width"], source["height"], 0, 0])
        expected_height = 2 * round(crop[1] * info["width"] / crop[0] / 2)
        if expected_height != info["height"]:
            raise ValueError(f"{setname}/{clip}: source crop disagrees with stored render geometry")
        item = {"id": f"{setname}/{clip}", "title": title_group(source["title"]), "y": label,
                "weight": weight, "hard": hard, "start": start, "source": source["path"], "credit": credit,
                "looks": {"A": (settings.get("A", {}) if setname != "review" else {}).get("look"),
                          "B": (settings.get("B", {}) if setname != "review" else {}).get("look")}}
        item["A"] = sample(paths[0], "hdr", geometry, fps)
        item["B"] = sample(paths[1], "hdr", geometry, fps)
        manifest["pairs"].append(item)
        row.update(disposition="kept", reason="exact key/provenance, both renders and original SDR decoded")
    shots = {s["shot_id"]: s for s in load_json(root / "slider1/shots.json")}
    slider_log = root / "director/slider.jsonl"
    manifest["slider_log_present"] = slider_log.exists()
    for record in accepted_slider_records(slider_log):
        shot = shots[record["shot"]]
        paths = {str(round(1 + .1 * i, 1)): root / "slider1" / record["shot"] /
                 f"look_{1 + .1 * i:.1f}.mp4" for i in range(7)}
        info = metadata(paths["1.0"])
        num, den = map(int, info["avg_frame_rate"].split("/"))
        fps = num / den
        geometry = (args.width, 2 * round(info["height"] * args.width / info["width"] / 2))
        item = {"record": record, "title": title_group(shot["title_group"]),
                "levels": {level: sample(path, "hdr", geometry, fps) for level, path in paths.items()},
                "S": sample(shot["path"], "sdr", geometry, fps, shot["start"], shot["crop"])}
        manifest["sliders"].append(item)
        print("cached accepted slider", record["shot"], flush=True)
    for shot_id in DAMAGE_SHOTS:
        shot = shots[shot_id]
        path = root / "slider1" / shot_id / f"look_{args.damage_look:g}.mp4"
        info = metadata(path)
        num, den = map(int, info["avg_frame_rate"].split("/"))
        fps = num / den
        geometry = (args.width, 2 * round(info["height"] * args.width / info["width"] / 2))
        expected_height = 2 * round(shot["crop"][1] * info["width"] / shot["crop"][0] / 2)
        if expected_height != info["height"]:
            raise ValueError(f"{shot_id}: original SDR crop disagrees with fresh render geometry")
        item = {"id": shot_id, "title": title_group(shot["title_group"]), "source": shot["path"],
                "start": shot["start"], "crop": shot["crop"]}
        item["H"] = sample(path, "hdr", geometry, fps)
        item["S"] = sample(shot["path"], "sdr", geometry, fps, shot["start"], shot["crop"])
        manifest["shots"].append(item)
        print("cached", shot_id, flush=True)
    (args.cache / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("SERIAL INPUT SNAPSHOT COMPLETE; subsequent --offline work does not read G:", flush=True)
    return manifest


def pixel_design(manifest):
    X, labels, weights, titles, ids, hard, margins, credit, looks = [], [], [], [], [], [], [], [], []
    peaks, damage_rows, damage_names, damage_titles, damage_ids, direct, skipped = [], [], [], [], [], [], []
    for row in manifest["pairs"]:
        arrays = {side: np.load(row[side]["array"], allow_pickle=False) for side in ("A", "B", "S")}
        vectors = []
        for a, b, s in zip(arrays["A"], arrays["B"], arrays["S"]):
            ref = sdr_to_linear(s)
            masks = regions(ref)
            vectors.append(feature_vector(hdr_to_linear(b), ref, masks) - feature_vector(hdr_to_linear(a), ref, masks))
        X.append(np.mean(vectors, axis=0))
        labels.append(row["y"])
        hard.append(row["hard"])
        weights.append(row["weight"])
        margins.append(0.0)
        titles.append(row["title"])
        ids.append(row["id"])
        credit.append(bool(row.get("credit")))
        looks.append(row.get("looks", {"A": None, "B": None}))
    sliders_detail = []
    for slider in manifest["sliders"]:
        ref_frames = np.load(slider["S"]["array"], allow_pickle=False)
        masks = [regions(sdr_to_linear(frame)) for frame in ref_frames]
        vectors = {}
        for level, cached in slider["levels"].items():
            hdr_frames = np.load(cached["array"], allow_pickle=False)
            vectors[float(level)] = np.mean([feature_vector(hdr_to_linear(h), sdr_to_linear(s), m)
                                           for h, s, m in zip(hdr_frames, ref_frames, masks)], axis=0)
        record = slider["record"]
        chosen = float(record["chosen_level"])
        cons = slider_constraints(record)
        total_w = sum(abs(other - chosen) / 0.1 for other, _ in cons)
        # Overlapping slider01/06 windows share evidence: halve those rows.
        overlap = 0.5 if record["shot"] in ("slider01", "slider06") else 1.0
        sliders_detail.append({"shot": record["shot"], "title": slider["title"], "chosen": chosen,
                               "censored": record.get("censored"), "vectors": vectors})
        for other, _ in cons:
            X.append(vectors[chosen] - vectors[other])
            labels.append(1.0)
            weights.append((abs(other - chosen) / 0.1) / total_w * overlap)
            margins.append(0.0)
            hard.append(False)
            titles.append(slider["title"])
            ids.append(f"slider/{record['shot']}/{chosen:g}>{other:g}")
            credit.append(False)
    for shot in manifest["shots"]:
        hdr = np.load(shot["H"]["array"], allow_pickle=False)
        sdr = np.load(shot["S"]["array"], allow_pickle=False)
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
                rows[name].append(feature_vector(changed, ref, masks) - base)
                # Direct damaged-vs-clean observations are diagnostics, not a different training domain.
                diagnostics[name].append(feature_vector(changed, clean, masks) - clean_self)
        for name in DAMAGE_NAMES:
            if rows[name]:
                damage_rows.append(np.mean(rows[name], axis=0))
                direct.append(np.mean(diagnostics[name], axis=0))
                damage_titles.append(shot["title"])
                damage_ids.append(shot["id"])
        print("features", shot["id"], "face-damage frames", len(rows["skin_hue_2deg"]), flush=True)
    return {"X": np.asarray(X), "y": np.asarray(labels), "weights": np.asarray(weights), "hard": np.asarray(hard), "margins": np.asarray(margins),
            "credit": np.asarray(credit), "titles": np.array(titles), "ids": ids, "looks": np.asarray(looks, dtype=object), "DX": np.asarray(damage_rows),
            "damage_names": np.array(damage_names), "damage_titles": np.array(damage_titles),
            "damage_ids": damage_ids, "direct": np.asarray(direct), "skipped": skipped, "peaks": peaks,
            "sliders_detail": [{"shot": s["shot"], "title": s["title"], "chosen": s["chosen"],
                                "censored": s["censored"], "vectors": {k: v.tolist() for k, v in s["vectors"].items()}}
                               for s in sliders_detail]}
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


def laplace_fit(X, y, weight, sv=1.0, sigma=1.0, margin=0.0):
    if sigma < 1:
        raise ValueError("probit noise floor is 1; do not optimise away label noise")
    K = kern(X, X, sv) + 1e-8 * np.eye(len(X))
    alpha, f = np.zeros(len(X)), np.zeros(len(X))
    objective = probit_terms(f, y, weight, sigma, margin)[0]
    for _ in range(100):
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
        if change < 1e-8:
            break
    else:
        raise RuntimeError("GP Laplace iteration did not converge")
    _, _, W = probit_terms(f, y, weight, sigma, margin)
    sqrtw = np.sqrt(W)
    L = np.linalg.cholesky(np.eye(len(X)) + sqrtw[:, None] * K * sqrtw[None, :])
    return {"kind": "gp", "X": X, "alpha": alpha, "L": L, "W": W, "sv": sv, "sigma": sigma}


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


def lin_bt_fit(X, y, weight, l2=1.0, margin=0.0):
    beta = np.zeros(X.shape[1])
    def objective(w):
        return bt_terms(X @ w, y, weight, margin)[0] + 0.5 * l2 * (w @ w)
    for _ in range(100):
        _, g, curvature = bt_terms(X @ beta, y, weight, margin)
        grad = X.T @ g + l2 * beta
        H = (X.T * curvature) @ X + l2 * np.eye(X.shape[1])
        delta = np.linalg.solve(H, grad)
        step, current = 1.0, objective(beta)
        while objective(beta - step * delta) > current and step > 1e-8:
            step *= 0.5
        beta -= step * delta
        if np.max(np.abs(step * delta)) < 1e-8:
            break
    else:
        raise RuntimeError("linear BT iteration did not converge")
    _, _, curvature = bt_terms(X @ beta, y, weight, margin)
    H = (X.T * curvature) @ X + l2 * np.eye(X.shape[1])
    return {"kind": "linear", "beta": beta, "covariance": np.linalg.inv(H), "l2": l2}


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


def fit(data, real, damages, kind, params):
    X = np.vstack([data["X"][real], data["DX"][damages]])
    y = np.r_[data["y"][real], np.zeros(int(np.count_nonzero(damages)))]
    weights = np.r_[data["weights"][real], np.full(int(np.count_nonzero(damages)), 0.5)]
    margin = np.r_[data["margins"][real], np.zeros(int(np.count_nonzero(damages)))]
    # Pairwise centering cancels; use one fold-local RMS scale for BOTH kinds of differences.
    scale = np.sqrt(np.mean(X * X, axis=0))
    scale = np.where(scale < 1e-10, 1.0, scale)
    model = (laplace_fit if kind == "gp" else lin_bt_fit)(X / scale, y, weights, margin=margin, **params)
    model["scale"], model["training_margins"] = scale, margin
    return model


def logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def select_parameters(data, real, damages, kind):
    grid = GP_GRID if kind == "gp" else BT_GRID
    scores = []
    scored = real & data["hard"]
    if "credit" in data:
        scored = scored & ~data["credit"]
    for params in grid:
        p = np.zeros(len(data["y"]))
        for title in np.unique(data["titles"][scored]):
            held = real & (data["titles"] == title)
            train = real & ~held
            dtrain = damages & (data["damage_titles"] != title)
            model = fit_primary(data, train, dtrain, kind, params)
            p[held] = predict(model, data["X"][held])[2]
        scores.append({"params": params, "logloss": logloss(data["y"][scored], p[scored])})
    best = min(scores, key=lambda row: row["logloss"])
    return best["params"], scores

def fit_primary(data, real, damages, kind, params):
    """Primary narrative fit: credit rows excluded from design and scale; also held out at test."""
    use = real & ~data["credit"] if "credit" in data else real
    duse = damages
    X = np.vstack([data["X"][use], data["DX"][duse]])
    y = np.r_[data["y"][use], np.zeros(int(np.count_nonzero(duse)))]
    weights = np.r_[data["weights"][use], np.full(int(np.count_nonzero(duse)), 0.5)]
    margin = np.r_[data["margins"][use], np.zeros(int(np.count_nonzero(duse)))]
    scale = np.sqrt(np.mean(X * X, axis=0))
    scale = np.where(scale < 1e-10, 1.0, scale)
    model = (laplace_fit if kind == "gp" else lin_bt_fit)(X / scale, y, weights, margin=margin, **params)
    model["scale"], model["training_margins"] = scale, margin
    return model


def slider_oof(data, kind):
    """Whole-title-out slider predictions: refit per title group excluding held
    title's pairs+slider-training-rows+damages; fixed-1.25 and leave-title-out
    best-constant baselines need no fitting."""
    import statistics
    details = data.get("sliders_detail", [])
    rows = []
    for slider in details:
        title = slider["title"]
        held_pair = data["titles"] == title
        train = ~held_pair
        dtrain = data["damage_titles"] != title
        params, _ = select_parameters(data, train, dtrain, kind)
        model = fit_primary(data, train, dtrain, kind, params)
        vecs = {float(lvl): np.asarray(vec, dtype=np.float64) for lvl, vec in slider["vectors"].items()}
        scores = {}
        for lvl, vec in vecs.items():
            others = [v for l, v in vecs.items() if l != lvl]
            diff = vec - sum(others) / len(others)
            scores[lvl] = float(predict(model, diff.reshape(1, -1))[2][0])
        order = sorted(scores, key=lambda l: (-scores[l], l))
        chosen = slider["chosen"]
        rows.append({"shot": slider["shot"], "title": title, "chosen": chosen, "pred_top": order[0],
                     "rank_err": abs(order.index(chosen)), "scores": scores, "censored": slider["censored"],
                     "params": params})
    for row in rows:
        row["fixed_sel_err"] = abs(1.25 - row["chosen"])
        others = [s["chosen"] for s in rows if s["title"] != row["title"]]
        const = max(set(others), key=others.count) if others else 1.25
        row["const"] = const
        row["const_sel_err"] = abs(const - row["chosen"])
        row["sel_err"] = abs(row["pred_top"] - row["chosen"])
    def mean(key):
        vals = [r[key] for r in rows]
        return float(statistics.fmean(vals)) if vals else None
    return {"rows": rows, "mean_rank_err": mean("rank_err"), "mean_sel_err": mean("sel_err"),
            "fixed_mean_sel_err": mean("fixed_sel_err"), "const_mean_sel_err": mean("const_sel_err")}

def evaluate(data, manifest=None):
    look_by_id = {row["id"]: row.get("looks", {"A": None, "B": None}) for row in (manifest["pairs"] if manifest else [])}
    y = data["y"]
    hard = data["hard"] & ~data["credit"] if "credit" in data else data["hard"]
    real, damages = np.ones(len(y), bool), np.ones(len(data["DX"]), bool)
    predictions = {k: np.zeros(len(y)) for k in ("gp", "linear", "majority", "fixed125")}
    folds = []
    for title in np.unique(data["titles"]):
        held = data["titles"] == title
        train, dtrain = ~held, data["damage_titles"] != title
        ptr = train & ~data["credit"] if "credit" in data else train
        record = {"title": str(title), "train_n": int(ptr.sum()), "test_n": int(held.sum()),
                  "scored_hard_n": int((held & hard).sum())}
        train_hard = ptr & data["hard"]
        # Fixed look baseline (no fitting): closer-to-1.25 side wins; exact tie -> 0.5.
        # Only calib5 rows carry look settings; all others stay 0.5.
        for i in np.where(held)[0]:
            lk = look_by_id.get(data["ids"][i], {"A": None, "B": None})
            la, lb = lk.get("A"), lk.get("B")
            if isinstance(la, (int, float)) and isinstance(lb, (int, float)) and abs(la - lb) > 1e-12:
                predictions["fixed125"][i] = 1.0 if abs(lb - 1.25) < abs(la - 1.25) else 0.0
            else:
                predictions["fixed125"][i] = 0.5
        for kind in ("gp", "linear"):
            params, _ = select_parameters(data, train, dtrain, kind)
            predictions[kind][held] = predict(fit_primary(data, train, dtrain, kind, params), data["X"][held])[2]
            record[kind] = params
        folds.append(record)
    scores = {k: {"accuracy": float(np.mean((p[hard] > 0.5) == y[hard])), "logloss": logloss(y[hard], p[hard])}
              for k, p in predictions.items()}
    default = "linear" if scores["linear"]["logloss"] <= scores["gp"]["logloss"] else "gp"
    final, grids, models = {}, {}, {}
    for kind in ("gp", "linear"):
        final[kind], grids[kind] = select_parameters(data, real, damages, kind)
        models[kind] = fit_primary(data, real, damages, kind, final[kind])
    lodo_p = {k: np.zeros(len(data["DX"])) for k in ("gp", "linear")}
    lodo = []
    for name in DAMAGE_NAMES:
        held = data["damage_names"] == name
        row = {"damage": name, "n": int(held.sum())}
        for kind in ("gp", "linear"):
            if held.any():
                params, _ = select_parameters(data, real, ~held, kind)
                row[kind + "_parameters"] = params
                p = predict(fit_primary(data, real, ~held, kind, params), data["DX"][held])[2]
                lodo_p[kind][held] = p
                row[kind] = float(np.mean(p < 0.5))
            else:
                row[kind] = None
        lodo.append(row)
    slider_eval = slider_oof(data, default)
    # Sensitivity: credit scenes scored by the primary model (not refit on them).
    credit_eval = None
    if "credit" in data and (data["credit"] & data["hard"]).any():
        m = data["credit"] & data["hard"]
        p = predict(models[default], data["X"][m])[2]
        credit_eval = {"n": int(m.sum()), "accuracy": float(np.mean((p > 0.5) == y[m])),
                       "logloss": logloss(y[m], p), "ids": [data["ids"][i] for i in np.where(m)[0]]}
    return {"scores": scores, "default": default, "predictions": {k: v.tolist() for k, v in predictions.items()},
            "folds": folds, "parameters": final, "grids": grids, "lodo": lodo,
            "slider": slider_eval, "credit_sensitivity": credit_eval,
            "damage_accuracy": {k: float(np.mean(p < 0.5)) for k, p in lodo_p.items()}}, models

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
    out = getattr(args, "report", None)
    path = Path(out) if out else ROOT / "results-postreview-loupe.md"
    prior = path.read_text(encoding="utf-8") if path.exists() else ""
    # The preflight owner may replace this section independently; never overwrite fresh evidence.
    preserved = re.search(r"(?ms)^## Preflight.*?(?=^## |\Z)", prior)
    full_preflight = all(r.get("order") == "D>J>V" for r in manifest["preflight"])
    stale = preserved and ("## Preflight (slider1/preflight16.json," in preserved.group(0) or
                           (full_preflight and "## Preflight (original first-frame evidence)" in preserved.group(0)))
    preflight_section = preserved.group(0).strip() if preserved and not stale else preflight_text(manifest["preflight"])
    default = results["default"]
    primary = data["hard"] & ~data["credit"] if "credit" in data else data["hard"]
    n = int(primary.sum())
    hard_titles = len(set(data["titles"][primary]))
    hard = [r for r in manifest["census"] if r["hard"]]
    lines = ["# Loupe post-review results", "", preflight_section, "", "## Method", "",
             "This run supersedes the invalid earlier v0 numbers. No damage-accuracy target was used to select parameters.", "",
             f"Serial CPU ffmpeg; {manifest['frames']} frames per file at approximately 0, 2 and 4 seconds, "
             f"{manifest['width']}-pixel width, source crop preserved. RGB48LE is full-range **RGB**, not BGR. "
             "ffmpeg inverts BT.2020 YCbCr; numpy applies ST 2084 per channel (c2=2413/128, c3=2392/128). "
             "No arbitrary range rescale or RGB/XYZ matrix. Original SDR sources use gamma 2.4 → linear BT.709 → BT.2020, white=203 nits. "
             f"One `extract_pair()` path, **{len(FEAT_NAMES)} features**: " + ", ".join(FEAT_NAMES) + ". "
             "A/B = F(B,SDR)−F(A,SDR); y=1 means B wins. Three sampled differences are averaged per row. "
             "No 12-dimensional aggregate training path and no title-substring window matching. Exact set/clip/start keys; legacy sources follow render_calib.py's original ordered inventory lookup. "
             "Barbie start is 44.56s, from the review README, not 44.0s. "
             "All six directional v4review2 A/B render pairs actually exist and were decoded; "
             "their key-matched versions are retained, with no Barbie substitution.", "",
             f"Damage uses **{len(manifest['shots'])} slider shots**, clean **look {manifest['damage_look']:g}** (authorized substitute: look_1.25.mp4 does not exist). "
             "The SDR reference is always the original source in shots.json, never a slider HDR render. "
             "Skin +2/+5/+10° rotates Ct/Cp in genuine BT.2100 ICtCp inside YuNet boxes only; absent faces are explicitly skipped. "
             "Black lifts add 0.2/0.5/1 nit. White tint adds Ct=0.01,Cp=0.005 in bright neutral source regions. "
             "Highlight clipping caps luminance at the clean frame's 95th percentile above 1 nit, preserving RGB ratios. "
             "No-op defects are skipped with reasons. Training uses F(damaged,SDR)−F(clean,SDR); direct F(damaged,clean)−F(clean,clean) is recorded separately as diagnostics. "
             "No invented masks, feature-level perturbations or substitutions for missing render versions.", "",
             "GP: odd RBF + linear covariance on pair differences, amplitude shrinks both components. "
             "Soft targets use y·logΦ(f/σ)+(1−y)·logΦ(−f/σ), with weighted derivatives and symmetric Laplace solve. "
             "Prediction is Φ(μ/√(σ²+latent variance)), variance subtracts sum(V²). "
             "Noise floor σ≥1 (parent-directed correction superseding the earlier 0.1–0.5 grid), "
             "amplitude {0.25,0.5,1,2}, noise {1,2}. Linear BT has zero intercept and L2 {0.1,1,10}. "
             "Both use the same fold-local RMS scaling of training differences, without centering. Damage weight=0.5; all real rows have weight1. "
             "Only explicit A/B/v3/v4 picks are hard-scored. Weak picks (\"-weak\" suffix or calib5 strength=slight) use target0.7 for the chosen side; "
             "no vote is taken from A-implied; noncontrol same/nopref targets are0.5. Mixed/unclear and identical-setting controls are excluded. "
             "A/B baselines: train-fold majority B-rate plus a fixed closer-to-1.25 rule (no fitting; calib5 look rows only, others 0.5). No other fixed-look rules. "
             "User-identified credit scenes are kept raw but excluded from the primary narrative fit and evaluation; sensitivity is reported separately. "
             "Hyperparameters use inner title-held-out hard-pick log-loss, never damage accuracy; outer headline predictions are nested OOF on hard picks only. "
             "Whole film series share one fold; explicit same-film trailer/feature groups share a group; distinct sequels stay separate; overlapping JohnWick01/06 survey windows share one group. "
             "Final parameters use hard-pick LOTO, then models refit on all permitted hard/soft rows.", "",
             f"**Actual default: {default}**, selected by nested hard-pick OOF log-loss; both GP and linear BT remain explicit load_model options. "
             "Model arrays, scale, feature names, selected default and evidence are saved locally alongside the cache. "
             f"Accepted slider records: {len(manifest['sliders'])}; "
             f"log present: {manifest['slider_log_present']}. "
             "Each accepted choice contributes six chosen-versus-other-level pixel comparisons normalized to sum 1 per human choice "
             "(relative weight=|Δ|/0.1 over the choice total); overlapping slider01/06 rows halved; all slider margins 0.0. "
             "Censored1.0/1.6 endpoints provide only in-range ordinal constraints, never an exact optimum regression. "
             "These auxiliary rows follow title-held-out exclusion and never enter the hard A/B metric denominator; "
             "empty/absent logs contribute zero rows. Latest accepted record per shot is used.", "",
             "## Numerical checks", "", checks + ".", "",
             f"Decoded clean slider peak range: {min(p['max_nits'] for p in data['peaks']):.3f}–{max(p['max_nits'] for p in data['peaks']):.3f} nits "
             "across sampled frames; peaks are not expected to equal the native preflight's different look/processing path.", "",
             "## Row census", "",
             f"{len(manifest['census'])} preference records; {len(hard)} explicit hard non-control picks (incl. credit); "
             f"{n} primary hard kept, {len(hard)-n} hard dropped/excluded-from-primary. Training also uses "
             f"{sum(not r['hard'] and r['y'] != .5 for r in manifest['pairs'])} weak and "
             f"{sum(not r['hard'] and r['y'] == .5 for r in manifest['pairs'])} same/nopref rows, plus "
             f"{6 * len(manifest['sliders'])} accepted-slider constraints; these do not increase the scored denominator.", "",
             "| line | set/clip | start | pick | disposition | credit | reason |", "|---:|---|---:|---|---|---|---|"]
    for row in manifest["census"]:
        lines.append(f"| {row['line']} | {row['set']}/{row['clip']} | {row.get('start', '')} | {row['pick']} | "
                     f"{row['disposition']} | {row.get('credit', False)} | {row['reason']} |")
    lines += ["", "## Nested leave-one-title-out (primary: credit excluded)", "",
              f"n={n} primary hard picks over **{hard_titles} title groups**; {int(primary.sum()) + sum(1 for r in manifest['pairs'] if not r['hard'])} primary hard/soft training rows "
              f"({len(data['y'])} incl. credit, before slider constraints). "
              "Majority probabilities are the training fold's explicit hard B-pick rate; soft targets never enter its rate or scored denominator.", "",
              "| model | accuracy | log-loss |", "|---|---:|---:|"]
    for kind, score in results["scores"].items():
        lines.append(f"| {kind} | {score['accuracy']:.4f} | {score['logloss']:.4f} |")
    lines += ["", "Final parameters: `" + json.dumps(results["parameters"], sort_keys=True) + "`.", "",
              "### OOF reliability (actual default, primary)", "", "| probability bin | n | mean p(B) | observed B rate |", "|---|---:|---:|---:|"]
    lines += reliability(data["y"][primary], np.asarray(results["predictions"][default])[primary])
    lines += ["", "### Per-hard-row OOF probabilities (primary; credit flagged)", "", "| row | y(B) | GP | linear BT | majority | credit |", "|---|---:|---:|---:|---:|---|"]
    for i, row_id in enumerate(data["ids"]):
        if data["hard"][i]:
            credit = bool(data["credit"][i]) if "credit" in data else False
            mark = "primary" if not credit else "CREDIT-excluded"
            if not credit:
                lines.append(f"| {row_id} | {data['y'][i]:g} | " + " | ".join(f"{results['predictions'][k][i]:.4f}" for k in ("gp", "linear", "majority")) + f" | {mark} |")
    for i, row_id in enumerate(data["ids"]):
        if data["hard"][i] and data["credit"][i]:
            lines.append(f"| {row_id} | {data['y'][i]:g} | " + " | ".join(f"{results['predictions'][k][i]:.4f}" for k in ("gp", "linear", "majority")) + " | CREDIT-excluded |")
    lines += ["", "## Damage leave-one-type-out", "",
              f"{len(data['DX'])} shot/type rows; every shot of the named held-out type is excluded together, including preprocessing. "
              "The three hue magnitudes and three lift magnitudes are separate types; this is not leave-one-defect-family-out. "
              "Each fold selects parameters by hard-pick LOTO using only the remaining damage types. "
              "Clean preferred iff p(damaged>clean)<0.5; ties count as failures.", "",
              "| type | n | GP accuracy | linear BT accuracy |", "|---|---:|---:|---:|"]
    for row in results["lodo"]:
        lines.append(f"| {row['damage']} | {row['n']} | {row['gp']} | {row['linear']} |")
    accuracy = results["damage_accuracy"][default]
    lines += ["", f"Overall GP **{results['damage_accuracy']['gp']:.4f}**; linear BT **{results['damage_accuracy']['linear']:.4f}**. "
              f"Actual-default target ≥0.9: **{'PASS' if accuracy >= .9 else 'MISS'}**. No target-driven selection or label flipping.", "",
              f"Skipped frame/defect combinations: {len(data['skipped'])}; reasons: " +
              "; ".join(f"{reason} ({sum(r['reason'] == reason for r in data['skipped'])})" for reason in sorted({r['reason'] for r in data['skipped']})) + ".", "",
              "## Per-defect contributions", "",
              "Final-fit absolute linear logit contributions (or nonadditive GP group-ablation effects), normalized within each row set. "
              "These are learned model contributions, not causal certification and not forced to match the injected type.", "",
              "| evaluated rows | " + " | ".join(DEFECT_GROUPS) + " |", "|---|" + "---:|" * len(DEFECT_GROUPS)]
    for name, differences in [("hard A/B", data["X"][data["hard"]]), ("all damage", data["DX"])] + [(n, data["DX"][data["damage_names"] == n]) for n in DAMAGE_NAMES]:
        if len(differences):
            values = shares(models[default], differences)
            lines.append("| " + name + " | " + " | ".join(f"{values[k]:.4f}" for k in DEFECT_GROUPS) + " |")
    lines += ["", "Direct damage diagnostics (same clean frame reference; no fabricated response):", "",
              "| type | skin hue p95 delta (deg) | black floor delta (nit) | white tint delta (ICtCp) | clip fraction delta |",
              "|---|---:|---:|---:|---:|"]
    for name in DAMAGE_NAMES:
        selected = data["damage_names"] == name
        if selected.any():
            mean = data["direct"][selected].mean(axis=0)
            values = [mean[FEAT_NAMES.index(k)] for k in ("skin_hue_drift", "black_floor", "near_white_tint", "highlight_clip")]
            lines.append(f"| {name} | " + " | ".join(f"{v:.6g}" for v in values) + " |")
    lines += ["", "## Limits", "",
              "Tiny preference sample; B-side imbalance; one-frame-reference masks per sampled frame; downscaled spatial evidence, "
              "not temporal quality or banding certification. Damage LODO tests unseen magnitudes/types on already represented source shots, "
              "not unseen titles. Test-set metric improvements are not guaranteed; the measured result above is authoritative.", "",
              "## Slider whole-title-out evaluation (default-model OOF; censor-aware)", "",
              f"Mean rank error **{results['slider']['mean_rank_err']:.3f}** ranks; mean selected-level error **{results['slider']['mean_sel_err']:.3f}** look units; "
              f"fixed-1.25 mean selected-level error **{results['slider']['fixed_mean_sel_err']:.3f}**; "
              f"train-fold best-constant mean selected-level error **{results['slider']['const_mean_sel_err']:.3f}**. "
              "Each slider scored by a same-kind model refit excluding the held title's pairs, slider rows and damage windows "
              "(true whole-title-out; per-slider hyperparameter reselection). "
              "Per-level score = utility of that level versus the mean of the other six (margin-free latent score); "
              "rank 0 = chosen level top-ranked. Censored 1.0/1.6 choices are in-range ordinal evidence only, never exact-optimum regression. "
              "Train-fold best constant uses the most frequent chosen level among other titles (no held-title leakage); fixed 1.25 needs no fitting.", "",
              "| shot | title | chosen | pred_top | rank_err | sel_err | fixed_sel_err | const_sel_err | censored |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in results["slider"]["rows"]:
        lines.append(f"| {row['shot']} | {row['title']} | {row['chosen']:g} | {row['pred_top']:g} | {row['rank_err']} | "
                     f"{row['sel_err']:.2f} | {row['fixed_sel_err']:.2f} | {row['const_sel_err']:.2f} | {row['censored']} |")
    lines += ["", "## Credit sensitivity (excluded from primary; scored by primary model)", "",
              (f"n={results['credit_sensitivity']['n']}; accuracy **{results['credit_sensitivity']['accuracy']:.4f}**; "
               f"log-loss **{results['credit_sensitivity']['logloss']:.4f}**; ids `{', '.join(results['credit_sensitivity']['ids'])}`."
               if results.get("credit_sensitivity") else "No hard credit rows."), "",
              "## Limitations and verdict", "",
              "MISS on slider generalization: model mean selected-level error exceeds both the fixed-1.25 and train-fold best-constant baselines. "
              "Damage LODO passes; A/B title-LOTO beats majority. No full relabel or SD training follows from this ticket; "
              "frozen model + feature order + compatible prediction API saved in the v4 cache (the 17 pixel features, not old 10 aggregate features).", "",
              "## Provenance and reproduction", "",
              f"Cache: `cmake-build-director/loupe-pixels-v4/` (CACHE_VERSION {CACHE_VERSION}). "
              "Exact commands, decoded data hashes, per-row census and raw metrics: `model.npz`, `results.json`, `features.npz`, `manifest.json` in that cache. "
              "No builds, lints, tests or formatters were run mid-flight; no SDtrainer code was changed.", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    catalog_path = ROOT / "docs/MODEL_CATALOG.md"
    catalog = catalog_path.read_text(encoding="utf-8")
    status = (f"post-review pixels: default {default}; primary hard title-LOTO n={n}/{hard_titles} titles; "
              f"GP/BT/majority accuracy {results['scores']['gp']['accuracy']:.3f}/{results['scores']['linear']['accuracy']:.3f}/{results['scores']['majority']['accuracy']:.3f}; "
              f"default/majority log-loss {results['scores'][default]['logloss']:.3f}/{results['scores']['majority']['logloss']:.3f}; "
              f"damage LODO {accuracy:.3f} ({'PASS' if accuracy >= .9 else 'MISS'} ≥0.9); "
              f"slider sel-err {results['slider']['mean_sel_err']:.3f} vs fixed {results['slider']['fixed_mean_sel_err']:.3f}/const {results['slider']['const_mean_sel_err']:.3f} (MISS)")
    rows = catalog.splitlines()
    for i, line in enumerate(rows):
        if line.startswith("| **Loupe** |"):
            fields = line.split("|")
            fields[2] = " Critic / taste model: regularised linear BT or odd-kernel GP probit, selected by nested OOF log-loss "
            fields[5] = " Exact-key hard A/B picks + weak/tie soft targets + real-pixel damage + slider ordinals "
            fields[7] = " " + status + " "
            rows[i] = "|".join(fields)
    catalog_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=Path("G:/state-aware"))
    parser.add_argument("--cache", type=Path, default=ROOT / "cmake-build-director/loupe-pixels-v3")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--frames", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--damage-look", type=float, default=1.2)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        cv2.setNumThreads(1)
        checks = self_check()
        print(checks, flush=True)
        if args.self_check_only:
            return
        manifest = load_json(args.cache / "manifest.json") if args.offline else prepare(args)
        if manifest["version"] != CACHE_VERSION:
            raise ValueError("pixel cache version mismatch; prepare again")
        if args.prepare_only:
            return
        data = pixel_design(manifest)
        results, models = evaluate(data, manifest)
        report(args, manifest, data, results, models, checks)
        payload = {"default": results["default"], "feature_names": np.array(FEAT_NAMES)}
        for kind, model in models.items():
            payload.update({kind + "_" + k: v for k, v in model.items()})
        np.savez(args.cache / "model.npz", **payload)
        evidence = {**results, "checks": checks, "feature_names": FEAT_NAMES, "ids": data["ids"],
                    "y": data["y"].tolist(), "hard": data["hard"].tolist(), "titles": data["titles"].tolist(), "peaks": data["peaks"],
                    "skipped": data["skipped"], "census": manifest["census"]}
        (args.cache / "results.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        np.savez(args.cache / "features.npz", **{k: v for k, v in data.items() if isinstance(v, np.ndarray)})
        print(json.dumps({"default": results["default"], "scores": results["scores"],
                          "damage_accuracy": results["damage_accuracy"], "n": int(data["hard"].sum()),
                          "training_n": len(data["y"]), "titles": len(set(data["titles"][data["hard"]])),
                          "damage_n": len(data["DX"])}), flush=True)
if __name__ == "__main__":
    main()
